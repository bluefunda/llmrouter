package openai

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	llmrouter "github.com/bluefunda/llmrouter"
)

var ephemeral = &llmrouter.CacheControl{Type: "ephemeral"}

// sentMessages runs one Complete against a mock server and returns the
// "messages" array of the request body the provider sent.
func sentMessages(t *testing.T, breakpoints bool, msgs []llmrouter.Message) []map[string]any {
	t.Helper()
	var body []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","created":1,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()

	p := New(llmrouter.ProviderConfig{Name: "bluefunda", BaseURL: server.URL, APIKey: "k",
		PromptCacheBreakpoints: breakpoints})
	if _, err := p.Complete(t.Context(), &llmrouter.Request{Model: "ergo", Messages: msgs}); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	var sent struct {
		Messages []map[string]any `json:"messages"`
	}
	if err := json.Unmarshal(body, &sent); err != nil {
		t.Fatalf("request body: %v\n%s", err, body)
	}
	return sent.Messages
}

// hasBreakpoint reports whether a sent message is a one-text-part content array
// carrying {"prompt_cache_breakpoint":{"mode":"explicit"}}, and returns its text.
func hasBreakpoint(m map[string]any) (string, bool) {
	parts, ok := m["content"].([]any)
	if !ok || len(parts) != 1 {
		return "", false
	}
	part := parts[0].(map[string]any)
	bp, _ := part["prompt_cache_breakpoint"].(map[string]any)
	text, _ := part["text"].(string)
	return text, part["type"] == "text" && bp["mode"] == "explicit"
}

// The request shape Amazon Ergo accepted in a live probe (HTTP 200, with the
// system prefix read from cache by a different chat).
func TestPromptCacheBreakpoints_SystemMessageShape(t *testing.T) {
	sent := sentMessages(t, true, []llmrouter.Message{
		{Role: llmrouter.RoleSystem, Content: "You are helpful.", CacheControl: ephemeral},
		{Role: llmrouter.RoleUser, Content: "hi"},
	})
	if text, ok := hasBreakpoint(sent[0]); !ok || text != "You are helpful." || sent[0]["role"] != "system" {
		t.Fatalf("system message = %v, want one text part with an explicit breakpoint", sent[0])
	}
	if sent[1]["content"] != "hi" {
		t.Errorf("user message = %v, want unchanged plain string", sent[1])
	}
}

// Only system messages with CacheControl and text get a breakpoint: Bedrock
// allows breakpoints on system and tools only, and volatile system text (no
// CacheControl) must stay outside the cached prefix.
func TestPromptCacheBreakpoints_OnlyCachedSystemMessages(t *testing.T) {
	sent := sentMessages(t, true, []llmrouter.Message{
		{Role: llmrouter.RoleSystem, Content: "agent prompt", CacheControl: ephemeral},
		{Role: llmrouter.RoleSystem, Content: "volatile context"},
		{Role: llmrouter.RoleSystem, Content: "  ", CacheControl: ephemeral},
		{Role: llmrouter.RoleUser, Content: "hi", CacheControl: ephemeral},
		{Role: llmrouter.RoleAssistant, Content: "hello", CacheControl: ephemeral},
		{Role: llmrouter.RoleUser, Content: "again"},
	})
	if _, ok := hasBreakpoint(sent[0]); !ok {
		t.Errorf("cached system prompt has no breakpoint: %v", sent[0])
	}
	for i := 1; i < len(sent); i++ {
		if strings.Contains(mustJSON(t, sent[i]), "prompt_cache_breakpoint") {
			t.Errorf("message %d should have no breakpoint: %v", i, sent[i])
		}
	}
}

// At most 4 breakpoints (Bedrock's limit), on the last cached system messages.
func TestPromptCacheBreakpoints_AtMostFour(t *testing.T) {
	msgs := make([]llmrouter.Message, 0, 7)
	for _, s := range []string{"s0", "s1", "s2", "s3", "s4", "s5"} {
		msgs = append(msgs, llmrouter.Message{Role: llmrouter.RoleSystem, Content: s, CacheControl: ephemeral})
	}
	msgs = append(msgs, llmrouter.Message{Role: llmrouter.RoleUser, Content: "hi"})
	sent := sentMessages(t, true, msgs)
	for i, want := range []bool{false, false, true, true, true, true} {
		if _, got := hasBreakpoint(sent[i]); got != want {
			t.Errorf("system %d breakpoint = %v, want %v", i, got, want)
		}
	}
}

// Off by default: other OpenAI-compatible providers get exactly what they got before.
func TestPromptCacheBreakpoints_OffByDefault(t *testing.T) {
	sent := sentMessages(t, false, []llmrouter.Message{
		{Role: llmrouter.RoleSystem, Content: "You are helpful.", CacheControl: ephemeral},
		{Role: llmrouter.RoleUser, Content: "hi"},
	})
	if sent[0]["content"] != "You are helpful." {
		t.Errorf("system message = %v, want a plain string", sent[0])
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
