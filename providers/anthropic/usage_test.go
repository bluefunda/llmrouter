package anthropic

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	llmrouter "github.com/bluefunda/llmrouter"
)

// Anthropic's input_tokens excludes cache reads and writes: the unified usage
// must add them back, or cached requests undercount (and the hit rate passes 1).
func TestConvertToOpenAIResponse_CacheUsage(t *testing.T) {
	msg := unmarshalMessage(t, `{
		"id": "msg_c", "type": "message", "model": "claude-sonnet-5", "role": "assistant",
		"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
		"usage": {"input_tokens": 12, "cache_read_input_tokens": 20000,
		          "cache_creation_input_tokens": 3000, "output_tokens": 400}
	}`)
	u := convertToOpenAIResponse(msg, "anthropic").Usage
	want := llmrouter.Usage{PromptTokens: 23012, CompletionTokens: 400, TotalTokens: 23412,
		CachedPromptTokens: 20000, CacheCreationTokens: 3000}
	if *u != want {
		t.Fatalf("usage = %+v, want %+v", *u, want)
	}
	if r := u.CacheHitRate(); r <= 0.86 || r >= 0.87 {
		t.Errorf("CacheHitRate = %v, want ≈ 0.869", r)
	}
}

func TestStream_CacheUsage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		events := []string{
			`event: message_start
data: {"type":"message_start","message":{"id":"msg_s","type":"message","role":"assistant","model":"claude-sonnet-5","content":[],"stop_reason":null,"usage":{"input_tokens":7,"cache_read_input_tokens":15000,"cache_creation_input_tokens":500,"output_tokens":1}}}`,
			`event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			`event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`,
			`event: content_block_stop
data: {"type":"content_block_stop","index":0}`,
			`event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":42}}`,
			`event: message_stop
data: {"type":"message_stop"}`,
		}
		for _, e := range events {
			_, _ = fmt.Fprintf(w, "%s\n\n", e)
		}
	}))
	defer srv.Close()
	t.Setenv("ANTHROPIC_BASE_URL", srv.URL)

	p := New(llmrouter.ProviderConfig{APIKey: "test", Model: "claude-sonnet-5"})
	res, err := p.Stream(context.Background(), &llmrouter.Request{
		Model:    "claude-sonnet-5",
		Messages: []llmrouter.Message{{Role: llmrouter.RoleUser, Content: "hi"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = res.Close() }()
	var u *llmrouter.Usage
	for res.Next() {
		if ev := res.Event(); ev.Type == llmrouter.EventDone && ev.Response != nil {
			u = ev.Response.Usage
		}
	}
	if err := res.Err(); err != nil {
		t.Fatal(err)
	}
	want := llmrouter.Usage{PromptTokens: 15507, CompletionTokens: 42, TotalTokens: 15549,
		CachedPromptTokens: 15000, CacheCreationTokens: 500}
	if u == nil || *u != want {
		t.Fatalf("usage = %+v, want %+v", u, want)
	}
}
