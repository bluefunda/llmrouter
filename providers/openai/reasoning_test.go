package openai

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	llmrouter "github.com/bluefunda/llmrouter"
)

// streamEvents runs one streamed request against a fake server that sends the
// given delta objects as SSE chunks, and returns the events in order.
func streamEvents(t *testing.T, deltas ...string) []llmrouter.Event {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, d := range deltas {
			_, _ = fmt.Fprintf(w, "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":%s}]}\n\n", d)
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(server.Close)

	p := New(llmrouter.ProviderConfig{Name: "test", BaseURL: server.URL, APIKey: "unused"})
	res, err := p.Stream(t.Context(), &llmrouter.Request{
		Model:    "m",
		Messages: []llmrouter.Message{{Role: llmrouter.RoleUser, Content: "hi"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = res.Close() }()
	var out []llmrouter.Event
	for res.Next() {
		out = append(out, res.Event())
	}
	return out
}

func kinds(events []llmrouter.Event) string {
	var b []string
	for _, e := range events {
		switch e.Type {
		case llmrouter.EventThinkingStart:
			b = append(b, "start")
		case llmrouter.EventThinkingDelta:
			b = append(b, "think:"+e.Content)
		case llmrouter.EventThinkingStop:
			b = append(b, "stop")
		case llmrouter.EventContentDelta:
			b = append(b, "text:"+e.Content)
		}
	}
	return strings.Join(b, " ")
}

func TestStream_ReasoningFields(t *testing.T) {
	for _, field := range []string{"reasoning", "reasoning_content"} {
		got := kinds(streamEvents(t,
			`{"`+field+`":"Plan "}`,
			`{"`+field+`":"the split."}`,
			`{"content":"Here it is."}`,
		))
		want := "start think:Plan  think:the split. stop text:Here it is."
		if got != want {
			t.Errorf("%s: events = %q, want %q", field, got, want)
		}
	}
}
