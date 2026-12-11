package openai

import (
	"encoding/json"
	"errors"
	"net/http"
	"testing"

	llmrouter "github.com/bluefunda/llmrouter"
	oai "github.com/openai/openai-go"
	"github.com/openai/openai-go/packages/param"
)

func TestConvertMessages_System(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleSystem, Content: "you are helpful"},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfSystem == nil {
		t.Fatal("expected system message")
	}
	got := result[0].OfSystem.Content.OfString.Value
	if got != "you are helpful" {
		t.Errorf("expected 'you are helpful', got %q", got)
	}
}

func TestConvertMessages_UserPlainText(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleUser, Content: "hello"},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfUser == nil {
		t.Fatal("expected user message")
	}
}

func TestConvertMessages_UserStringOnly(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleUser, ContentParts: []llmrouter.ContentPart{
			{Type: "text", Text: "hi"},
		}},
	}
	result := convertMessages(msgs, convertOptions{stringOnly: true})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfUser == nil {
		t.Fatal("expected user message")
	}
}

func TestConvertMessages_UserMultiPart(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleUser, ContentParts: []llmrouter.ContentPart{
			{Type: "text", Text: "describe this"},
			{Type: "image_url", ImageURL: &llmrouter.ImageURL{URL: "https://example.com/img.png"}},
		}},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfUser == nil {
		t.Fatal("expected user message")
	}
}

func TestConvertMessages_UserImageURLNilSkipped(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleUser, ContentParts: []llmrouter.ContentPart{
			{Type: "text", Text: "hello"},
			{Type: "image_url", ImageURL: nil},
		}},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
}

func TestConvertMessages_AssistantNoTools(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleAssistant, Content: "sure, I can help"},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfAssistant == nil {
		t.Fatal("expected assistant message")
	}
}

func TestConvertMessages_AssistantWithTools(t *testing.T) {
	msgs := []llmrouter.Message{
		{
			Role:    llmrouter.RoleAssistant,
			Content: "calling tool",
			ToolCalls: []llmrouter.ToolCall{
				{
					ID:   "call_abc",
					Type: "function",
					Function: llmrouter.FuncCall{
						Name:      "get_weather",
						Arguments: `{"location":"NYC"}`,
					},
				},
			},
		},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfAssistant == nil {
		t.Fatal("expected assistant message")
	}
	if len(result[0].OfAssistant.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(result[0].OfAssistant.ToolCalls))
	}
	tc := result[0].OfAssistant.ToolCalls[0]
	if tc.ID != "call_abc" {
		t.Errorf("expected ID call_abc, got %s", tc.ID)
	}
	if tc.Function.Name != "get_weather" {
		t.Errorf("expected function name get_weather, got %s", tc.Function.Name)
	}
}

func TestConvertMessages_AssistantWithToolsNoContent(t *testing.T) {
	msgs := []llmrouter.Message{
		{
			Role: llmrouter.RoleAssistant,
			ToolCalls: []llmrouter.ToolCall{
				{ID: "call_1", Function: llmrouter.FuncCall{Name: "f", Arguments: "{}"}},
			},
		},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1, got %d", len(result))
	}
	if result[0].OfAssistant == nil {
		t.Fatal("expected assistant")
	}
}

func TestConvertMessages_ToolRole(t *testing.T) {
	msgs := []llmrouter.Message{
		{Role: llmrouter.RoleTool, Content: `{"temp":72}`, ToolCallID: "call_abc"},
	}
	result := convertMessages(msgs, convertOptions{})
	if len(result) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result))
	}
	if result[0].OfTool == nil {
		t.Fatal("expected tool message")
	}
	if result[0].OfTool.ToolCallID != "call_abc" {
		t.Errorf("expected ToolCallID call_abc, got %s", result[0].OfTool.ToolCallID)
	}
}

func TestConvertTools_Basic(t *testing.T) {
	raw := json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}`)
	tools := []llmrouter.Tool{
		{
			Type: "function",
			Function: llmrouter.Function{
				Name:        "search",
				Description: "search the web",
				Parameters:  raw,
			},
		},
	}
	result := convertTools(tools)
	if len(result) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(result))
	}
	if result[0].Function.Name != "search" {
		t.Errorf("expected name search, got %s", result[0].Function.Name)
	}
	if !result[0].Function.Description.Valid() || result[0].Function.Description.Value != "search the web" {
		t.Errorf("unexpected description: %v", result[0].Function.Description)
	}
}

func TestConvertTools_NilParameters(t *testing.T) {
	tools := []llmrouter.Tool{
		{
			Function: llmrouter.Function{
				Name: "noop",
			},
		},
	}
	result := convertTools(tools)
	if len(result) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(result))
	}
}

func TestConvertToolChoice_Auto(t *testing.T) {
	tc := &llmrouter.ToolChoice{Type: "auto"}
	result := convertToolChoice(tc)
	if !result.OfAuto.Valid() || result.OfAuto.Value != "auto" {
		t.Errorf("expected auto, got %+v", result)
	}
}

func TestConvertToolChoice_None(t *testing.T) {
	tc := &llmrouter.ToolChoice{Type: "none"}
	result := convertToolChoice(tc)
	if !result.OfAuto.Valid() || result.OfAuto.Value != "none" {
		t.Errorf("expected none, got %+v", result)
	}
}

func TestConvertToolChoice_Required(t *testing.T) {
	tc := &llmrouter.ToolChoice{Type: "required"}
	result := convertToolChoice(tc)
	if !result.OfAuto.Valid() || result.OfAuto.Value != "required" {
		t.Errorf("expected required, got %+v", result)
	}
}

func TestConvertToolChoice_Function(t *testing.T) {
	tc := &llmrouter.ToolChoice{Type: "function", Function: &llmrouter.FuncRef{Name: "get_weather"}}
	result := convertToolChoice(tc)
	if result.OfChatCompletionNamedToolChoice == nil {
		t.Fatal("expected named tool choice")
	}
	if result.OfChatCompletionNamedToolChoice.Function.Name != "get_weather" {
		t.Errorf("expected get_weather, got %s", result.OfChatCompletionNamedToolChoice.Function.Name)
	}
}

func TestConvertToolChoice_FunctionNilRef(t *testing.T) {
	tc := &llmrouter.ToolChoice{Type: "function", Function: nil}
	result := convertToolChoice(tc)
	if result.OfChatCompletionNamedToolChoice != nil {
		t.Error("expected empty result when function ref is nil")
	}
	if param.IsOmitted(result.OfAuto) == false {
		t.Error("expected OfAuto to be omitted")
	}
}

func TestConvertToolChoice_Nil(t *testing.T) {
	result := convertToolChoice(nil)
	_ = result // should not panic
}

func TestConvertStreamToolCalls(t *testing.T) {
	idx := int64(0)
	calls := []oai.ChatCompletionChunkChoiceDeltaToolCall{
		{
			Index: idx,
			ID:    "call_1",
			Function: oai.ChatCompletionChunkChoiceDeltaToolCallFunction{
				Name:      "get_weather",
				Arguments: `{"loc":`,
			},
		},
	}
	result := convertStreamToolCalls(calls)
	if len(result) != 1 {
		t.Fatalf("expected 1, got %d", len(result))
	}
	if result[0].ID != "call_1" {
		t.Errorf("expected ID call_1, got %s", result[0].ID)
	}
	if result[0].Function.Name != "get_weather" {
		t.Errorf("expected get_weather, got %s", result[0].Function.Name)
	}
	if result[0].Index == nil || *result[0].Index != 0 {
		t.Errorf("expected index 0, got %v", result[0].Index)
	}
}

func TestWrapError_Nil(t *testing.T) {
	if wrapError("openai", nil) != nil {
		t.Error("expected nil")
	}
}

func TestWrapError_Generic(t *testing.T) {
	err := errors.New("something went wrong")
	wrapped := wrapError("openai", err)
	var apiErr *llmrouter.APIError
	if !errors.As(wrapped, &apiErr) {
		t.Fatal("expected APIError")
	}
	if apiErr.Provider != "openai" {
		t.Errorf("expected provider openai, got %s", apiErr.Provider)
	}
}

func makeOAIError(statusCode int) *oai.Error {
	req, _ := http.NewRequest(http.MethodPost, "https://api.openai.com/v1/chat/completions", nil)
	resp := &http.Response{StatusCode: statusCode, Request: req}
	return &oai.Error{StatusCode: statusCode, Request: req, Response: resp}
}

func TestWrapError_RateLimited(t *testing.T) {
	wrapped := wrapError("openai", makeOAIError(http.StatusTooManyRequests))
	if !errors.Is(wrapped, llmrouter.ErrRateLimited) {
		t.Errorf("expected ErrRateLimited, got %v", wrapped)
	}
}

func TestWrapError_AuthFailed_401(t *testing.T) {
	wrapped := wrapError("openai", makeOAIError(http.StatusUnauthorized))
	if !errors.Is(wrapped, llmrouter.ErrAuthFailed) {
		t.Errorf("expected ErrAuthFailed, got %v", wrapped)
	}
}

func TestWrapError_AuthFailed_403(t *testing.T) {
	wrapped := wrapError("openai", makeOAIError(http.StatusForbidden))
	if !errors.Is(wrapped, llmrouter.ErrAuthFailed) {
		t.Errorf("expected ErrAuthFailed, got %v", wrapped)
	}
}

func TestWrapError_InvalidRequest(t *testing.T) {
	wrapped := wrapError("openai", makeOAIError(http.StatusBadRequest))
	if !errors.Is(wrapped, llmrouter.ErrInvalidRequest) {
		t.Errorf("expected ErrInvalidRequest, got %v", wrapped)
	}
}

func TestConvertResponse_Basic(t *testing.T) {
	resp := &oai.ChatCompletion{
		ID:    "chatcmpl-123",
		Model: "gpt-4o",
		Choices: []oai.ChatCompletionChoice{
			{
				Index: 0,
				Message: oai.ChatCompletionMessage{
					Role:    "assistant",
					Content: "Hello!",
				},
				FinishReason: "stop",
			},
		},
		Usage: oai.CompletionUsage{
			PromptTokens:     10,
			CompletionTokens: 5,
			TotalTokens:      15,
		},
	}
	result := convertResponse(resp, "openai")
	if result.ID != "chatcmpl-123" {
		t.Errorf("unexpected ID: %s", result.ID)
	}
	if result.Provider != "openai" {
		t.Errorf("unexpected provider: %s", result.Provider)
	}
	if len(result.Choices) != 1 {
		t.Fatalf("expected 1 choice, got %d", len(result.Choices))
	}
	if result.Choices[0].Message.Content != "Hello!" {
		t.Errorf("unexpected content: %s", result.Choices[0].Message.Content)
	}
	if result.Usage == nil {
		t.Fatal("expected usage")
	}
	if result.Usage.TotalTokens != 15 {
		t.Errorf("expected 15 total tokens, got %d", result.Usage.TotalTokens)
	}
}

func TestConvertResponse_WithToolCalls(t *testing.T) {
	resp := &oai.ChatCompletion{
		ID:    "chatcmpl-456",
		Model: "gpt-4o",
		Choices: []oai.ChatCompletionChoice{
			{
				Index: 0,
				Message: oai.ChatCompletionMessage{
					Role: "assistant",
					ToolCalls: []oai.ChatCompletionMessageToolCall{
						{
							ID:   "call_xyz",
							Type: "function",
							Function: oai.ChatCompletionMessageToolCallFunction{
								Name:      "search",
								Arguments: `{"q":"go lang"}`,
							},
						},
					},
				},
				FinishReason: "tool_calls",
			},
		},
		Usage: oai.CompletionUsage{TotalTokens: 20},
	}
	result := convertResponse(resp, "openai")
	if len(result.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(result.Choices[0].Message.ToolCalls))
	}
	if result.Choices[0].Message.ToolCalls[0].ID != "call_xyz" {
		t.Errorf("unexpected tool call ID: %s", result.Choices[0].Message.ToolCalls[0].ID)
	}
}

func TestConvertResponse_NoUsage(t *testing.T) {
	resp := &oai.ChatCompletion{
		ID:    "chatcmpl-789",
		Model: "gpt-4o",
		Choices: []oai.ChatCompletionChoice{
			{
				Index:        0,
				Message:      oai.ChatCompletionMessage{Role: "assistant", Content: "hi"},
				FinishReason: "stop",
			},
		},
	}
	result := convertResponse(resp, "openai")
	if result.Usage != nil {
		t.Error("expected nil usage when TotalTokens is 0")
	}
}

func TestCachedPromptTokens_OpenAIStandardField(t *testing.T) {
	var usage oai.CompletionUsage
	raw := `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":80}}`
	if err := json.Unmarshal([]byte(raw), &usage); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got := cachedPromptTokens(usage); got != 80 {
		t.Errorf("expected 80 cached tokens, got %d", got)
	}
}

func TestCachedPromptTokens_DeepSeekFallback(t *testing.T) {
	var usage oai.CompletionUsage
	raw := `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_cache_hit_tokens":64,"prompt_cache_miss_tokens":36}`
	if err := json.Unmarshal([]byte(raw), &usage); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got := cachedPromptTokens(usage); got != 64 {
		t.Errorf("expected 64 cached tokens from DeepSeek fallback, got %d", got)
	}
}

func TestCachedPromptTokens_PrefersStandardFieldOverFallback(t *testing.T) {
	// If a provider ever populated both fields, the OpenAI-standard one wins.
	var usage oai.CompletionUsage
	raw := `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":80},"prompt_cache_hit_tokens":64}`
	if err := json.Unmarshal([]byte(raw), &usage); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got := cachedPromptTokens(usage); got != 80 {
		t.Errorf("expected 80 (standard field takes priority), got %d", got)
	}
}

func TestCachedPromptTokens_NoCacheFields(t *testing.T) {
	var usage oai.CompletionUsage
	raw := `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}`
	if err := json.Unmarshal([]byte(raw), &usage); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got := cachedPromptTokens(usage); got != 0 {
		t.Errorf("expected 0 cached tokens, got %d", got)
	}
}

func TestCachedPromptTokens_ZeroValueUsage(t *testing.T) {
	var usage oai.CompletionUsage // never unmarshaled: RawJSON() == ""
	if got := cachedPromptTokens(usage); got != 0 {
		t.Errorf("expected 0 for zero-value usage, got %d", got)
	}
}

func TestConvertResponse_DeepSeekCacheHitTokens(t *testing.T) {
	raw := `{
		"id": "chatcmpl-ds1",
		"model": "deepseek-chat",
		"choices": [
			{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
		],
		"usage": {
			"prompt_tokens": 100,
			"completion_tokens": 20,
			"total_tokens": 120,
			"prompt_cache_hit_tokens": 64,
			"prompt_cache_miss_tokens": 36
		}
	}`
	var resp oai.ChatCompletion
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	result := convertResponse(&resp, "deepseek")
	if result.Usage == nil {
		t.Fatal("expected usage")
	}
	if result.Usage.CachedPromptTokens != 64 {
		t.Errorf("expected 64 cached prompt tokens, got %d", result.Usage.CachedPromptTokens)
	}
}

// Bedrock usage, as returned by us.amazon.ergo-1.0 on bedrock-runtime /openai/v1.
const bedrockCacheWriteUsage = `{"completion_tokens":16,"prompt_tokens":2104,"total_tokens":2120,` +
	`"prompt_tokens_details":{"audio_tokens":0,"cache_write_tokens":2100,"cached_tokens":0}}`

func TestCacheWriteTokens_Bedrock(t *testing.T) {
	var usage oai.CompletionUsage
	if err := json.Unmarshal([]byte(bedrockCacheWriteUsage), &usage); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got := cacheWriteTokens(usage); got != 2100 {
		t.Errorf("expected 2100 cache-write tokens, got %d", got)
	}
}

func TestCacheWriteTokens_NotReported(t *testing.T) {
	for _, raw := range []string{
		`{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}`,
		`{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":80}}`,
	} {
		var usage oai.CompletionUsage
		if err := json.Unmarshal([]byte(raw), &usage); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if got := cacheWriteTokens(usage); got != 0 {
			t.Errorf("%s: expected 0 cache-write tokens, got %d", raw, got)
		}
	}
	if got := cacheWriteTokens(oai.CompletionUsage{}); got != 0 {
		t.Errorf("zero-value usage: expected 0, got %d", got)
	}
}

func TestConvertResponse_BedrockCacheWriteTokens(t *testing.T) {
	raw := `{"id":"chatcmpl-b1","model":"us.amazon.ergo-1.0","choices":[` +
		`{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],` +
		`"usage":` + bedrockCacheWriteUsage + `}`
	var resp oai.ChatCompletion
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	u := convertResponse(&resp, "bluefunda").Usage
	if u == nil || u.CacheCreationTokens != 2100 || u.CachedPromptTokens != 0 {
		t.Fatalf("usage = %+v, want 2100 cache-write and 0 cached tokens", u)
	}
}

func TestConvertChunkResponse_BedrockCacheReadAndWrite(t *testing.T) {
	raw := `{"id":"chatcmpl-b2","model":"us.amazon.ergo-1.0","choices":[],"usage":` +
		`{"completion_tokens":16,"prompt_tokens":2104,"total_tokens":2120,` +
		`"prompt_tokens_details":{"cache_write_tokens":4,"cached_tokens":2100}}}`
	var chunk oai.ChatCompletionChunk
	if err := json.Unmarshal([]byte(raw), &chunk); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	u := convertChunkResponse(&chunk, "bluefunda").Usage
	if u == nil || u.CacheCreationTokens != 4 || u.CachedPromptTokens != 2100 {
		t.Fatalf("usage = %+v, want 4 cache-write and 2100 cached tokens", u)
	}
}
