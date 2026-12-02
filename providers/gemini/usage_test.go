package gemini

import (
	"testing"

	"google.golang.org/genai"
)

// Gemini reports thinking tokens apart from the answer; both are billed as
// output, so CompletionTokens must include them.
func TestAccumulatorUsage_IncludesThoughts(t *testing.T) {
	a := &accumulator{meta: &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount: 1000, CandidatesTokenCount: 200, ThoughtsTokenCount: 300,
		TotalTokenCount: 1500, CachedContentTokenCount: 600,
	}}
	u := a.usage()
	if u.CompletionTokens != 500 || u.PromptTokens != 1000 || u.CachedPromptTokens != 600 || u.TotalTokens != 1500 {
		t.Errorf("usage = %+v", *u)
	}
	if r := u.CacheHitRate(); r != 0.6 {
		t.Errorf("CacheHitRate = %v, want 0.6", r)
	}
}
