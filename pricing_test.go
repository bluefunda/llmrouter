package llmrouter

import (
	"math"
	"testing"
)

func TestCalculateCost_KnownModel(t *testing.T) {
	usage := &Usage{PromptTokens: 1000, CompletionTokens: 500, TotalTokens: 1500}
	cost := CalculateCost("gpt-4o", usage, DefaultPrices)
	// 1000 * 2.50/1M + 500 * 10.00/1M = 0.0025 + 0.005 = 0.0075
	want := 0.0075
	if math.Abs(cost-want) > 1e-9 {
		t.Errorf("expected %v, got %v", want, cost)
	}
}

func TestCalculateCost_CachedTokens(t *testing.T) {
	usage := &Usage{
		PromptTokens:       1000,
		CachedPromptTokens: 800,
		CompletionTokens:   200,
		TotalTokens:        1200,
	}
	cost := CalculateCost("gpt-4o", usage, DefaultPrices)
	// uncached: 200 * 2.50/1M = 0.0005
	// cached:   800 * 1.25/1M = 0.001
	// output:   200 * 10.00/1M = 0.002
	// total = 0.0035
	want := 0.0035
	if math.Abs(cost-want) > 1e-9 {
		t.Errorf("expected %v, got %v", want, cost)
	}
}

func TestCalculateCost_UnknownModel(t *testing.T) {
	usage := &Usage{PromptTokens: 100, CompletionTokens: 50, TotalTokens: 150}
	cost := CalculateCost("unknown-model-xyz", usage, DefaultPrices)
	if cost != 0 {
		t.Errorf("expected 0 for unknown model, got %v", cost)
	}
}

func TestCalculateCost_NilUsage(t *testing.T) {
	cost := CalculateCost("gpt-4o", nil, DefaultPrices)
	if cost != 0 {
		t.Errorf("expected 0 for nil usage, got %v", cost)
	}
}

func TestCalculateCost_EmptyPrices(t *testing.T) {
	usage := &Usage{PromptTokens: 100, CompletionTokens: 50, TotalTokens: 150}
	cost := CalculateCost("gpt-4o", usage, map[string]ModelPrice{})
	if cost != 0 {
		t.Errorf("expected 0 for empty price table, got %v", cost)
	}
}

func TestCalculateCost_CustomPriceTable(t *testing.T) {
	prices := map[string]ModelPrice{
		"custom-model": {InputPerMillion: 1.00, OutputPerMillion: 2.00},
	}
	usage := &Usage{PromptTokens: 1_000_000, CompletionTokens: 1_000_000, TotalTokens: 2_000_000}
	cost := CalculateCost("custom-model", usage, prices)
	if math.Abs(cost-3.00) > 1e-9 {
		t.Errorf("expected 3.00, got %v", cost)
	}
}

func TestCalculateCost_AnthropicModel(t *testing.T) {
	usage := &Usage{
		PromptTokens:       500,
		CachedPromptTokens: 400,
		CompletionTokens:   100,
		TotalTokens:        600,
	}
	cost := CalculateCost("claude-sonnet-4-20250514", usage, DefaultPrices)
	// uncached: 100 * 3.00/1M = 0.0003
	// cached:   400 * 0.30/1M = 0.00012
	// output:   100 * 15.00/1M = 0.0015
	// total = 0.00192
	want := 0.00192
	if math.Abs(cost-want) > 1e-9 {
		t.Errorf("expected %v, got %v", want, cost)
	}
}

func TestUsage_CacheHitRate(t *testing.T) {
	u := &Usage{PromptTokens: 1000, CachedPromptTokens: 400}
	got := u.CacheHitRate()
	want := 0.4
	if math.Abs(got-want) > 1e-9 {
		t.Errorf("expected %v, got %v", want, got)
	}
}

func TestUsage_CacheHitRate_NoTokens(t *testing.T) {
	u := &Usage{}
	if u.CacheHitRate() != 0 {
		t.Error("expected 0 for zero prompt tokens")
	}
}

func TestUsage_CacheHitRate_NilReceiver(t *testing.T) {
	var u *Usage
	if u.CacheHitRate() != 0 {
		t.Error("expected 0 for nil usage")
	}
}

func TestDefaultPrices_CoveredModels(t *testing.T) {
	required := []string{
		"gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini",
		"claude-opus-4-20250514", "claude-sonnet-4-20250514", "claude-3-5-haiku-20241022",
		"gemini-2.5-pro", "gemini-2.5-flash",
	}
	for _, model := range required {
		if _, ok := DefaultPrices[model]; !ok {
			t.Errorf("DefaultPrices missing entry for %q", model)
		}
	}
}

func TestCalculateCost_CacheWritesAndReads(t *testing.T) {
	prices := map[string]ModelPrice{"m": {InputPerMillion: 2, OutputPerMillion: 10, CacheReadPerMillion: 0.2}}
	u := &Usage{PromptTokens: 23012, CachedPromptTokens: 20000, CacheCreationTokens: 3000, CompletionTokens: 400}
	// 12×2 + 20000×0.2 + 3000×2.5 (1.25×input) + 400×10, per million
	want := (12*2 + 20000*0.2 + 3000*2.5 + 400*10) / 1e6
	if got := CalculateCost("m", u, prices); math.Abs(got-want) > 1e-12 {
		t.Errorf("cost = %v, want %v", got, want)
	}
	prices["m"] = ModelPrice{InputPerMillion: 2, OutputPerMillion: 10, CacheReadPerMillion: 0.2, CacheWritePerMillion: 4}
	want = (12*2 + 20000*0.2 + 3000*4 + 400*10) / 1e6
	if got := CalculateCost("m", u, prices); math.Abs(got-want) > 1e-12 {
		t.Errorf("explicit write price: cost = %v, want %v", got, want)
	}
}

// Usage from a provider that reports cached tokens outside the prompt count
// (Anthropic before the fix) must never make the input cost negative.
func TestCalculateCost_NeverNegative(t *testing.T) {
	prices := map[string]ModelPrice{"m": {InputPerMillion: 2, OutputPerMillion: 10, CacheReadPerMillion: 0.2}}
	u := &Usage{PromptTokens: 10, CachedPromptTokens: 20000, CompletionTokens: 0}
	if got := CalculateCost("m", u, prices); got < 0 {
		t.Errorf("cost = %v, want ≥ 0", got)
	}
}

func TestCalculateCost_ReadPriceFallsBackToInput(t *testing.T) {
	prices := map[string]ModelPrice{"m": {InputPerMillion: 1, OutputPerMillion: 1}}
	u := &Usage{PromptTokens: 1000, CachedPromptTokens: 1000}
	if got := CalculateCost("m", u, prices); math.Abs(got-0.001) > 1e-12 {
		t.Errorf("cost = %v, want 0.001", got)
	}
}

func TestMergePrices(t *testing.T) {
	extra := map[string]ModelPrice{"new-model": {InputPerMillion: 1}, "gpt-4o": {InputPerMillion: 9}}
	m := MergePrices(DefaultPrices, extra)
	if m["new-model"].InputPerMillion != 1 || m["gpt-4o"].InputPerMillion != 9 || m["gpt-4.1"].InputPerMillion != 2 {
		t.Errorf("merged = %+v", m)
	}
	if DefaultPrices["gpt-4o"].InputPerMillion != 2.50 {
		t.Error("MergePrices changed DefaultPrices")
	}
}

func TestUsage_CacheHitRate_Clamped(t *testing.T) {
	if r := (&Usage{PromptTokens: 10, CachedPromptTokens: 20000}).CacheHitRate(); r != 1 {
		t.Errorf("CacheHitRate = %v, want 1", r)
	}
}
