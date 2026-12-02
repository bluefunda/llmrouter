package llmrouter

// Option configures the Router
type Option func(*Router)

// WithProvider registers a provider with the router
func WithProvider(name string, p Provider) Option {
	return func(r *Router) {
		if _, exists := r.providers[name]; !exists {
			r.providerOrder = append(r.providerOrder, name)
		}
		r.providers[name] = p
	}
}

// WithModelMapping maps a model to a specific provider
func WithModelMapping(model, provider string) Option {
	return func(r *Router) {
		r.modelMap[model] = provider
	}
}

// WithFallback sets fallback providers in priority order
func WithFallback(providers ...string) Option {
	return func(r *Router) {
		r.fallbacks = providers
	}
}

// WithPriceTable replaces the default price table used for cost calculation.
// Callers can extend DefaultPrices with MergePrices, or supply a fully custom map.
func WithPriceTable(prices map[string]ModelPrice) Option {
	return func(r *Router) {
		r.priceTable = prices
	}
}

// WithMiddleware adds middleware to the processing chain.
// Use this with middleware from the middleware package:
//
//	import "github.com/bluefunda/llmrouter/middleware"
//
//	router := llmrouter.New(
//	    llmrouter.WithMiddleware(
//	        middleware.Retry(3, time.Second),
//	        middleware.Timeout(60*time.Second),
//	    ),
//	)
func WithMiddleware(m ...MiddlewareFunc) Option {
	return func(r *Router) {
		r.middleware = append(r.middleware, m...)
	}
}

// WithRoutingPolicy sets the RoutingPolicy used to select among candidate
// models. Optional — if not set, the router uses its built-in static
// resolution (explicit mapping → provider name match → ordered model-list
// scan) and behaves exactly as it did before RoutingPolicy existed.
func WithRoutingPolicy(p RoutingPolicy) Option {
	return func(r *Router) {
		r.policy = p
	}
}

// WithModelConfig registers tier/cost metadata for a model, consulted by
// RoutingPolicy implementations. Has no effect unless a RoutingPolicy is
// also configured via WithRoutingPolicy.
func WithModelConfig(cfg ModelConfig) Option {
	return func(r *Router) {
		r.modelConfigs[cfg.Model] = cfg
	}
}
