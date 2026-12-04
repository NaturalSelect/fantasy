package openai

import (
	"maps"
	"slices"
	"strings"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/internal/httpheaders"
	"github.com/charmbracelet/openai-go/option"
)

// NOTE: Per-call User-Agent and headers can only travel in a WebSocket handshake.
func callHandshakeKey(userAgent string, headers map[string]string) string {
	var key strings.Builder
	if ua, ok := httpheaders.CallUserAgent(userAgent); ok {
		key.WriteString("User-Agent: " + ua + "\n")
	}
	callHeaders, _ := httpheaders.CallHeaders(headers)
	for _, name := range slices.Sorted(maps.Keys(callHeaders)) {
		key.WriteString(name + ": " + callHeaders[name] + "\n")
	}
	return key.String()
}

// callUARequestOptions returns per-request options that override the
// client-level User-Agent header when the Call carries agent-level UA
// settings.
//
// When noDefaultUA is true the SDK's own User-Agent is preserved and no
// override is applied (needed for providers like OpenRouter, which reject
// User-Agent headers they don't expect).
func callUARequestOptions(call fantasy.Call) []option.RequestOption {
	if ua, ok := httpheaders.CallUserAgent(call.UserAgent); ok {
		return []option.RequestOption{option.WithHeader("User-Agent", ua)}
	}
	return nil
}

// objectCallUARequestOptions returns per-request options that override the
// client-level User-Agent header when the ObjectCall carries agent-level UA
// settings.
func objectCallUARequestOptions(call fantasy.ObjectCall) []option.RequestOption {
	if ua, ok := httpheaders.CallUserAgent(call.UserAgent); ok {
		return []option.RequestOption{option.WithHeader("User-Agent", ua)}
	}
	return nil
}

func callHeadersRequestOptions(call fantasy.Call) []option.RequestOption {
	headers, ok := httpheaders.CallHeaders(call.Headers)
	if !ok {
		return nil
	}
	opts := make([]option.RequestOption, 0, len(headers))
	for k, v := range headers {
		opts = append(opts, option.WithHeader(k, v))
	}
	return opts
}

func objectCallHeadersRequestOptions(call fantasy.ObjectCall) []option.RequestOption {
	headers, ok := httpheaders.CallHeaders(call.Headers)
	if !ok {
		return nil
	}
	opts := make([]option.RequestOption, 0, len(headers))
	for k, v := range headers {
		opts = append(opts, option.WithHeader(k, v))
	}
	return opts
}

// imageCallRequestOptions returns the per-request User-Agent and header
// overrides carried by an ImageCall.
func imageCallRequestOptions(call fantasy.ImageCall) []option.RequestOption {
	var opts []option.RequestOption
	if ua, ok := httpheaders.CallUserAgent(call.UserAgent); ok {
		opts = append(opts, option.WithHeader("User-Agent", ua))
	}
	if headers, ok := httpheaders.CallHeaders(call.Headers); ok {
		for k, v := range headers {
			opts = append(opts, option.WithHeader(k, v))
		}
	}
	return opts
}

// embeddingCallRequestOptions returns the per-request User-Agent and header
// overrides carried by an EmbeddingCall.
func embeddingCallRequestOptions(call fantasy.EmbeddingCall) []option.RequestOption {
	var opts []option.RequestOption
	if ua, ok := httpheaders.CallUserAgent(call.UserAgent); ok {
		opts = append(opts, option.WithHeader("User-Agent", ua))
	}
	if headers, ok := httpheaders.CallHeaders(call.Headers); ok {
		for k, v := range headers {
			opts = append(opts, option.WithHeader(k, v))
		}
	}
	return opts
}
