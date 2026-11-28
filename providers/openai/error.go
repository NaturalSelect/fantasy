package openai

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httputil"
	"regexp"
	"strconv"
	"strings"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/packages/ssestream"
)

var (
	openaiContextPattern        = regexp.MustCompile(`maximum context length (?:is|of) (\d+) tokens.*?(?:resulted in|requested) ~?(\d+) tokens`)
	alibabaContextPattern       = regexp.MustCompile(`Range of input length should be \[\d+,\s*(\d+)\]`)
	basetenContextPattern       = regexp.MustCompile(`Input length (\d+) exceeds the maximum allowed input length of (\d+) tokens`)
	fireworksContextPattern     = regexp.MustCompile(`The prompt is too long:\s*(\d+),\s*model maximum context length:\s*(\d+)`)
	parasailOneContextPattern   = regexp.MustCompile(`maximum context length is (\d+) tokens, but the prompt contains (\d+) input tokens`)
	parasailTwoContextPattern   = regexp.MustCompile(`maximum context length is (\d+) tokens\. However, you requested \d+ output tokens and your prompt contains at least (\d+) input tokens`)
	parasailThreeContextPattern = regexp.MustCompile(`maximum context length is (\d+) tokens\. However, your prompt contains (\d+) input tokens, which exceeds this limit`)
	vercelContextPattern        = regexp.MustCompile(`Input too long:\s*(\d+)\s*input tokens,\s*limit is\s*(\d+)`)
)

func toProviderErr(err error) error {
	if apiErr, ok := errors.AsType[*openai.Error](err); ok {
		message := toProviderErrMessage(apiErr)
		providerErr := &fantasy.ProviderError{
			Title:           cmp.Or(fantasy.ErrorTitleForStatusCode(apiErr.StatusCode), "provider request failed"),
			Message:         message,
			Cause:           apiErr,
			URL:             apiErr.Request.URL.String(),
			StatusCode:      apiErr.StatusCode,
			RequestBody:     redactedRequestDump(apiErr.Request),
			ResponseHeaders: toHeaderMap(apiErr.Response.Header),
			ResponseBody:    apiErr.DumpResponse(true),
			ErrorType:       cmp.Or(apiErr.Type, apiErr.Code),
		}

		parseContextTooLargeError(message, providerErr)

		return providerErr
	}

	// Mid-stream SSE error events surface as *ssestream.StreamError, not
	// *openai.Error, so they need their own classification path.
	if streamErr, ok := errors.AsType[*ssestream.StreamError](err); ok {
		return toProviderErrFromStreamError(streamErr)
	}

	// Wrap transient transport failures so `.IsRetryable()` works.
	return fantasy.WrapTransportError(err)
}

func redactedRequestDump(req *http.Request) []byte {
	const limit = 64 << 10
	const marker = "\n[truncated]"
	r := req.Clone(req.Context())
	for key := range r.Header {
		switch strings.ToLower(key) {
		case "authorization", "proxy-authorization", "api-key", "x-api-key", "cookie":
			r.Header[key] = []string{"[REDACTED]"}
		}
	}
	headers, _ := httputil.DumpRequest(r, false)
	var src io.Reader = bytes.NewReader(headers)
	// NOTE: edit uploads contain private files, even if a caller overrides Content-Type.
	mediaType, _, _ := strings.Cut(r.Header.Get("Content-Type"), ";")
	isJSON := strings.EqualFold(strings.TrimSpace(mediaType), "application/json")
	if isJSON && !strings.HasSuffix(r.URL.Path, "/images/edits") && r.GetBody != nil {
		if body, err := r.GetBody(); err == nil {
			defer body.Close()
			src = io.MultiReader(src, body)
		}
	}
	dump, _ := io.ReadAll(io.LimitReader(src, limit+1))
	if len(dump) > limit {
		dump = append(dump[:limit-len(marker)], marker...)
	}
	return dump
}

// streamErrorEnvelope mirrors the OpenAI-standard error envelope
// (`{"error": {"code", "message", "type"}}`) that arrives as an in-band
// SSE event on stream failure.
type streamErrorEnvelope struct {
	Error struct {
		Code    string `json:"code"`
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

func toProviderErrFromStreamError(streamErr *ssestream.StreamError) *fantasy.ProviderError {
	var envelope streamErrorEnvelope
	_ = json.Unmarshal(streamErr.Event.Data, &envelope) // best-effort; falls back to the raw message on parse failure.

	errType := cmp.Or(envelope.Error.Type, envelope.Error.Code)

	return &fantasy.ProviderError{
		Title:          "stream error",
		Message:        cmp.Or(envelope.Error.Message, streamErr.Message),
		Cause:          streamErr,
		ResponseBody:   streamErr.Event.Data,
		ErrorType:      errType,
		TransientError: fantasy.TransientStreamErrorTypes[errType],
	}
}

func parseContextTooLargeError(message string, providerErr *fantasy.ProviderError) {
	if matches := openaiContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[2])
		return
	}
	if matches := alibabaContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[1])
		return
	}
	if matches := basetenContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[2])
		return
	}
	if matches := fireworksContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[2])
		return
	}
	if matches := parasailOneContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[2])
		return
	}
	if matches := parasailTwoContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[2])
		return
	}
	if matches := parasailThreeContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[2])
		return
	}
	if matches := vercelContextPattern.FindStringSubmatch(message); matches != nil {
		providerErr.ContextTooLargeErr = true
		providerErr.ContextUsedTokens, _ = strconv.Atoi(matches[1])
		providerErr.ContextMaxTokens, _ = strconv.Atoi(matches[2])
	}
}

func toProviderErrMessage(apiErr *openai.Error) string {
	if apiErr.Message != "" {
		return apiErr.Message
	}

	// For some OpenAI-compatible providers, the SDK is not always able to parse
	// the error message correctly.
	// Fallback to returning the raw response body in such cases.
	data, _ := io.ReadAll(apiErr.Response.Body)
	return string(data)
}

func toHeaderMap(in http.Header) (out map[string]string) {
	out = make(map[string]string, len(in)*2)
	for k, v := range in {
		if l := len(v); l > 0 {
			out[k] = v[l-1]
			out[strings.ToLower(k)] = v[l-1]
		}
	}
	return out
}
