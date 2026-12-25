package anthropic

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

const (
	idleTestTimeout   = 200 * time.Millisecond
	idleTestPingGap   = 40 * time.Millisecond
	idleTestPingCount = 8
)

func idleTestModels() map[string][]Option {
	return map[string][]Option{
		"messages":        nil,
		"message threads": {WithMessageThreads()},
	}
}

func idleTestHead() string {
	return anthropicSSEEvent("message_start", `{"type":"message_start","message":{"id":"msg_idle","type":"message","role":"assistant","model":"claude-sonnet-4-20250514","content":[],"stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}`) +
		anthropicSSEEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)
}

func idleTestTail() string {
	return anthropicSSEEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}`) +
		anthropicSSEEvent("content_block_stop", `{"type":"content_block_stop","index":0}`) +
		anthropicSSEEvent("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}`) +
		anthropicSSEEvent("message_stop", `{"type":"message_stop"}`)
}

func serveIdleStream(t *testing.T, script func(r *http.Request, send func(chunk string))) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		script(r, func(chunk string) {
			_, _ = io.WriteString(w, chunk)
			w.(http.Flusher).Flush()
		})
	}))
	t.Cleanup(server.Close)
	return server
}

func idleStream(t *testing.T, url string, opts []Option) fantasy.StreamResponse {
	t.Helper()
	provider, err := New(append([]Option{WithAPIKey("test-api-key"), WithBaseURL(url)}, opts...)...)
	require.NoError(t, err)
	model, err := provider.LanguageModel(t.Context(), "claude-sonnet-4-20250514")
	require.NoError(t, err)
	stream, err := fantasy.StreamWithIdleTimeout(t.Context(), model, fantasy.Call{Prompt: testPrompt()}, idleTestTimeout)
	require.NoError(t, err)
	return stream
}

func TestStreamIdleTimeout_PingEventsKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	for name, opts := range idleTestModels() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			server := serveIdleStream(t, func(_ *http.Request, send func(string)) {
				send(idleTestHead())
				for range idleTestPingCount {
					time.Sleep(idleTestPingGap)
					send(anthropicSSEEvent("ping", `{"type":"ping"}`))
				}
				send(idleTestTail())
			})

			var parts []fantasy.StreamPart
			for part := range idleStream(t, server.URL, opts) {
				require.NotEqual(t, fantasy.StreamPartTypeError, part.Type, "unexpected error: %v", part.Error)
				parts = append(parts, part)
			}
			require.NotEmpty(t, parts)
			require.Equal(t, fantasy.StreamPartTypeFinish, parts[len(parts)-1].Type)
		})
	}
}

func TestStreamIdleTimeout_MessageStopDoesNotRequireEOF(t *testing.T) {
	t.Parallel()

	for name, opts := range idleTestModels() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			server := serveIdleStream(t, func(r *http.Request, send func(string)) {
				send(idleTestHead() + idleTestTail())
				<-r.Context().Done()
			})
			var last fantasy.StreamPart
			for part := range idleStream(t, server.URL, opts) {
				require.NoError(t, part.Error)
				last = part
			}
			require.Equal(t, fantasy.StreamPartTypeFinish, last.Type)
		})
	}
}

func TestStreamIdleTimeout_ASilentStreamIsCutOff(t *testing.T) {
	t.Parallel()

	for name, opts := range idleTestModels() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			requestEnded := make(chan struct{})
			server := serveIdleStream(t, func(r *http.Request, send func(string)) {
				defer close(requestEnded)
				send(idleTestHead())
				<-r.Context().Done()
			})

			var last fantasy.StreamPart
			for part := range idleStream(t, server.URL, opts) {
				last = part
			}
			require.Equal(t, fantasy.StreamPartTypeError, last.Type)
			require.ErrorIs(t, last.Error, fantasy.ErrStreamIdleTimeout)
			require.NotErrorIs(t, last.Error, context.Canceled)
			var providerErr *fantasy.ProviderError
			require.ErrorAs(t, last.Error, &providerErr)
			require.True(t, providerErr.IsRetryable())

			select {
			case <-requestEnded:
			case <-time.After(5 * time.Second):
				t.Fatal("the server never saw the request end")
			}
		})
	}
}

func idleToolHead() string {
	return anthropicSSEEvent("message_start", `{"type":"message_start","message":{"id":"msg_idle","type":"message","role":"assistant","model":"claude-sonnet-4-20250514","content":[],"stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}`) +
		anthropicSSEEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"generate_object","input":{}}}`)
}

func idleToolTail() string {
	return anthropicSSEEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"answer\":\"hi\"}"}}`) +
		anthropicSSEEvent("content_block_stop", `{"type":"content_block_stop","index":0}`) +
		anthropicSSEEvent("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":1}}`) +
		anthropicSSEEvent("message_stop", `{"type":"message_stop"}`)
}

func idleObjectStream(t *testing.T, url string, opts []Option) fantasy.ObjectStreamResponse {
	t.Helper()
	provider, err := New(append([]Option{WithAPIKey("test-api-key"), WithBaseURL(url)}, opts...)...)
	require.NoError(t, err)
	model, err := provider.LanguageModel(t.Context(), "claude-sonnet-4-20250514")
	require.NoError(t, err)
	stream, err := fantasy.StreamObjectWithIdleTimeout(t.Context(), model, fantasy.ObjectCall{
		Prompt: testPrompt(),
		Schema: fantasy.Schema{
			Type:       "object",
			Properties: map[string]*fantasy.Schema{"answer": {Type: "string"}},
			Required:   []string{"answer"},
		},
	}, idleTestTimeout)
	require.NoError(t, err)
	return stream
}

func TestStreamObjectIdleTimeout_PingEventsKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	for name, opts := range idleTestModels() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			server := serveIdleStream(t, func(_ *http.Request, send func(string)) {
				send(idleToolHead())
				for range idleTestPingCount {
					time.Sleep(idleTestPingGap)
					send(anthropicSSEEvent("ping", `{"type":"ping"}`))
				}
				send(idleToolTail())
			})

			var parts []fantasy.ObjectStreamPart
			for part := range idleObjectStream(t, server.URL, opts) {
				require.NotEqual(t, fantasy.ObjectStreamPartTypeError, part.Type, "unexpected error: %v", part.Error)
				parts = append(parts, part)
			}
			require.NotEmpty(t, parts)
			require.Equal(t, fantasy.ObjectStreamPartTypeFinish, parts[len(parts)-1].Type)
		})
	}
}

func TestStreamObjectIdleTimeout_ASilentStreamIsCutOff(t *testing.T) {
	t.Parallel()

	for name, opts := range idleTestModels() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			requestEnded := make(chan struct{})
			server := serveIdleStream(t, func(r *http.Request, send func(string)) {
				defer close(requestEnded)
				send(idleToolHead())
				<-r.Context().Done()
			})

			var last fantasy.ObjectStreamPart
			for part := range idleObjectStream(t, server.URL, opts) {
				last = part
			}
			require.Equal(t, fantasy.ObjectStreamPartTypeError, last.Type)
			require.ErrorIs(t, last.Error, fantasy.ErrStreamIdleTimeout)
			require.NotErrorIs(t, last.Error, context.Canceled)
			var providerErr *fantasy.ProviderError
			require.ErrorAs(t, last.Error, &providerErr)
			require.True(t, providerErr.IsRetryable())

			select {
			case <-requestEnded:
			case <-time.After(5 * time.Second):
				t.Fatal("the server never saw the request end")
			}
		})
	}
}
