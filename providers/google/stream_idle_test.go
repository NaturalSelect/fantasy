package google

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

const (
	idleTestTimeout    = 200 * time.Millisecond
	idleTestChunkGap   = 40 * time.Millisecond
	idleTestChunkCount = 8
)

func serveIdleChunks(t *testing.T, script func(r *http.Request, send func(candidate map[string]any))) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		script(r, func(candidate map[string]any) {
			encoded, err := json.Marshal(map[string]any{
				"candidates":    []map[string]any{candidate},
				"usageMetadata": map[string]any{"promptTokenCount": 5, "candidatesTokenCount": 4, "totalTokenCount": 9},
			})
			require.NoError(t, err)
			_, _ = w.Write([]byte("data: " + string(encoded) + "\r\n\r\n"))
			w.(http.Flusher).Flush()
		})
	}))
	t.Cleanup(server.Close)
	return server
}

func idleTextCandidate(text string) map[string]any {
	return map[string]any{"content": map[string]any{"role": "model", "parts": []map[string]any{{"text": text}}}}
}

func idleEmptyCandidate() map[string]any {
	return map[string]any{"content": map[string]any{"role": "model", "parts": []map[string]any{}}}
}

func idleObjectParts(t *testing.T, url string) []fantasy.ObjectStreamPart {
	t.Helper()
	stream, err := fantasy.StreamObjectWithIdleTimeout(t.Context(), objectStreamModel(t, url), objectStreamCall(), idleTestTimeout)
	require.NoError(t, err)
	var parts []fantasy.ObjectStreamPart
	for part := range stream {
		parts = append(parts, part)
	}
	require.NotEmpty(t, parts)
	return parts
}

func TestStreamIdleTimeout_ChunksWithoutTextKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	server := serveIdleChunks(t, func(_ *http.Request, send func(map[string]any)) {
		for range idleTestChunkCount {
			send(idleEmptyCandidate())
			time.Sleep(idleTestChunkGap)
		}
		last := idleTextCandidate("hello")
		last["finishReason"] = "STOP"
		send(last)
	})

	stream, err := fantasy.StreamWithIdleTimeout(t.Context(), objectStreamModel(t, server.URL), fantasy.Call{Prompt: objectStreamCall().Prompt}, idleTestTimeout)
	require.NoError(t, err)
	var last fantasy.StreamPart
	for part := range stream {
		require.NoError(t, part.Error)
		last = part
	}
	require.Equal(t, fantasy.StreamPartTypeFinish, last.Type)
}

func TestStreamObjectIdleTimeout_ChunksWithoutAnObjectKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	server := serveIdleChunks(t, func(_ *http.Request, send func(map[string]any)) {
		// NOTE: Chunks with no text make no object part, so only the provider's own report keeps the clock running.
		for range idleTestChunkCount {
			send(idleEmptyCandidate())
			time.Sleep(idleTestChunkGap)
		}
		send(idleTextCandidate(`{"answer":"hello"}`))
		last := idleEmptyCandidate()
		last["finishReason"] = "STOP"
		send(last)
	})

	parts := idleObjectParts(t, server.URL)

	for _, part := range parts {
		require.NotEqual(t, fantasy.ObjectStreamPartTypeError, part.Type, "unexpected error: %v", part.Error)
	}
	require.Equal(t, fantasy.ObjectStreamPartTypeFinish, parts[len(parts)-1].Type)
}

func TestStreamObjectIdleTimeout_ASilentStreamIsCutOff(t *testing.T) {
	t.Parallel()

	requestEnded := make(chan struct{})
	server := serveIdleChunks(t, func(r *http.Request, send func(map[string]any)) {
		defer close(requestEnded)
		send(idleTextCandidate(`{"answer":"hello"}`))
		<-r.Context().Done()
	})

	parts := idleObjectParts(t, server.URL)

	last := parts[len(parts)-1]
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
}
