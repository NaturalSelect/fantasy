package google

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

type seenRequest struct {
	path            string
	contentEncoding string
	body            string
	wire            []byte
}

// compressionServer answers with the statuses in responses, one per arrival,
// and records every request it received, inflating gzip the way the Gemini
// API does.
type compressionServer struct {
	server    *httptest.Server
	mu        sync.Mutex
	requests  []seenRequest
	responses []int
}

func newCompressionServer(t *testing.T, responses ...int) *compressionServer {
	t.Helper()
	cs := &compressionServer{responses: responses}
	cs.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		require.NoError(t, err)

		seen := seenRequest{path: r.URL.Path, contentEncoding: r.Header.Get("Content-Encoding"), body: string(raw), wire: raw}
		if seen.contentEncoding == "gzip" {
			zr, gzErr := gzip.NewReader(bytes.NewReader(raw))
			require.NoError(t, gzErr)
			inflated, gzErr := io.ReadAll(zr)
			require.NoError(t, gzErr)
			seen.body = string(inflated)
		}

		cs.mu.Lock()
		cs.requests = append(cs.requests, seen)
		index := len(cs.requests) - 1
		cs.mu.Unlock()

		status := http.StatusOK
		if index < len(cs.responses) {
			status = cs.responses[index]
		}
		if status != http.StatusOK {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"error":{"code":` + fmt.Sprint(status) + `,"message":"no","status":"INVALID_ARGUMENT"}}`))
			return
		}

		encoded, err := json.Marshal(map[string]any{
			"candidates": []map[string]any{{
				"content":      map[string]any{"role": "model", "parts": []map[string]any{{"text": "Hello"}}},
				"finishReason": "STOP",
			}},
			"usageMetadata": map[string]any{"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
		})
		require.NoError(t, err)
		if strings.Contains(r.URL.Path, "streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: " + string(encoded) + "\r\n\r\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(encoded)
	}))
	t.Cleanup(cs.server.Close)
	return cs
}

func (cs *compressionServer) received() []seenRequest {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return append([]seenRequest(nil), cs.requests...)
}

// longCall is comfortably over the compression floor without being so
// repetitive that it shrinks past the limit servers accept.
func longCall() fantasy.Call {
	var sb strings.Builder
	for i := range 200 {
		fmt.Fprintf(&sb, "message %d says hello to participant %d. ", i, i*7%13)
	}
	return fantasy.Call{Prompt: fantasy.Prompt{
		{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: sb.String()}}},
	}}
}

func newCompressionProvider(t *testing.T, cs *compressionServer, opts ...Option) fantasy.LanguageModel {
	t.Helper()
	providerOpts := append([]Option{WithGeminiAPIKey("k"), WithBaseURL(cs.server.URL)}, opts...)
	p, err := New(providerOpts...)
	require.NoError(t, err)
	lm, err := p.LanguageModel(t.Context(), "gemini-2.0-flash")
	require.NoError(t, err)
	return lm
}

func TestRequestCompression(t *testing.T) {
	t.Parallel()

	t.Run("off by default", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)

		_, err := newCompressionProvider(t, cs).Generate(t.Context(), longCall())
		require.NoError(t, err)

		received := cs.received()
		require.Len(t, received, 1)
		require.Empty(t, received[0].contentEncoding)
	})

	t.Run("enabled compresses the body", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)

		_, err := newCompressionProvider(t, cs, WithRequestCompression()).Generate(t.Context(), longCall())
		require.NoError(t, err)

		received := cs.received()
		require.Len(t, received, 1, "a server that reads gzip needs no retry")
		require.Contains(t, received[0].path, ":generateContent")
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Contains(t, received[0].body, "message 199 says hello",
			"the server must be able to inflate what it was given")
	})

	t.Run("a streamed request is compressed too", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)

		stream, err := newCompressionProvider(t, cs, WithRequestCompression()).Stream(t.Context(), longCall())
		require.NoError(t, err)
		for part := range stream {
			require.NotEqual(t, fantasy.StreamPartTypeError, part.Type, "stream error: %v", part.Error)
		}

		received := cs.received()
		require.Len(t, received, 1)
		require.Contains(t, received[0].path, ":streamGenerateContent")
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Contains(t, received[0].body, "message 199 says hello")
	})

	t.Run("a server that cannot read gzip gets an uncompressed retry", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t, http.StatusUnsupportedMediaType, http.StatusOK)

		_, err := newCompressionProvider(t, cs, WithRequestCompression()).Generate(t.Context(), longCall())
		require.NoError(t, err)

		received := cs.received()
		require.Len(t, received, 2)
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Empty(t, received[1].contentEncoding)
		require.Contains(t, received[1].body, "message 199 says hello",
			"the retry must carry the same request, not an empty one")
	})

	t.Run("a 400 is surfaced, not replayed", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t, http.StatusBadRequest, http.StatusOK)

		_, err := newCompressionProvider(t, cs, WithRequestCompression(fantasy.RequestEncodingZstd)).Generate(t.Context(), longCall())

		var providerErr *fantasy.ProviderError
		require.ErrorAs(t, err, &providerErr)
		require.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "zstd", received[0].contentEncoding)
	})

	t.Run("a level is applied", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)

		_, err := newCompressionProvider(t, cs,
			WithRequestCompression(),
			WithRequestCompressionLevel(fantasy.RequestEncodingGzip, "1"),
		).Generate(t.Context(), longCall())
		require.NoError(t, err)

		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "gzip", received[0].contentEncoding)
		// RFC 1952 XFL, byte 8 of a gzip stream: 4 for the fastest level.
		require.Equal(t, byte(4), received[0].wire[8])
	})

	t.Run("New rejects a level the encoding does not accept", func(t *testing.T) {
		t.Parallel()
		_, err := New(
			WithGeminiAPIKey("k"),
			WithRequestCompression(fantasy.RequestEncodingZstd),
			WithRequestCompressionLevel(fantasy.RequestEncodingZstd, "19"),
		)

		var fantasyErr *fantasy.Error
		require.ErrorAs(t, err, &fantasyErr)
		require.Equal(t, "invalid argument", fantasyErr.Title)
	})

	t.Run("the caller's client settings survive", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		counter := &countingTransport{base: http.DefaultTransport}

		_, err := newCompressionProvider(t, cs,
			WithHTTPClient(&http.Client{Transport: counter}),
			WithRequestCompression(),
		).Generate(t.Context(), longCall())
		require.NoError(t, err)

		require.Equal(t, 1, counter.calls(), "the caller's transport must still be in the path")
		require.Equal(t, "gzip", cs.received()[0].contentEncoding)
	})
}

type countingTransport struct {
	base http.RoundTripper
	mu   sync.Mutex
	n    int
}

func (c *countingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	c.mu.Lock()
	c.n++
	c.mu.Unlock()
	return c.base.RoundTrip(req)
}

func (c *countingTransport) calls() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.n
}
