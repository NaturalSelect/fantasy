package openai

// Request compression is a transport concern, so these tests drive a stub
// server that plays the three roles a real one can take: it understands the
// encoding, it does not, or the answer has nothing to do with the body at all.

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/klauspost/compress/snappy"
	"github.com/klauspost/compress/zstd"
	brrr "github.com/molecule-man/go-brrr"
	"github.com/stretchr/testify/require"
)

// inflate undoes a Content-Encoding the way a server that supports it would.
func inflate(encoding string, raw []byte) ([]byte, error) {
	switch encoding {
	case "gzip":
		zr, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		return io.ReadAll(zr)
	case "br":
		return io.ReadAll(brrr.NewReader(bytes.NewReader(raw)))
	case "zstd":
		zr, err := zstd.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		defer zr.Close()
		return io.ReadAll(zr)
	case "deflate":
		zr, err := zlib.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		return io.ReadAll(zr)
	case "snappy":
		return snappy.Decode(nil, raw)
	}
	return raw, nil
}

// seenRequest records what one arrival at the server looked like.
type seenRequest struct {
	contentEncoding string
	body            string
	wire            []byte
	contentLength   int64
}

// captureServer answers with the statuses in responses, one per arrival, and
// records every request it received.
type captureServer struct {
	server    *httptest.Server
	mu        sync.Mutex
	requests  []seenRequest
	responses []int
}

func newCaptureServer(t *testing.T, responses ...int) *captureServer {
	t.Helper()
	cs := &captureServer{responses: responses}
	cs.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		require.NoError(t, err)

		seen := seenRequest{
			contentEncoding: r.Header.Get("Content-Encoding"),
			body:            string(raw),
			wire:            raw,
			contentLength:   r.ContentLength,
		}
		inflated, inflateErr := inflate(seen.contentEncoding, raw)
		if inflateErr != nil {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"cannot read body"}}`))
			return
		}
		seen.body = string(inflated)

		cs.mu.Lock()
		cs.requests = append(cs.requests, seen)
		index := len(cs.requests) - 1
		cs.mu.Unlock()

		status := http.StatusOK
		if index < len(cs.responses) {
			status = cs.responses[index]
		}
		if status != http.StatusOK {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"error":{"message":"no","type":"invalid_request_error"}}`))
			return
		}
		var shape struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal([]byte(seen.body), &shape)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"z","created":1,"model":"` + shape.Model +
			`","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	t.Cleanup(cs.server.Close)
	return cs
}

func (cs *captureServer) received() []seenRequest {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return append([]seenRequest(nil), cs.requests...)
}

// longPrompt is comfortably over the compression floor, which is what a
// conversation with any history in it looks like.
func longPrompt() fantasy.Prompt {
	return fantasy.Prompt{
		{
			Role:    fantasy.MessageRoleSystem,
			Content: []fantasy.MessagePart{fantasy.TextPart{Text: strings.Repeat("You are a helpful agent. ", 200)}},
		},
		{
			Role:    fantasy.MessageRoleUser,
			Content: []fantasy.MessagePart{fantasy.TextPart{Text: "hello"}},
		},
	}
}

func shortPrompt() fantasy.Prompt {
	return fantasy.Prompt{
		{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: "hi"}}},
	}
}

func providerFor(t *testing.T, cs *captureServer, opts ...Option) fantasy.Provider {
	t.Helper()
	providerOpts := []Option{
		WithBaseURL(cs.server.URL),
		WithAPIKey("test"),
	}
	providerOpts = append(providerOpts, opts...)
	provider, err := New(providerOpts...)
	require.NoError(t, err)
	return provider
}

func generate(t *testing.T, provider fantasy.Provider, prompt fantasy.Prompt) {
	t.Helper()
	lm, err := provider.LanguageModel(t.Context(), "test-model")
	require.NoError(t, err)
	_, err = lm.Generate(t.Context(), fantasy.Call{Prompt: prompt})
	require.NoError(t, err)
}

func TestRequestCompression(t *testing.T) {
	t.Parallel()

	t.Run("off by default", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs), longPrompt())

		received := cs.received()
		require.Len(t, received, 1)
		require.Empty(t, received[0].contentEncoding)
	})

	t.Run("enabled compresses the body", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompression()), longPrompt())

		received := cs.received()
		require.Len(t, received, 1, "a server that reads gzip needs no retry")
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"test-model"`,
			"the server must be able to inflate what it was given")
	})

	t.Run("bodies under the floor are left alone", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompression()), shortPrompt())

		received := cs.received()
		require.Len(t, received, 1)
		require.Empty(t, received[0].contentEncoding)
	})

	t.Run("a server that cannot read gzip gets an uncompressed retry", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t, http.StatusUnsupportedMediaType, http.StatusOK)

		generate(t, providerFor(t, cs, WithRequestCompression()), longPrompt())

		received := cs.received()
		require.Len(t, received, 2)
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Empty(t, received[1].contentEncoding)
		require.Contains(t, received[1].body, `"model":"test-model"`,
			"the retry must carry the same request, not an empty one")
	})

	t.Run("brotli is used when preferred", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompression(EncodingBrotli, EncodingGzip)), longPrompt())

		received := cs.received()
		require.Len(t, received, 1, "a server that reads brotli needs no retry")
		require.Equal(t, "br", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"test-model"`,
			"the server must be able to inflate what it was given")
	})

	t.Run("zstd is used when preferred", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompression(fantasy.RequestEncodingZstd)), longPrompt())

		received := cs.received()
		require.Len(t, received, 1, "a server that reads zstd needs no retry")
		require.Equal(t, "zstd", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"test-model"`,
			"the server must be able to inflate what it was given")
	})

	t.Run("deflate is used when preferred", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompression(fantasy.RequestEncodingDeflate)), longPrompt())

		received := cs.received()
		require.Len(t, received, 1, "a server that reads deflate needs no retry")
		require.Equal(t, "deflate", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"test-model"`,
			"the server must be able to inflate what it was given")
	})

	t.Run("snappy is used when preferred", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompression(fantasy.RequestEncodingSnappy)), longPrompt())

		received := cs.received()
		require.Len(t, received, 1, "a server that reads snappy needs no retry")
		require.Equal(t, "snappy", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"test-model"`,
			"the server must be able to inflate what it was given")
	})

	t.Run("a server that cannot read brotli gets the next encoding", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t, http.StatusUnsupportedMediaType, http.StatusOK)

		generate(t, providerFor(t, cs, WithRequestCompression(EncodingBrotli, EncodingGzip)), longPrompt())

		received := cs.received()
		require.Len(t, received, 2)
		require.Equal(t, "br", received[0].contentEncoding)
		require.Equal(t, "gzip", received[1].contentEncoding)
		require.Contains(t, received[1].body, `"model":"test-model"`,
			"the retry must carry the same request, not an empty one")
	})

	t.Run("a server that reads nothing compressed gets a plain body", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t, http.StatusUnsupportedMediaType, http.StatusUnsupportedMediaType, http.StatusOK)

		generate(t, providerFor(t, cs, WithRequestCompression(EncodingBrotli, EncodingGzip)), longPrompt())

		received := cs.received()
		require.Len(t, received, 3)
		require.Equal(t, "br", received[0].contentEncoding)
		require.Equal(t, "gzip", received[1].contentEncoding)
		require.Empty(t, received[2].contentEncoding)
	})

	t.Run("the accepted encoding is remembered", func(t *testing.T) {
		t.Parallel()
		// The first generate pays the refused br request; the second must go
		// straight to the encoding that worked.
		cs := newCaptureServer(t, http.StatusUnsupportedMediaType, http.StatusOK, http.StatusOK)

		provider := providerFor(t, cs, WithRequestCompression(EncodingBrotli, EncodingGzip))
		generate(t, provider, longPrompt())
		generate(t, provider, longPrompt())

		received := cs.received()
		require.Len(t, received, 3, "the cascade is paid once, not once per request")
		require.Equal(t, "br", received[0].contentEncoding)
		require.Equal(t, "gzip", received[1].contentEncoding)
		require.Equal(t, "gzip", received[2].contentEncoding)
	})

	t.Run("a fully refused cascade settles on plain", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t, http.StatusUnsupportedMediaType, http.StatusUnsupportedMediaType, http.StatusOK, http.StatusOK)

		provider := providerFor(t, cs, WithRequestCompression(EncodingBrotli, EncodingGzip))
		generate(t, provider, longPrompt())
		generate(t, provider, longPrompt())

		received := cs.received()
		require.Len(t, received, 4)
		require.Empty(t, received[2].contentEncoding)
		require.Empty(t, received[3].contentEncoding,
			"a server that only ever accepted plain bodies stops being compressed for")
	})

	t.Run("a bad request is not replayed with another encoding", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t, http.StatusBadRequest)

		provider := providerFor(t, cs, WithRequestCompression(EncodingBrotli, EncodingGzip))
		lm, err := provider.LanguageModel(t.Context(), "test-model")
		require.NoError(t, err)
		_, err = lm.Generate(t.Context(), fantasy.Call{Prompt: longPrompt()})
		var providerErr *fantasy.ProviderError
		require.ErrorAs(t, err, &providerErr)
		require.Equal(t, http.StatusBadRequest, providerErr.StatusCode)

		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "br", received[0].contentEncoding)
	})

	// A 429 or a 5xx can follow a request that was already served and
	// charged. Replaying those would bill the customer twice.
	for _, status := range []int{
		http.StatusUnauthorized,
		http.StatusPaymentRequired,
		http.StatusRequestEntityTooLarge,
		http.StatusTooManyRequests,
		http.StatusInternalServerError,
		http.StatusBadGateway,
	} {
		t.Run("no retry on "+http.StatusText(status), func(t *testing.T) {
			t.Parallel()
			cs := newCaptureServer(t, status, http.StatusOK)

			provider := providerFor(t, cs, WithRequestCompression())
			lm, err := provider.LanguageModel(t.Context(), "test-model")
			require.NoError(t, err)
			_, err = lm.Generate(t.Context(), fantasy.Call{Prompt: longPrompt()})
			require.Error(t, err)

			received := cs.received()
			require.Len(t, received, 1, "a status that may follow real work must not be replayed")
			require.Equal(t, "gzip", received[0].contentEncoding)
		})
	}
}

func TestRequestCompressionLevel(t *testing.T) {
	t.Parallel()

	// RFC 1952 XFL, byte 8 of a gzip stream: 4 for the fastest level, 2 for
	// the best, 0 otherwise. It shows which level the encoder ran at.
	const gzipXFLOffset = 8

	t.Run("a level is applied", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs,
			WithRequestCompression(),
			WithRequestCompressionLevel(EncodingGzip, "1"),
		), longPrompt())

		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Equal(t, byte(4), received[0].wire[gzipXFLOffset])
		require.Contains(t, received[0].body, `"model":"test-model"`)
	})

	t.Run("the order of the options does not matter", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs,
			WithRequestCompressionLevel(EncodingGzip, "9"),
			WithRequestCompression(),
		), longPrompt())

		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, byte(2), received[0].wire[gzipXFLOffset])
	})

	t.Run("a named zstd level is read by the server", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs,
			WithRequestCompression(fantasy.RequestEncodingZstd),
			WithRequestCompressionLevel(fantasy.RequestEncodingZstd, "best"),
		), longPrompt())

		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "zstd", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"test-model"`)
	})

	t.Run("a level alone does not enable compression", func(t *testing.T) {
		t.Parallel()
		cs := newCaptureServer(t)

		generate(t, providerFor(t, cs, WithRequestCompressionLevel(EncodingGzip, "9")), longPrompt())

		received := cs.received()
		require.Len(t, received, 1)
		require.Empty(t, received[0].contentEncoding)
	})

	for name, opts := range map[string][]Option{
		"a level out of range":                      {WithRequestCompression(), WithRequestCompressionLevel(EncodingGzip, "10")},
		"a level that is not a number":              {WithRequestCompression(), WithRequestCompressionLevel(EncodingBrotli, "fast")},
		"a numeric zstd level":                      {WithRequestCompression(fantasy.RequestEncodingZstd), WithRequestCompressionLevel(fantasy.RequestEncodingZstd, "3")},
		"a level for snappy":                        {WithRequestCompression(fantasy.RequestEncodingSnappy), WithRequestCompressionLevel(fantasy.RequestEncodingSnappy, "1")},
		"an empty level":                            {WithRequestCompression(), WithRequestCompressionLevel(EncodingGzip, "")},
		"a bad level while compression is off":      {WithRequestCompressionLevel(EncodingGzip, "0")},
		"a bad level for an encoding not preferred": {WithRequestCompression(EncodingGzip), WithRequestCompressionLevel(EncodingBrotli, "12")},
	} {
		t.Run("New rejects "+name, func(t *testing.T) {
			t.Parallel()
			_, err := New(opts...)

			var fantasyErr *fantasy.Error
			require.ErrorAs(t, err, &fantasyErr)
			require.Equal(t, "invalid argument", fantasyErr.Title)
		})
	}
}
