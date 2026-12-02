package anthropic

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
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
// and records every request it received, inflating gzip the way
// api.anthropic.com does.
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
		w.Header().Set("Content-Type", "application/json")
		if status != http.StatusOK {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"no"}}`))
			return
		}
		_ = json.NewEncoder(w).Encode(mockAnthropicGenerateResponse())
	}))
	t.Cleanup(cs.server.Close)
	return cs
}

func (cs *compressionServer) received() []seenRequest {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return append([]seenRequest(nil), cs.requests...)
}

// longPrompt is comfortably over the compression floor without being so
// repetitive that it shrinks past the limit servers accept.
func longPrompt() fantasy.Prompt {
	var sb strings.Builder
	for i := range 200 {
		fmt.Fprintf(&sb, "message %d says hello to participant %d. ", i, i*7%13)
	}
	return fantasy.Prompt{
		{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: sb.String()}}},
	}
}

func generate(t *testing.T, provider fantasy.Provider) error {
	t.Helper()
	lm, err := provider.LanguageModel(t.Context(), "claude-sonnet-4-20250514")
	require.NoError(t, err)
	_, err = lm.Generate(t.Context(), fantasy.Call{Prompt: longPrompt()})
	return err
}

// redirectToServer sends every request to server, whatever host it was built
// for, which is how a provider with a fixed endpoint reaches a test server.
type redirectToServer struct{ target *url.URL }

func (rt redirectToServer) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	req.URL.Scheme = rt.target.Scheme
	req.URL.Host = rt.target.Host
	return http.DefaultTransport.RoundTrip(req)
}

func redirectClient(t *testing.T, cs *compressionServer) *http.Client {
	t.Helper()
	target, err := url.Parse(cs.server.URL)
	require.NoError(t, err)
	return &http.Client{Transport: redirectToServer{target: target}}
}

func TestRequestCompression(t *testing.T) {
	t.Parallel()

	t.Run("off by default", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		p, err := New(WithAPIKey("k"), WithBaseURL(cs.server.URL))
		require.NoError(t, err)

		require.NoError(t, generate(t, p))

		received := cs.received()
		require.Len(t, received, 1)
		require.Empty(t, received[0].contentEncoding)
	})

	t.Run("enabled compresses the body", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		p, err := New(WithAPIKey("k"), WithBaseURL(cs.server.URL), WithRequestCompression())
		require.NoError(t, err)

		require.NoError(t, generate(t, p))

		received := cs.received()
		require.Len(t, received, 1, "a server that reads gzip needs no retry")
		require.Equal(t, "/v1/messages", received[0].path)
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Contains(t, received[0].body, `"model":"claude-sonnet-4-20250514"`,
			"the server must be able to inflate what it was given")
	})

	t.Run("enabled keeps the caller's client", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		p, err := New(
			WithAPIKey("k"),
			WithHTTPClient(redirectClient(t, cs)),
			WithRequestCompression(),
		)
		require.NoError(t, err)

		require.NoError(t, generate(t, p))

		received := cs.received()
		require.Len(t, received, 1, "the caller's transport must still be in the path")
		require.Equal(t, "gzip", received[0].contentEncoding)
	})

	t.Run("a server that cannot read gzip gets an uncompressed retry", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t, http.StatusUnsupportedMediaType, http.StatusOK)
		p, err := New(WithAPIKey("k"), WithBaseURL(cs.server.URL), WithRequestCompression())
		require.NoError(t, err)

		require.NoError(t, generate(t, p))

		received := cs.received()
		require.Len(t, received, 2)
		require.Equal(t, "gzip", received[0].contentEncoding)
		require.Empty(t, received[1].contentEncoding)
		require.Contains(t, received[1].body, `"model":"claude-sonnet-4-20250514"`,
			"the retry must carry the same request, not an empty one")
	})

	t.Run("a 400 for an encoding is surfaced, not replayed", func(t *testing.T) {
		t.Parallel()
		// api.anthropic.com answers 400, not 415, to an encoding it does not read.
		cs := newCompressionServer(t, http.StatusBadRequest, http.StatusOK)
		p, err := New(WithAPIKey("k"), WithBaseURL(cs.server.URL), WithRequestCompression(fantasy.RequestEncodingBrotli))
		require.NoError(t, err)

		err = generate(t, p)

		var providerErr *fantasy.ProviderError
		require.ErrorAs(t, err, &providerErr)
		require.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "br", received[0].contentEncoding)
	})

	t.Run("Bedrock is never compressed", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		p, err := New(
			WithBedrock(),
			WithSkipAuth(true),
			WithAPIKey("k"),
			WithHTTPClient(redirectClient(t, cs)),
			WithRequestCompression(),
		)
		require.NoError(t, err)

		_ = generate(t, p)

		received := cs.received()
		require.Len(t, received, 1, "the request must reach the server for this test to prove anything")
		require.Empty(t, received[0].contentEncoding, "a signed body cannot be rewritten in transit")
	})

	t.Run("a level is applied", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		p, err := New(
			WithAPIKey("k"),
			WithBaseURL(cs.server.URL),
			WithRequestCompression(),
			WithRequestCompressionLevel(fantasy.RequestEncodingGzip, "9"),
		)
		require.NoError(t, err)

		require.NoError(t, generate(t, p))

		received := cs.received()
		require.Len(t, received, 1)
		require.Equal(t, "gzip", received[0].contentEncoding)
		// RFC 1952 XFL, byte 8 of a gzip stream: 2 for the best level.
		require.Equal(t, byte(2), received[0].wire[8])
	})

	t.Run("New rejects a level the encoding does not accept", func(t *testing.T) {
		t.Parallel()
		_, err := New(
			WithAPIKey("k"),
			WithRequestCompression(),
			WithRequestCompressionLevel(fantasy.RequestEncodingGzip, "0"),
		)

		var fantasyErr *fantasy.Error
		require.ErrorAs(t, err, &fantasyErr)
		require.Equal(t, "invalid argument", fantasyErr.Title)
	})

	t.Run("Vertex is never compressed", func(t *testing.T) {
		t.Parallel()
		cs := newCompressionServer(t)
		p, err := New(
			WithVertex("project", "us-east5"),
			WithSkipAuth(true),
			WithHTTPClient(redirectClient(t, cs)),
			WithRequestCompression(),
		)
		require.NoError(t, err)

		_ = generate(t, p)

		received := cs.received()
		require.Len(t, received, 1, "the request must reach the server for this test to prove anything")
		require.Empty(t, received[0].contentEncoding)
	})
}
