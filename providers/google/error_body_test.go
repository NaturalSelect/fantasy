package google

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

type testErrorTransport func(*http.Request) (*http.Response, error)

func (f testErrorTransport) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestDecisionModel_ProxyTransportError(t *testing.T) {
	t.Parallel()
	dialErr := &net.OpError{Op: "dial", Net: "tcp", Err: context.Canceled}
	client := &http.Client{Transport: testErrorTransport(func(req *http.Request) (*http.Response, error) {
		return nil, &url.Error{Op: "Post", URL: "https://proxy.example/?key=query-secret", Err: dialErr}
	})}
	p, err := New(WithGeminiAPIKey("test-key"), WithBaseURL("https://gemini.example"), WithHTTPClient(client))
	require.NoError(t, err)
	model, err := p.(fantasy.DecisionModelProvider).DecisionModel(t.Context(), "")
	require.NoError(t, err)
	_, err = model.Decide(t.Context(), blueCall())
	require.ErrorIs(t, err, context.Canceled)
	var netErr *net.OpError
	require.ErrorAs(t, err, &netErr)
	require.Same(t, dialErr, netErr)
	require.NotContains(t, err.Error(), "query-secret")
}

func TestErrorResponse_IntermediateRedirect(t *testing.T) {
	t.Parallel()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/target" {
			w.Header().Set("Retry-After", "17")
			http.Redirect(w, r, "/target", http.StatusTemporaryRedirect)
			return
		}
		w.Header().Set("Content-Length", "1000")
		_, _ = io.WriteString(w, "{")
	}))
	t.Cleanup(server.Close)
	p, err := New(WithGeminiAPIKey("test-key"), WithBaseURL(server.URL))
	require.NoError(t, err)
	model, err := p.(fantasy.EmbeddingModelProvider).EmbeddingModel(t.Context(), "gemini-embedding-2")
	require.NoError(t, err)
	_, err = model.Embed(t.Context(), fantasy.EmbeddingCall{Inputs: fantasy.TextEmbeddingInputs("blue")})
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	var pe *fantasy.ProviderError
	require.ErrorAs(t, err, &pe)
	require.Zero(t, pe.StatusCode)
	require.NotContains(t, pe.ResponseHeaders, "retry-after")
}

func TestErrorBodyReadFailure(t *testing.T) {
	t.Parallel()
	for _, endpoint := range []string{"decisions", "embeddings"} {
		for _, tc := range []struct {
			name string
			want error
		}{
			{"truncated", io.ErrUnexpectedEOF},
			{"canceled after headers", context.Canceled},
		} {
			t.Run(endpoint+"/"+tc.name, func(t *testing.T) {
				t.Parallel()
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Length", "1000")
					w.Header().Set("Retry-After", "17")
					w.WriteHeader(http.StatusTooManyRequests)
					_, _ = io.WriteString(w, `{"error":`)
					if tc.want == context.Canceled {
						w.(http.Flusher).Flush()
						<-r.Context().Done()
					}
				}))
				t.Cleanup(server.Close)
				client := &http.Client{Transport: testErrorTransport(func(req *http.Request) (*http.Response, error) {
					resp, err := server.Client().Transport.RoundTrip(req)
					if err == nil && tc.want == context.Canceled {
						cancel()
					}
					return resp, err
				})}
				p, err := New(WithGeminiAPIKey("test-key"), WithBaseURL(server.URL), WithHTTPClient(client))
				require.NoError(t, err)
				switch endpoint {
				case "decisions":
					model, buildErr := p.(fantasy.DecisionModelProvider).DecisionModel(ctx, "")
					require.NoError(t, buildErr)
					_, err = model.Decide(ctx, blueCall())
				case "embeddings":
					model, buildErr := p.(fantasy.EmbeddingModelProvider).EmbeddingModel(ctx, "gemini-embedding-2")
					require.NoError(t, buildErr)
					_, err = model.Embed(ctx, fantasy.EmbeddingCall{Inputs: fantasy.TextEmbeddingInputs("blue")})
				}
				require.ErrorIs(t, err, tc.want)
				var pe *fantasy.ProviderError
				require.ErrorAs(t, err, &pe)
				require.Equal(t, http.StatusTooManyRequests, pe.StatusCode)
				require.Equal(t, "17", pe.ResponseHeaders["retry-after"])
			})
		}
	}
}
