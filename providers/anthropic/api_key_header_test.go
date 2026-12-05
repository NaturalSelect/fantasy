package anthropic

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// headerServer records the headers of the last request it received.
type headerServer struct {
	server *httptest.Server

	mu       sync.Mutex
	captured http.Header
}

func newHeaderServer(t *testing.T) *headerServer {
	t.Helper()
	hs := &headerServer{}
	hs.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hs.mu.Lock()
		hs.captured = r.Header.Clone()
		hs.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(mockAnthropicGenerateResponse())
	}))
	t.Cleanup(hs.server.Close)
	return hs
}

func (hs *headerServer) headers() http.Header {
	hs.mu.Lock()
	defer hs.mu.Unlock()
	return hs.captured
}

func (hs *headerServer) redirectClient(t *testing.T) *http.Client {
	t.Helper()
	target, err := url.Parse(hs.server.URL)
	require.NoError(t, err)
	return &http.Client{Transport: redirectToServer{target: target}}
}

// sentHeaders makes one call with the options and returns the headers the server saw.
func sentHeaders(t *testing.T, hs *headerServer, opts ...Option) http.Header {
	t.Helper()
	provider, err := New(opts...)
	require.NoError(t, err)
	model, err := provider.LanguageModel(t.Context(), "claude-sonnet-4-20250514")
	require.NoError(t, err)
	_, _ = model.Generate(t.Context(), fantasy.Call{
		Prompt: fantasy.Prompt{
			{
				Role:    fantasy.MessageRoleUser,
				Content: []fantasy.MessagePart{fantasy.TextPart{Text: "Hi"}},
			},
		},
	})
	headers := hs.headers()
	require.NotNil(t, headers, "the request must reach the server for this test to prove anything")
	return headers
}

func TestAPIKeyHeader(t *testing.T) {
	// NOTE: The SDK reads ANTHROPIC_API_KEY as a Bearer token, so check the explicit key still wins over it.
	t.Setenv("ANTHROPIC_API_KEY", "env-key")

	hs := newHeaderServer(t)
	captured := sentHeaders(t, hs, WithAPIKey("test-api-key"), WithBaseURL(hs.server.URL))

	assert.Equal(t, "test-api-key", captured.Get("X-Api-Key"))
	assert.Equal(t, []string{"Bearer test-api-key"}, captured.Values("Authorization"))
}

func TestAPIKeyHeaderFromEnvironment(t *testing.T) {
	t.Run("the key is sent in both headers", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "env-key")

		hs := newHeaderServer(t)
		captured := sentHeaders(t, hs, WithBaseURL(hs.server.URL))

		assert.Equal(t, "env-key", captured.Get("X-Api-Key"))
		assert.Equal(t, []string{"Bearer env-key"}, captured.Values("Authorization"))
	})

	t.Run("an auth token is only a bearer token", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "env-token")

		hs := newHeaderServer(t)
		captured := sentHeaders(t, hs, WithBaseURL(hs.server.URL))

		assert.Empty(t, captured.Values("X-Api-Key"))
		assert.Equal(t, []string{"Bearer env-token"}, captured.Values("Authorization"))
	})

	t.Run("headers that are not credentials leave the key alone", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "env-key")

		hs := newHeaderServer(t)
		captured := sentHeaders(t, hs, WithBaseURL(hs.server.URL), WithHeaders(map[string]string{"X-Team": "core"}))

		assert.Equal(t, "env-key", captured.Get("X-Api-Key"))
		assert.Equal(t, []string{"Bearer env-key"}, captured.Values("Authorization"))
	})

	// NOTE: A credential the caller put in a header belongs to its service, so the environment key must not travel beside it.
	for name, own := range map[string]struct{ header, value string }{
		"an Authorization header": {"Authorization", "Bearer other-key"},
		"an X-Api-Key header":     {"x-api-key", "other-key"},
	} {
		t.Run("the environment key stays home with "+name, func(t *testing.T) {
			t.Setenv("ANTHROPIC_API_KEY", "env-key")
			t.Setenv("ANTHROPIC_AUTH_TOKEN", "env-token")

			hs := newHeaderServer(t)
			captured := sentHeaders(t, hs, WithBaseURL(hs.server.URL), WithHeaders(map[string]string{own.header: own.value}))

			assert.Equal(t, []string{own.value}, captured.Values(own.header))
			for header, values := range captured {
				for _, value := range values {
					assert.NotContains(t, value, "env-", "%s leaked the environment credential", header)
				}
			}
		})
	}

	// NOTE: Only the environment credential is held back, so an explicit key keeps the rest of the SDK's environment settings.
	t.Run("an explicit key with an auth header keeps the other environment settings", func(t *testing.T) {
		t.Setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Env-Team: core")

		hs := newHeaderServer(t)
		captured := sentHeaders(
			t, hs,
			WithAPIKey("explicit-key"),
			WithBaseURL(hs.server.URL),
			WithHeaders(map[string]string{"Authorization": "Bearer other-key"}),
		)

		assert.Equal(t, "explicit-key", captured.Get("X-Api-Key"))
		assert.Equal(t, "core", captured.Get("X-Env-Team"))
	})

	// NOTE: The SDK ignores ANTHROPIC_API_KEY on these platforms, so it must not leave the machine in a header.
	for name, platform := range map[string][]Option{
		"Vertex":  {WithVertex("project", "us-east5"), WithSkipAuth(true)},
		"Bedrock": {WithBedrock(), WithSkipAuth(true)},
	} {
		t.Run(name+" never sends the environment key", func(t *testing.T) {
			t.Setenv("ANTHROPIC_API_KEY", "env-key")

			hs := newHeaderServer(t)
			captured := sentHeaders(t, hs, append(platform, WithHTTPClient(hs.redirectClient(t)))...)

			assert.Empty(t, captured.Values("X-Api-Key"))
			for _, authorization := range captured.Values("Authorization") {
				assert.NotContains(t, authorization, "env-key")
			}
		})
	}
}
