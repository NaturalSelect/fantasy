package anthropic

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAPIKeyHeader(t *testing.T) {
	// NOTE: The SDK reads ANTHROPIC_API_KEY as a Bearer token, so check the explicit key still wins over it.
	t.Setenv("ANTHROPIC_API_KEY", "env-key")

	var captured http.Header
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		captured = r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(mockAnthropicGenerateResponse())
	}))
	defer server.Close()

	provider, err := New(WithAPIKey("test-api-key"), WithBaseURL(server.URL))
	require.NoError(t, err)
	model, err := provider.LanguageModel(t.Context(), "claude-sonnet-4-20250514")
	require.NoError(t, err)
	_, err = model.Generate(t.Context(), fantasy.Call{
		Prompt: fantasy.Prompt{
			{
				Role:    fantasy.MessageRoleUser,
				Content: []fantasy.MessagePart{fantasy.TextPart{Text: "Hi"}},
			},
		},
	})
	require.NoError(t, err)

	assert.Equal(t, "test-api-key", captured.Get("X-Api-Key"))
	assert.Equal(t, []string{"Bearer test-api-key"}, captured.Values("Authorization"))
}
