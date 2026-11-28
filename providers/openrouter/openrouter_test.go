package openrouter

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/openai"
	"github.com/stretchr/testify/require"
)

func TestProviderCapabilities(t *testing.T) {
	request := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		request <- r.Method + " " + r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"index":0,"embedding":[0.5,-0.25]}]}`))
	}))
	t.Cleanup(srv.Close)
	p, err := New(WithAPIKey("test-key"), func(o *options) {
		o.openaiOptions = append(o.openaiOptions, openai.WithBaseURL(srv.URL+"/api/v1"))
	})
	require.NoError(t, err)
	ep, ok := p.(fantasy.EmbeddingModelProvider)
	require.True(t, ok)
	model, err := ep.EmbeddingModel(t.Context(), "test-model")
	require.NoError(t, err)
	require.Equal(t, Name, model.Provider())
	result, err := model.Embed(t.Context(), fantasy.EmbeddingCall{Inputs: fantasy.TextEmbeddingInputs("text")})
	require.NoError(t, err)
	require.Equal(t, "POST /api/v1/embeddings", <-request)
	require.Equal(t, [][]float32{{0.5, -0.25}}, result.Embeddings)
	_, ok = p.(fantasy.ImageModelProvider)
	require.False(t, ok)
}
