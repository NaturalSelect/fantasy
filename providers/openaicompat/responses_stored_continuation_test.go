package openaicompat

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

const storedResponseBody = `{"id":"resp_1","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi","annotations":[]}]}],"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}`

func TestResponsesStoredContinuation(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var paths []string
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		paths = append(paths, r.Method+" "+r.URL.Path)
		bodies = append(bodies, body)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(storedResponseBody))
	}))
	t.Cleanup(srv.Close)

	provider, err := New(
		WithBaseURL(srv.URL),
		WithAPIKey("test"),
		WithUseResponsesAPI(),
		WithResponsesStoredContinuation(),
	)
	require.NoError(t, err)
	lm, err := provider.LanguageModel(context.Background(), "gpt-5")
	require.NoError(t, err)

	first := prompt()
	second := append(first, fantasy.Message{
		Role:    fantasy.MessageRoleAssistant,
		Content: []fantasy.MessagePart{fantasy.TextPart{Text: "Hi"}},
	}, fantasy.Message{
		Role:    fantasy.MessageRoleUser,
		Content: []fantasy.MessagePart{fantasy.TextPart{Text: "more"}},
	})
	for _, p := range []fantasy.Prompt{first, second} {
		response, err := lm.Generate(context.Background(), fantasy.Call{Prompt: p})
		require.NoError(t, err)
		require.Equal(t, "Hi", response.Content.Text())
	}

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"POST /responses", "POST /responses"}, paths)
	require.Equal(t, true, bodies[0]["store"])
	require.NotContains(t, bodies[0], "previous_response_id")
	require.Equal(t, true, bodies[1]["store"])
	require.Equal(t, "resp_1", bodies[1]["previous_response_id"])
	require.Len(t, bodies[1]["input"], 1)
}

func TestResponsesStoredContinuationExcludesWebSocket(t *testing.T) {
	t.Parallel()

	_, err := New(
		WithBaseURL("http://localhost"),
		WithAPIKey("test"),
		WithUseResponsesAPI(),
		WithResponsesWebSocket(),
		WithResponsesStoredContinuation(),
	)
	require.Error(t, err)
}
