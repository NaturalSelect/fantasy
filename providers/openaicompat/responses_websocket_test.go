package openaicompat

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/coder/websocket"
	"github.com/stretchr/testify/require"
)

const completedResponseFrame = `{"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi","annotations":[]}]}],"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}`

func TestResponsesWebSocket(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var paths []string
	var frames []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		paths = append(paths, r.Method+" "+r.URL.Path)
		mu.Unlock()
		if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
			http.Error(w, "websocket only", http.StatusBadRequest)
			return
		}
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		_, data, err := conn.Read(r.Context())
		if err != nil {
			return
		}
		mu.Lock()
		frames = append(frames, string(data))
		mu.Unlock()
		_ = conn.Write(r.Context(), websocket.MessageText, []byte(completedResponseFrame))
	}))
	t.Cleanup(srv.Close)

	provider, err := New(
		WithBaseURL(srv.URL),
		WithAPIKey("test"),
		WithUseResponsesAPI(),
		WithResponsesWebSocket(),
	)
	require.NoError(t, err)
	lm, err := provider.LanguageModel(context.Background(), "gpt-5")
	require.NoError(t, err)

	response, err := lm.Generate(context.Background(), fantasy.Call{Prompt: prompt()})
	require.NoError(t, err)
	require.Equal(t, "Hi", response.Content.Text())

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"GET /responses"}, paths)
	require.Len(t, frames, 1)
	require.Contains(t, frames[0], `"type":"response.create"`)
}
