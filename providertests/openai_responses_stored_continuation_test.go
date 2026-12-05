package providertests

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"testing"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/openai"
	"github.com/stretchr/testify/require"
)

// requestBodyRecorder keeps the JSON body of every POST to the endpoint whose path ends with pathSuffix.
type requestBodyRecorder struct {
	pathSuffix string

	mu     sync.Mutex
	bodies []map[string]any
}

func (r *requestBodyRecorder) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Method == http.MethodPost && strings.HasSuffix(req.URL.Path, r.pathSuffix) && req.Body != nil {
		data, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		_ = req.Body.Close()
		req.Body = io.NopCloser(bytes.NewReader(data))
		req.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(data)), nil }
		var body map[string]any
		if err := json.Unmarshal(data, &body); err == nil {
			r.mu.Lock()
			r.bodies = append(r.bodies, body)
			r.mu.Unlock()
		}
	}
	return http.DefaultTransport.RoundTrip(req)
}

func (r *requestBodyRecorder) recorded() []map[string]any {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]map[string]any(nil), r.bodies...)
}

// NOTE: This test calls the real API and leaves stored responses behind, so it is not recorded and skips without a key.
func TestOpenAIResponsesStoredContinuationLive(t *testing.T) {
	apiKey := os.Getenv("FANTASY_OPENAI_API_KEY")
	if apiKey == "" {
		t.Skip("FANTASY_OPENAI_API_KEY is not set")
	}

	recorder := &requestBodyRecorder{pathSuffix: "/responses"}
	provider, err := openai.New(
		openai.WithAPIKey(apiKey),
		openai.WithHTTPClient(&http.Client{Transport: recorder}),
		openai.WithUseResponsesAPI(),
		openai.WithResponsesStoredContinuation(),
	)
	require.NoError(t, err)
	model, err := provider.LanguageModel(t.Context(), "gpt-4o-mini")
	require.NoError(t, err)

	type weatherInput struct {
		City string `json:"city" description:"The city to look up"`
	}
	weather := fantasy.NewAgentTool("weather", "Get the current temperature of a city",
		func(_ context.Context, _ weatherInput, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			return fantasy.NewTextResponse("It is 21 degrees Celsius."), nil
		})
	agent := fantasy.NewAgent(model, fantasy.WithTools(weather))

	result, err := agent.Generate(t.Context(), fantasy.AgentCall{Prompt: "What is the temperature in Paris? Use the weather tool."})
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(result.Steps), 2)

	bodies := recorder.recorded()
	require.Len(t, bodies, len(result.Steps), "every step should be one request")
	require.Equal(t, true, bodies[0]["store"])
	require.NotContains(t, bodies[0], "previous_response_id")
	for i := 1; i < len(bodies); i++ {
		previous, ok := result.Steps[i-1].ProviderMetadata[openai.Name].(*openai.ResponsesProviderMetadata)
		require.True(t, ok)
		require.NotEmpty(t, previous.ResponseID)
		require.Equal(t, previous.ResponseID, bodies[i]["previous_response_id"], "step %d should continue step %d", i+1, i)
		items, ok := bodies[i]["input"].([]any)
		require.True(t, ok)
		require.NotEmpty(t, items)
		for _, item := range items {
			require.Equal(t, "function_call_output", item.(map[string]any)["type"], "a continuation should carry only the tool output")
		}
	}
}
