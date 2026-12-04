package providertests

import (
	"context"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/openai"
	"github.com/stretchr/testify/require"
)

// handshakeCounter counts the WebSocket upgrade requests that pass through it.
type handshakeCounter struct {
	count atomic.Int32
}

func (c *handshakeCounter) RoundTrip(req *http.Request) (*http.Response, error) {
	if strings.EqualFold(req.Header.Get("Upgrade"), "websocket") {
		c.count.Add(1)
	}
	return http.DefaultTransport.RoundTrip(req)
}

// NOTE: This test calls the real API, so it is not recorded and skips without a key.
func TestOpenAIResponsesWebSocketLive(t *testing.T) {
	apiKey := os.Getenv("FANTASY_OPENAI_API_KEY")
	if apiKey == "" {
		t.Skip("FANTASY_OPENAI_API_KEY is not set")
	}

	handshakes := &handshakeCounter{}
	provider, err := openai.New(
		openai.WithAPIKey(apiKey),
		openai.WithHTTPClient(&http.Client{Transport: handshakes}),
		openai.WithUseResponsesAPI(),
		openai.WithResponsesWebSocket(),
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
	seen := map[string]bool{}
	for _, step := range result.Steps {
		metadata, ok := step.ProviderMetadata[openai.Name].(*openai.ResponsesProviderMetadata)
		require.True(t, ok)
		require.NotEmpty(t, metadata.ResponseID)
		require.False(t, seen[metadata.ResponseID], "response %s was reported twice", metadata.ResponseID)
		seen[metadata.ResponseID] = true
	}
	require.Equal(t, int32(1), handshakes.count.Load(), "the steps should share one connection")
}
