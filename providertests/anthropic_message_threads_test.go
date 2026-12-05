package providertests

import (
	"context"
	"net/http"
	"os"
	"strings"
	"testing"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/anthropic"
	"github.com/stretchr/testify/require"
)

// anthropicLongSystemPrompt is long enough for any model to cache it.
func anthropicLongSystemPrompt() string {
	return strings.Repeat("The weather desk answers every question about a city with the weather tool. ", 600)
}

// NOTE: This test calls the real API and leaves threads behind, so it is not recorded and skips without a key.
func TestAnthropicMessageThreadsLive(t *testing.T) {
	apiKey := os.Getenv("FANTASY_ANTHROPIC_API_KEY")
	if apiKey == "" {
		t.Skip("FANTASY_ANTHROPIC_API_KEY is not set")
	}

	type weatherInput struct {
		City string `json:"city" description:"The city to look up"`
	}
	weather := fantasy.NewAgentTool("weather", "Get the current temperature of a city",
		func(_ context.Context, _ weatherInput, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			return fantasy.NewTextResponse("It is 21 degrees Celsius."), nil
		})

	tests := []struct {
		name         string
		systemPrompt string
		options      []fantasy.AgentOption
		check        func(t *testing.T, result *fantasy.AgentResult)
	}{
		{
			name:         "continues a tool loop with the tool result only",
			systemPrompt: "You are a weather assistant.",
		},
		{
			name:         "keeps continuing while the caller moves its cache breakpoints",
			systemPrompt: anthropicLongSystemPrompt(),
			options:      []fantasy.AgentOption{fantasy.WithPrepareStep(addAnthropicCaching)},
			check: func(t *testing.T, result *fantasy.AgentResult) {
				// NOTE: A cache hit after the server replays a stored history is not guaranteed, so a miss here is the finding.
				require.Positive(t, result.Steps[1].Usage.CacheReadTokens, "the second step should read the cached system prompt")
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			recorder := &requestBodyRecorder{pathSuffix: "/messages"}
			provider, err := anthropic.New(
				anthropic.WithAPIKey(apiKey),
				anthropic.WithHTTPClient(&http.Client{Transport: recorder}),
				anthropic.WithMessageThreads(),
			)
			require.NoError(t, err)
			model, err := provider.LanguageModel(t.Context(), "claude-haiku-4-5-20251001")
			require.NoError(t, err)
			agent := fantasy.NewAgent(model, append([]fantasy.AgentOption{
				fantasy.WithSystemPrompt(tt.systemPrompt),
				fantasy.WithTools(weather),
			}, tt.options...)...)

			result, err := agent.Generate(t.Context(), fantasy.AgentCall{Prompt: "What is the temperature in Paris? Use the weather tool."})
			require.NoError(t, err)
			require.GreaterOrEqual(t, len(result.Steps), 2)

			bodies := recorder.recorded()
			require.Len(t, bodies, len(result.Steps), "every step should be one request")
			require.Equal(t, map[string]any{"type": "create"}, bodies[0]["thread"])
			require.Contains(t, bodies[0], "system")
			require.Contains(t, bodies[0], "tools")
			for i := 1; i < len(bodies); i++ {
				thread, ok := bodies[i]["thread"].(map[string]any)
				require.True(t, ok, "step %d should carry a thread", i+1)
				require.Equal(t, "continue", thread["type"], "step %d should continue step %d", i+1, i)
				require.NotEmpty(t, thread["previous_message_id"])
				require.NotContains(t, bodies[i], "system")
				require.NotContains(t, bodies[i], "tools")
				messages, ok := bodies[i]["messages"].([]any)
				require.True(t, ok)
				require.Len(t, messages, 1, "a continuation should carry only the tool result")
			}
			if tt.check != nil {
				tt.check(t, result)
			}
		})
	}
}
