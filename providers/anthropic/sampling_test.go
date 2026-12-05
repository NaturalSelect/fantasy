package anthropic

import (
	"context"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func samplingCall(options *ProviderOptions) fantasy.Call {
	call := fantasy.Call{
		Prompt:      testPrompt(),
		Temperature: new(0.5),
		TopP:        new(0.9),
		TopK:        new(int64(40)),
	}
	if options != nil {
		call.ProviderOptions = NewProviderOptions(options)
	}
	return call
}

func generateWithSampling(t *testing.T, options []Option, call fantasy.Call) (anthropicCall, *fantasy.Response) {
	t.Helper()

	server, calls := newAnthropicJSONServer(mockAnthropicGenerateResponse())
	defer server.Close()

	provider, err := New(append([]Option{WithAPIKey("test-api-key"), WithBaseURL(server.URL)}, options...)...)
	require.NoError(t, err)
	model, err := provider.LanguageModel(context.Background(), "claude-sonnet-4-20250514")
	require.NoError(t, err)

	response, err := model.Generate(context.Background(), call)
	require.NoError(t, err)
	return awaitAnthropicCall(t, calls), response
}

func requireSamplingWarnings(t *testing.T, warnings []fantasy.CallWarning, reason string) {
	t.Helper()

	require.Len(t, warnings, 3)
	for i, setting := range []string{"temperature", "TopP", "TopK"} {
		require.Equal(t, fantasy.CallWarningTypeUnsupportedSetting, warnings[i].Type)
		require.Equal(t, setting, warnings[i].Setting)
		require.Equal(t, setting+" is not supported "+reason, warnings[i].Details)
	}
}

func TestGenerate_DropsSamplingParamsOnTheDirectAPI(t *testing.T) {
	t.Parallel()

	call, response := generateWithSampling(t, nil, samplingCall(nil))

	require.NotContains(t, call.body, "temperature")
	require.NotContains(t, call.body, "top_p")
	require.NotContains(t, call.body, "top_k")
	requireSamplingWarnings(t, response.Warnings, "by the Anthropic API")
}

func TestGenerate_SendsSamplingParamsToPlatformsOnAnOlderAPI(t *testing.T) {
	t.Parallel()

	call, response := generateWithSampling(t, []Option{WithBedrock()}, samplingCall(nil))

	require.Equal(t, 0.5, call.body["temperature"])
	require.Equal(t, 0.9, call.body["top_p"])
	require.EqualValues(t, 40, call.body["top_k"])
	require.Equal(t, "bedrock-2023-05-31", call.body["anthropic_version"])
	require.Empty(t, response.Warnings)
}

func TestGenerate_DropsSamplingParamsWhileThinkingOnce(t *testing.T) {
	t.Parallel()

	options := &ProviderOptions{Thinking: &ThinkingProviderOption{BudgetTokens: 2048}}
	for name, platform := range map[string][]Option{"direct": nil, "bedrock": {WithBedrock()}} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			call, response := generateWithSampling(t, platform, samplingCall(options))

			require.NotContains(t, call.body, "temperature")
			require.NotContains(t, call.body, "top_p")
			require.NotContains(t, call.body, "top_k")
			requireSamplingWarnings(t, response.Warnings, "when thinking is enabled")
		})
	}
}

func TestOptionsPinnedAPIVersion(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		options options
		want    string
	}{
		{name: "direct"},
		{name: "bedrock", options: options{useBedrock: true}, want: "bedrock-2023-05-31"},
		{name: "vertex", options: options{vertexProject: "project", vertexLocation: "us-east5"}, want: "vertex-2023-10-16"},
		{name: "vertex without location", options: options{vertexProject: "project"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			version, pinned := tt.options.pinnedAPIVersion()
			require.Equal(t, tt.want, version)
			require.Equal(t, tt.want != "", pinned)
			require.Equal(t, pinned, tt.options.acceptsSamplingParams())
		})
	}
}
