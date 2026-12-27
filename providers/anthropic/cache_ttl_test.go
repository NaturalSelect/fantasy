package anthropic

import (
	"context"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

// jsonPath walks decoded JSON by object keys and array indexes, and returns nil where the path ends.
func jsonPath(value any, path ...any) any {
	for _, step := range path {
		switch step := step.(type) {
		case string:
			object, ok := value.(map[string]any)
			if !ok {
				return nil
			}
			value = object[step]
		case int:
			array, ok := value.([]any)
			if !ok || step >= len(array) {
				return nil
			}
			value = array[step]
		}
	}
	return value
}

func cacheOptions(ttl CacheTTL) fantasy.ProviderOptions {
	return NewProviderCacheControlOptions(&ProviderCacheControlOptions{CacheControl: CacheControl{Type: "ephemeral", TTL: ttl}})
}

func cacheTTLTools(t *testing.T, ttl CacheTTL) map[string]fantasy.Tool {
	t.Helper()

	computerUse := ComputerUseToolOptions{
		DisplayWidthPx:  1024,
		DisplayHeightPx: 768,
		ToolVersion:     ComputerUse20250124,
		CacheControl:    &CacheControl{Type: "ephemeral", TTL: ttl},
	}
	return map[string]fantasy.Tool{
		"function": fantasy.FunctionTool{
			Name:            "weather",
			InputSchema:     map[string]any{"type": "object"},
			ProviderOptions: cacheOptions(ttl),
		},
		"computer use": NewComputerUseTool(computerUse, noopComputerRun).Definition(),
		// NOTE: A tool restored from JSON keeps its breakpoint as a plain map.
		"computer use after a JSON round trip": jsonRoundTripTool(t, NewComputerUseTool(computerUse, noopComputerRun)),
	}
}

func TestGenerate_SendsCacheTTL(t *testing.T) {
	t.Parallel()

	text := func(options fantasy.ProviderOptions) fantasy.MessagePart {
		return fantasy.TextPart{Text: "hello", ProviderOptions: options}
	}
	userCall := func(part fantasy.MessagePart) fantasy.Call {
		return fantasy.Call{Prompt: fantasy.Prompt{{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{part}}}}
	}
	assistantCall := func(part fantasy.MessagePart) fantasy.Call {
		return fantasy.Call{Prompt: fantasy.Prompt{
			{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: "hi"}}},
			{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{part}},
			{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: "more"}}},
		}}
	}
	tests := []struct {
		name string
		call func(t *testing.T, options fantasy.ProviderOptions, ttl CacheTTL) fantasy.Call
		path []any
	}{
		{
			name: "system prompt",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return fantasy.Call{Prompt: fantasy.Prompt{
					{Role: fantasy.MessageRoleSystem, Content: []fantasy.MessagePart{text(options)}},
					{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: "hi"}}},
				}}
			},
			path: []any{"system", 0, "cache_control"},
		},
		{
			name: "user text",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return userCall(text(options))
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "image",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return userCall(fantasy.FilePart{Data: []byte{1, 2, 3}, MediaType: "image/png", ProviderOptions: options})
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "image URL",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return userCall(fantasy.FileURLPart{URL: "https://example.com/image.png", MediaType: "image/png", ProviderOptions: options})
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "PDF",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return userCall(fantasy.FilePart{Data: []byte("pdf"), MediaType: "application/pdf", ProviderOptions: options})
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "PDF URL",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return userCall(fantasy.FileURLPart{URL: "https://example.com/document.pdf", MediaType: "application/pdf", ProviderOptions: options})
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "text document",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return userCall(fantasy.FilePart{Data: []byte("# notes"), MediaType: "text/markdown", ProviderOptions: options})
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "tool result",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return fantasy.Call{Prompt: fantasy.Prompt{{Role: fantasy.MessageRoleTool, Content: []fantasy.MessagePart{
					fantasy.ToolResultPart{ToolCallID: "toolu_1", Output: fantasy.ToolResultOutputContentText{Text: "sunny"}, ProviderOptions: options},
				}}}}
			},
			path: []any{"messages", 0, "content", 0, "cache_control"},
		},
		{
			name: "assistant text",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return assistantCall(text(options))
			},
			path: []any{"messages", 1, "content", 0, "cache_control"},
		},
		{
			name: "tool use",
			call: func(_ *testing.T, options fantasy.ProviderOptions, _ CacheTTL) fantasy.Call {
				return assistantCall(fantasy.ToolCallPart{ToolCallID: "toolu_1", ToolName: "weather", Input: `{}`, ProviderOptions: options})
			},
			path: []any{"messages", 1, "content", 0, "cache_control"},
		},
	}
	for name := range cacheTTLTools(t, "") {
		tests = append(tests, struct {
			name string
			call func(t *testing.T, options fantasy.ProviderOptions, ttl CacheTTL) fantasy.Call
			path []any
		}{
			name: name + " tool",
			call: func(t *testing.T, _ fantasy.ProviderOptions, ttl CacheTTL) fantasy.Call {
				return fantasy.Call{Prompt: testPrompt(), Tools: []fantasy.Tool{cacheTTLTools(t, ttl)[name]}}
			},
			path: []any{"tools", 0, "cache_control"},
		})
	}

	ttls := []struct {
		ttl  CacheTTL
		want map[string]any
	}{
		{CacheTTL1h, map[string]any{"type": "ephemeral", "ttl": "1h"}},
		{CacheTTL5m, map[string]any{"type": "ephemeral", "ttl": "5m"}},
		{"", map[string]any{"type": "ephemeral"}},
	}
	for _, tt := range tests {
		for _, ttl := range ttls {
			t.Run(tt.name+"/"+string(ttl.ttl), func(t *testing.T) {
				t.Parallel()

				server, calls := newAnthropicJSONServer(mockAnthropicGenerateResponse())
				defer server.Close()
				provider, err := New(WithAPIKey("test-api-key"), WithBaseURL(server.URL))
				require.NoError(t, err)
				model, err := provider.LanguageModel(context.Background(), "claude-sonnet-4-20250514")
				require.NoError(t, err)

				_, err = model.Generate(context.Background(), tt.call(t, cacheOptions(ttl.ttl), ttl.ttl))
				require.NoError(t, err)

				body := awaitAnthropicCall(t, calls).body
				require.Equal(t, ttl.want, jsonPath(body, tt.path...))
			})
		}
	}
}

func TestComputerUseToolJSON_RejectsInvalidCacheControl(t *testing.T) {
	t.Parallel()

	cuTool := NewComputerUseTool(ComputerUseToolOptions{DisplayWidthPx: 1024, DisplayHeightPx: 768, ToolVersion: ComputerUse20250124}, noopComputerRun).Definition()
	cuTool.Args["cache_control"] = "ephemeral"

	_, err := computerUseToolJSON(cuTool)
	require.ErrorContains(t, err, "invalid cache_control")
}
