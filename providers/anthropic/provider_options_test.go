package anthropic

import (
	"encoding/json"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func decodeCacheControl(t *testing.T, data string) CacheControl {
	t.Helper()

	var options fantasy.ProviderOptions
	require.NoError(t, json.Unmarshal([]byte(data), &options))
	cacheControl := GetCacheControl(options)
	require.NotNil(t, cacheControl)
	return *cacheControl
}

func TestProviderCacheControlOptionsJSON(t *testing.T) {
	t.Parallel()

	t.Run("round trips a TTL", func(t *testing.T) {
		t.Parallel()

		want := CacheControl{Type: "ephemeral", TTL: CacheTTL1h}
		data, err := json.Marshal(NewProviderCacheControlOptions(&ProviderCacheControlOptions{CacheControl: want}))
		require.NoError(t, err)
		require.Equal(t, want, decodeCacheControl(t, string(data)))
	})

	t.Run("leaves the TTL out when unset", func(t *testing.T) {
		t.Parallel()

		data, err := json.Marshal(NewProviderCacheControlOptions(&ProviderCacheControlOptions{CacheControl: CacheControl{Type: "ephemeral"}}))
		require.NoError(t, err)
		require.NotContains(t, string(data), "ttl")
	})

	t.Run("reads data written before TTLs existed", func(t *testing.T) {
		t.Parallel()

		got := decodeCacheControl(t, `{"anthropic":{"type":"anthropic.cache_control_options","data":{"cache_control":{"type":"ephemeral"}}}}`)
		require.Equal(t, CacheControl{Type: "ephemeral"}, got)
	})
}

func TestToolResultCacheControl(t *testing.T) {
	t.Parallel()

	result := func(options fantasy.ProviderOptions) fantasy.MessagePart {
		return fantasy.ToolResultPart{ToolCallID: "toolu_1", Output: fantasy.ToolResultOutputContentText{Text: "ok"}, ProviderOptions: options}
	}
	message := func(options fantasy.ProviderOptions, parts ...fantasy.MessagePart) fantasy.Message {
		return fantasy.Message{Role: fantasy.MessageRoleTool, Content: parts, ProviderOptions: options}
	}

	t.Run("is an untyped nil without a breakpoint", func(t *testing.T) {
		t.Parallel()

		require.Nil(t, ToolResultCacheControl(message(nil, result(nil)), 0))
		require.Nil(t, ToolResultCacheControl(message(nil, result(nil)), 5))
		require.Nil(t, ToolResultCacheControl(message(nil, result(nil)), -1))
		require.Nil(t, ToolResultCacheControl(message(cacheOptions(""), result(nil), result(nil)), 0), "only the last part falls back to the message")
	})

	t.Run("ignores a breakpoint without a type", func(t *testing.T) {
		t.Parallel()

		options := NewProviderCacheControlOptions(&ProviderCacheControlOptions{})
		require.Nil(t, ToolResultCacheControl(message(nil, result(options)), 0))
	})

	t.Run("returns the breakpoint of the part", func(t *testing.T) {
		t.Parallel()

		got := ToolResultCacheControl(message(nil, result(cacheOptions(CacheTTL1h))), 0)
		require.Equal(t, CacheControl{Type: "ephemeral", TTL: CacheTTL1h}, got)
	})

	t.Run("falls back to the message on the last part", func(t *testing.T) {
		t.Parallel()

		got := ToolResultCacheControl(message(cacheOptions(CacheTTL5m), result(nil), result(nil)), 1)
		require.Equal(t, CacheControl{Type: "ephemeral", TTL: CacheTTL5m}, got)
	})
}
