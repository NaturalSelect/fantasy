package openai

import (
	"encoding/json"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestImageProviderOptions_JSON(t *testing.T) {
	t.Parallel()
	opts := ImageProviderOptions{InputFidelity: new("high"), PartialImages: new(int64(2))}
	data, err := json.Marshal(opts)
	require.NoError(t, err)
	var direct ImageProviderOptions
	require.NoError(t, json.Unmarshal(data, &direct))
	require.Equal(t, opts, direct)
	decoded, err := fantasy.UnmarshalProviderOptions(map[string]json.RawMessage{Name: data})
	require.NoError(t, err)
	require.Equal(t, NewImageProviderOptions(&opts), decoded)
}

func TestImageMetadata_JSON(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name          string
		value, direct fantasy.ProviderOptionsData
		wire          string
	}{
		{
			name: "response",
			value: &ImageProviderMetadata{
				Created: 123, Background: "opaque", OutputFormat: "png", Quality: "high", Size: "1024x1024",
				InputImageTokens: new(int64(2)), InputTextTokens: new(int64(3)), OutputImageTokens: new(int64(4)), OutputTextTokens: new(int64(0)),
			},
			direct: &ImageProviderMetadata{},
			wire: `{"type":"openai.image_metadata","data":{"created":123,"background":"opaque","output_format":"png","quality":"high","size":"1024x1024",
				"input_image_tokens":2,"input_text_tokens":3,"output_image_tokens":4,"output_text_tokens":0}}`,
		},
		{
			name:   "file",
			value:  &ImageFileMetadata{RevisedPrompt: "sleepy cat"},
			direct: &ImageFileMetadata{},
			wire:   `{"type":"openai.image_file_metadata","data":{"revised_prompt":"sleepy cat"}}`,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			data, err := json.Marshal(tt.value)
			require.NoError(t, err)
			require.JSONEq(t, tt.wire, string(data))
			require.NoError(t, json.Unmarshal(data, tt.direct))
			require.Equal(t, tt.value, tt.direct)
			decoded, err := fantasy.UnmarshalProviderMetadata(map[string]json.RawMessage{Name: data})
			require.NoError(t, err)
			require.Equal(t, fantasy.ProviderMetadata{Name: tt.value}, decoded)
		})
	}
}
