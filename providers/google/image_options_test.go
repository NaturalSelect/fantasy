package google

import (
	"encoding/json"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestImageProviderOptions_JSON(t *testing.T) {
	t.Parallel()
	opts := &ImageProviderOptions{OutputCompressionQuality: new(int64(0)), ProminentPeople: new("ALLOW_PROMINENT_PEOPLE")}
	data, err := json.Marshal(opts)
	require.NoError(t, err)
	var direct ImageProviderOptions
	require.NoError(t, json.Unmarshal(data, &direct))
	require.Equal(t, opts, &direct)
	decoded, err := fantasy.UnmarshalProviderOptions(map[string]json.RawMessage{Name: data})
	require.NoError(t, err)
	require.Equal(t, NewImageProviderOptions(opts), decoded)
}

func TestImageMetadata_JSON(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		typeID, wire string
		want, direct fantasy.ProviderOptionsData
	}{
		{TypeImageMetadata, `{"type":"google.image_metadata","data":{"text":"A cat."}}`, &ImageProviderMetadata{Text: "A cat."}, &ImageProviderMetadata{}},
		{TypeImageFileMetadata, `{"type":"google.image_file_metadata","data":{"enhanced_prompt":"Two cats."}}`, &ImageFileMetadata{EnhancedPrompt: "Two cats."}, &ImageFileMetadata{}},
	} {
		t.Run(tc.typeID, func(t *testing.T) {
			data, err := json.Marshal(tc.want)
			require.NoError(t, err)
			require.JSONEq(t, tc.wire, string(data))
			require.NoError(t, json.Unmarshal(data, tc.direct))
			require.Equal(t, tc.want, tc.direct)
			decoded, err := fantasy.UnmarshalProviderMetadata(map[string]json.RawMessage{Name: data})
			require.NoError(t, err)
			require.Equal(t, tc.want, decoded[Name])
		})
	}
	for _, typedNil := range []fantasy.ProviderOptionsData{(*ImageProviderMetadata)(nil), (*ImageFileMetadata)(nil)} {
		data, err := json.Marshal(typedNil)
		require.NoError(t, err)
		require.JSONEq(t, `null`, string(data))
	}
}
