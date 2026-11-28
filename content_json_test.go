package fantasy

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFileURLPart_JSON(t *testing.T) {
	t.Parallel()

	option := new(roundTripProviderData("option"))
	for _, tc := range []struct {
		name string
		opts ProviderOptions
		want ProviderOptions
	}{
		{"without options", nil, nil},
		{"with options", ProviderOptions{"keep": option, "skip": nil}, ProviderOptions{"keep": option}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			part := FileURLPart{URL: "gs://bucket/cat.png", Filename: "cat.png", MediaType: "image/png", ProviderOptions: tc.opts}
			want := part
			want.ProviderOptions = tc.want
			require.Equal(t, ContentTypeFileURL, part.GetType())
			require.Equal(t, tc.opts, part.Options())
			require.Equal(t, want, roundTripJSON(t, part))

			data, err := json.Marshal(part)
			require.NoError(t, err)
			require.NotContains(t, string(data), `"skip"`)
			decoded, err := UnmarshalMessagePart(data)
			require.NoError(t, err)
			require.Equal(t, want, decoded)
			_, err = UnmarshalContent(data)
			require.ErrorContains(t, err, "unknown content type: file-url")

			msg := Message{Role: MessageRoleUser, Content: []MessagePart{&part}}
			require.Equal(t, []MessagePart{want}, roundTripJSON(t, msg).Content)
		})
	}
	t.Run("null option on wire", func(t *testing.T) {
		data := []byte(`{"type":"file-url","data":{"url":"https://example.org/cat.png","media_type":"image/png","provider_options":{"skip":null}}}`)
		part, err := UnmarshalMessagePart(data)
		require.NoError(t, err)
		require.Empty(t, part.Options())
	})
}
