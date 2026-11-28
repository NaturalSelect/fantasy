package fantasy

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

type roundTripProviderData string

func (roundTripProviderData) Options() {}

func (v roundTripProviderData) MarshalJSON() ([]byte, error) {
	return MarshalProviderType("test.round_trip", string(v))
}

func (v *roundTripProviderData) UnmarshalJSON(data []byte) error {
	return json.Unmarshal(data, (*string)(v))
}

func init() {
	RegisterProviderType("test.round_trip", func(data []byte) (ProviderOptionsData, error) {
		var v roundTripProviderData
		err := json.Unmarshal(data, &v)
		return &v, err
	})
}

func roundTripJSON[T any](t *testing.T, v T) T {
	t.Helper()
	data, err := json.Marshal(v)
	require.NoError(t, err)
	var got T
	require.NoError(t, json.Unmarshal(data, &got))
	return got
}

type sliceOptions []string

func (sliceOptions) Options()                     {}
func (sliceOptions) MarshalJSON() ([]byte, error) { return []byte(`[]`), nil }
func (sliceOptions) UnmarshalJSON([]byte) error   { return nil }

func TestCallJSON_NilProviderOptions(t *testing.T) {
	t.Parallel()

	keep := new(roundTripProviderData("option"))
	opts := ProviderOptions{"keep": keep, "absent": nil, "typed": (*roundTripProviderData)(nil), "slice": sliceOptions(nil)}
	image := &ImageCall{ProviderOptions: opts}
	embedding := &EmbeddingCall{ProviderOptions: opts}
	decision := &DecisionCall{ProviderOptions: opts}
	for _, tc := range []struct {
		name    string
		call    any
		options *ProviderOptions
	}{
		{"image", image, &image.ProviderOptions},
		{"embedding", embedding, &embedding.ProviderOptions},
		{"decision", decision, &decision.ProviderOptions},
	} {
		t.Run(tc.name+"/marshal", func(t *testing.T) {
			data, err := json.Marshal(tc.call)
			require.NoError(t, err)
			var wire struct {
				Options json.RawMessage `json:"provider_options"`
			}
			require.NoError(t, json.Unmarshal(data, &wire))
			require.JSONEq(t, `{"keep":{"type":"test.round_trip","data":"option"}}`, string(wire.Options))
		})
		t.Run(tc.name+"/unmarshal", func(t *testing.T) {
			require.NoError(t, json.Unmarshal([]byte(`{"provider_options":{"absent":null,"keep":{"type":"test.round_trip","data":"option"}}}`), tc.call))
			require.Equal(t, ProviderOptions{"keep": keep}, *tc.options)
		})
	}
}

func TestEmbeddingResponse_VectorJSON(t *testing.T) {
	t.Parallel()

	for _, invalid := range []string{`[[null]]`, `[null]`} {
		t.Run(invalid, func(t *testing.T) {
			err := json.Unmarshal([]byte(`{"embeddings":`+invalid+`}`), new(EmbeddingResponse))
			require.ErrorContains(t, err, "null")
		})
	}
	want := EmbeddingResponse{Embeddings: [][]float32{{math.MaxFloat32, -math.MaxFloat32, math.SmallestNonzeroFloat32, math.Float32frombits(1 << 31)}}}
	got := roundTripJSON(t, want)
	require.Equal(t, want, got)
	require.Equal(t, uint32(1<<31), math.Float32bits(got.Embeddings[0][3]))
}

func TestEmbeddingCall_JSON(t *testing.T) {
	t.Parallel()

	opts := ProviderOptions{"test": new(roundTripProviderData("option"))}
	want := EmbeddingCall{
		Inputs: []EmbeddingInput{{Parts: []MessagePart{
			TextPart{Text: "cat", ProviderOptions: opts},
			FilePart{Filename: "cat.png", MediaType: "image/png", Data: []byte{1, 2}},
			FileURLPart{URL: "gs://bucket/cat.png", MediaType: "image/png"},
		}}, TextEmbeddingInput("dog")},
		Dimensions:      new(int64(12)),
		ProviderOptions: opts,
	}
	require.Equal(t, want, roundTripJSON(t, want))
}

func TestEmbeddingResponse_JSONMetadata(t *testing.T) {
	t.Parallel()

	for _, metadata := range []ProviderMetadata{nil, {}, {"test": new(roundTripProviderData("metadata"))}} {
		want := EmbeddingResponse{
			Embeddings:       [][]float32{{0.2, -0.4}},
			Model:            "test",
			Usage:            Usage{InputTokens: 2},
			Warnings:         []CallWarning{{Message: "warning"}},
			ProviderMetadata: metadata,
		}
		require.Equal(t, want, roundTripJSON(t, want))
	}
}
