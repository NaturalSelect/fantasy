package fantasy

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestProviderMetadata_NilEntries(t *testing.T) {
	t.Parallel()

	keep := new(roundTripProviderData("metadata"))
	want := ProviderMetadata{"keep": keep}
	metadata := ProviderMetadata{"keep": keep, "typed": (*roundTripProviderData)(nil), "slice": sliceOptions(nil)}
	for _, carrier := range []any{
		Response{ProviderMetadata: metadata},
		StepResult{Response: Response{ProviderMetadata: metadata}},
		StreamPart{ProviderMetadata: metadata},
		ImageResponse{ProviderMetadata: metadata},
		EmbeddingResponse{ProviderMetadata: metadata},
		DecisionResponse{ProviderMetadata: metadata},
		ObjectResponse{ProviderMetadata: metadata},
		ObjectStreamPart{ProviderMetadata: metadata},
		ObjectResult[string]{ProviderMetadata: metadata},
		TextContent{ProviderMetadata: metadata},
		ReasoningContent{ProviderMetadata: metadata},
		FileContent{ProviderMetadata: metadata},
		SourceContent{ProviderMetadata: metadata},
		ToolCallContent{ProviderMetadata: metadata},
		ToolResultContent{Result: ToolResultOutputContentText{Text: "ok"}, ProviderMetadata: metadata},
	} {
		typ := reflect.TypeOf(carrier)
		t.Run(typ.Name(), func(t *testing.T) {
			data, err := json.Marshal(carrier)
			require.NoError(t, err)
			for _, omitted := range []string{`"typed":`, `"slice":`} {
				require.NotContains(t, string(data), omitted)
			}
			got := reflect.New(typ)
			require.NoError(t, json.Unmarshal(data, got.Interface()))
			require.Equal(t, want, got.Elem().FieldByName("ProviderMetadata").Interface())
		})
	}

	t.Run("nil interface", func(t *testing.T) {
		data, err := json.Marshal(ProviderMetadata{"absent": nil})
		require.NoError(t, err)
		require.JSONEq(t, `{}`, string(data))
	})

	t.Run("stored null", func(t *testing.T) {
		var response DecisionResponse
		err := json.Unmarshal([]byte(`{"provider_metadata":{"absent":null,"keep":{"type":"test.round_trip","data":"metadata"}}}`), &response)
		require.NoError(t, err)
		require.Equal(t, want, response.ProviderMetadata)
	})
}
