package google

import (
	"encoding/json"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestProviderFileOptions_JSON(t *testing.T) {
	t.Parallel()
	opts := &ProviderFileOptions{
		Resolution: new("high"), StartOffset: new(10500 * time.Millisecond), EndOffset: new(30 * time.Second),
		FPS: new(3.5), StartPage: new(1), EndPage: new(3), SheetIndex: new(2), VisibleCells: new("A1:B5"),
	}
	data, err := json.Marshal(opts)
	require.NoError(t, err)
	require.Equal(t, "google.file_options", TypeProviderFileOptions)
	require.JSONEq(t, `{"type":"google.file_options","data":{"resolution":"high","start_offset":10500000000,"end_offset":30000000000,"fps":3.5,"start_page":1,"end_page":3,"sheet_index":2,"visible_cells":"A1:B5"}}`, string(data))
	var direct ProviderFileOptions
	require.NoError(t, json.Unmarshal(data, &direct))
	require.Equal(t, opts, &direct)
	decoded, err := fantasy.UnmarshalProviderOptions(map[string]json.RawMessage{Name: data})
	require.NoError(t, err)
	require.Equal(t, NewProviderFileOptions(opts), decoded)
}

func TestProviderFileOptions_TypedNil(t *testing.T) {
	t.Parallel()
	var opts *ProviderFileOptions
	require.Equal(t, fantasy.ProviderOptions{}, NewProviderFileOptions(opts))
	data, err := json.Marshal(fantasy.ProviderOptions{Name: opts})
	require.NoError(t, err)
	require.JSONEq(t, `{}`, string(data))
}
