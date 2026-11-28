package fantasy

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestImageJSON(t *testing.T) {
	t.Parallel()

	opts := ProviderOptions{"test": new(roundTripProviderData("option"))}
	file := FilePart{Filename: "cat.png", MediaType: "image/png", Data: []byte{1}, ProviderOptions: opts}
	t.Run("files and mask", func(t *testing.T) {
		call := ImageCall{Files: []FilePart{file}, Mask: &file}
		require.Equal(t, call, roundTripJSON(t, call))
	})
	t.Run("call", func(t *testing.T) {
		call := ImageCall{Prompt: "a hat", Files: []FilePart{file}, Mask: &file, N: new(int64(2)), ProviderOptions: opts}
		require.Equal(t, call, roundTripJSON(t, call))
	})
	t.Run("response", func(t *testing.T) {
		metadata := ProviderMetadata{"test": new(roundTripProviderData("metadata"))}
		response := ImageResponse{
			Model:            "image-v1",
			Images:           []FileContent{{MediaType: "image/png", Data: []byte{2}, ProviderMetadata: metadata}},
			Warnings:         []CallWarning{{Message: "note", Tool: FunctionTool{Name: "tool"}}},
			Usage:            Usage{InputTokens: 2},
			ProviderMetadata: metadata,
		}
		require.Equal(t, response, roundTripJSON(t, response))
	})
	t.Run("response without model", func(t *testing.T) {
		response := ImageResponse{Model: "previous"}
		require.NoError(t, json.Unmarshal([]byte(`{"images":[]}`), &response))
		require.Empty(t, response.Model)
	})
}

func TestImageCall_Validate(t *testing.T) {
	t.Parallel()

	png := FilePart{Data: []byte("png"), MediaType: "image/png"}

	tests := []struct {
		name    string
		call    ImageCall
		wantErr string
	}{
		{name: "prompt only", call: ImageCall{Prompt: "a cat"}},
		{name: "edit with mask", call: ImageCall{Prompt: "a hat", Files: []FilePart{png}, Mask: &png}},
		{name: "n set", call: ImageCall{Prompt: "a cat", N: new(int64(2))}},
		{
			name:    "zero n",
			call:    ImageCall{Prompt: "a cat", N: new(int64(0))},
			wantErr: "n must be greater than zero, got 0",
		},
		{
			name:    "negative n",
			call:    ImageCall{Prompt: "a cat", N: new(int64(-1))},
			wantErr: "n must be greater than zero, got -1",
		},
		{
			name:    "file without data",
			call:    ImageCall{Prompt: "a cat", Files: []FilePart{png, {MediaType: "image/png"}}},
			wantErr: "file 1 has no data",
		},
		{
			name:    "mask without file",
			call:    ImageCall{Prompt: "a cat", Mask: &png},
			wantErr: "a mask needs a file to edit",
		},
		{
			name:    "mask without data",
			call:    ImageCall{Prompt: "a cat", Files: []FilePart{png}, Mask: &FilePart{MediaType: "image/png"}},
			wantErr: "mask has no data",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			err := tt.call.Validate()
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tt.wantErr)
			var fantasyErr *Error
			require.ErrorAs(t, err, &fantasyErr)
			require.Equal(t, "invalid argument", fantasyErr.Title)
		})
	}
}
