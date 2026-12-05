package fantasy

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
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

type generateOnlyImageModel struct {
	response *ImageResponse
	err      error
	calls    int
}

func (m *generateOnlyImageModel) Generate(context.Context, ImageCall) (*ImageResponse, error) {
	m.calls++
	return m.response, m.err
}

func (m *generateOnlyImageModel) Stream(ctx context.Context, call ImageCall) (ImageStreamResponse, error) {
	return StreamGeneratedImages(ctx, m, call), nil
}

func (*generateOnlyImageModel) Provider() string { return "test" }

func (*generateOnlyImageModel) Model() string { return "image-v1" }

func TestStreamGeneratedImages(t *testing.T) {
	t.Parallel()

	first := FileContent{MediaType: "image/png", Data: []byte{1}}
	second := FileContent{MediaType: "image/png", Data: []byte{2}}
	warnings := []CallWarning{{Type: CallWarningTypeUnsupportedSetting, Setting: "seed"}}

	t.Run("streams warnings, each image, then finish", func(t *testing.T) {
		t.Parallel()

		metadata := ProviderMetadata{"test": new(roundTripProviderData("metadata"))}
		model := &generateOnlyImageModel{response: &ImageResponse{
			Images:           []FileContent{first, second},
			Model:            "image-v1",
			Warnings:         warnings,
			Usage:            Usage{InputTokens: 2, OutputTokens: 3},
			ProviderMetadata: metadata,
		}}

		stream, err := model.Stream(t.Context(), ImageCall{Prompt: "a cat"})
		require.NoError(t, err)

		require.Equal(t, []ImageStreamPart{
			{Type: ImageStreamPartTypeWarnings, Warnings: warnings},
			{Type: ImageStreamPartTypeImage, Image: first},
			{Type: ImageStreamPartTypeImage, Image: second},
			{Type: ImageStreamPartTypeFinish, Model: "image-v1", Usage: Usage{InputTokens: 2, OutputTokens: 3}, ProviderMetadata: metadata},
		}, slices.Collect(stream))
	})

	t.Run("omits the warnings part when there are none", func(t *testing.T) {
		t.Parallel()

		model := &generateOnlyImageModel{response: &ImageResponse{Images: []FileContent{first}, Model: "image-v1"}}

		stream, err := model.Stream(t.Context(), ImageCall{Prompt: "a cat"})
		require.NoError(t, err)

		parts := slices.Collect(stream)
		require.Len(t, parts, 2)
		require.Equal(t, ImageStreamPartTypeImage, parts[0].Type)
		require.Equal(t, ImageStreamPartTypeFinish, parts[1].Type)
	})

	t.Run("a generate failure is the only part", func(t *testing.T) {
		t.Parallel()

		failure := errors.New("boom")
		model := &generateOnlyImageModel{err: failure}

		stream, err := model.Stream(t.Context(), ImageCall{Prompt: "a cat"})
		require.NoError(t, err)

		parts := slices.Collect(stream)
		require.Len(t, parts, 1)
		require.Equal(t, ImageStreamPartTypeError, parts[0].Type)
		require.ErrorIs(t, parts[0].Error, failure)
	})

	t.Run("does not generate until iterated", func(t *testing.T) {
		t.Parallel()

		model := &generateOnlyImageModel{response: &ImageResponse{Images: []FileContent{first}}}

		stream, err := model.Stream(t.Context(), ImageCall{Prompt: "a cat"})
		require.NoError(t, err)
		require.Zero(t, model.calls)

		_ = slices.Collect(stream)
		require.Equal(t, 1, model.calls)
	})

	t.Run("stops when the consumer stops", func(t *testing.T) {
		t.Parallel()

		model := &generateOnlyImageModel{response: &ImageResponse{Images: []FileContent{first, second}}}

		stream, err := model.Stream(t.Context(), ImageCall{Prompt: "a cat"})
		require.NoError(t, err)

		var got []ImageStreamPart
		for part := range stream {
			got = append(got, part)
			break
		}
		require.Len(t, got, 1)
	})
}
