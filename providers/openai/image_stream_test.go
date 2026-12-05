package openai

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func newImageStreamTestModel(t *testing.T, modelID string, status int, body string) (fantasy.ImageModel, *imageRequest) {
	t.Helper()

	request := &imageRequest{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		*request = imageRequest{path: r.URL.Path, contentType: r.Header.Get("Content-Type"), body: raw}
		if status != http.StatusOK {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)

	p, err := New(WithAPIKey("test-api-key"), WithBaseURL(server.URL))
	require.NoError(t, err)
	imageProvider, ok := p.(fantasy.ImageModelProvider)
	require.True(t, ok)
	model, err := imageProvider.ImageModel(t.Context(), modelID)
	require.NoError(t, err)
	return model, request
}

func imageStreamBody(events ...map[string]any) string {
	var body strings.Builder
	for _, event := range events {
		data, _ := json.Marshal(event)
		fmt.Fprintf(&body, "event: %s\ndata: %s\n\n", event["type"], data)
	}
	return body.String()
}

func partialImageEvent(kind string, index int, data string) map[string]any {
	return map[string]any{
		"type":                kind + ".partial_image",
		"b64_json":            base64.StdEncoding.EncodeToString([]byte(data)),
		"partial_image_index": index,
		"output_format":       "png",
		"created_at":          1700000000,
	}
}

func completedImageEvent(kind, data string) map[string]any {
	return map[string]any{
		"type":          kind + ".completed",
		"b64_json":      base64.StdEncoding.EncodeToString([]byte(data)),
		"output_format": "png",
		"created_at":    1700000000,
		"background":    "opaque",
		"quality":       "high",
		"size":          "1024x1024",
		"usage":         map[string]any{"input_tokens": 11, "output_tokens": 22, "total_tokens": 33},
	}
}

func collectImageStream(t *testing.T, model fantasy.ImageModel, call fantasy.ImageCall) []fantasy.ImageStreamPart {
	t.Helper()

	stream, err := model.Stream(t.Context(), call)
	require.NoError(t, err)
	return slices.Collect(stream)
}

func imageStreamPartTypes(parts []fantasy.ImageStreamPart) []fantasy.ImageStreamPartType {
	types := make([]fantasy.ImageStreamPartType, 0, len(parts))
	for _, part := range parts {
		types = append(types, part.Type)
	}
	return types
}

func TestImageModel_Stream(t *testing.T) {
	t.Parallel()

	t.Run("should stream previews then the final image", func(t *testing.T) {
		t.Parallel()

		model, request := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(
			partialImageEvent("image_generation", 0, "preview-0"),
			map[string]any{"type": "image_generation.unknown"},
			partialImageEvent("image_generation", 1, "preview-1"),
			completedImageEvent("image_generation", "final"),
		))

		parts := collectImageStream(t, model, fantasy.ImageCall{
			Prompt:          "a cat",
			ProviderOptions: NewImageProviderOptions(&ImageProviderOptions{PartialImages: new(int64(2))}),
		})

		require.Equal(t, []fantasy.ImageStreamPartType{
			fantasy.ImageStreamPartTypePartialImage,
			fantasy.ImageStreamPartTypePartialImage,
			fantasy.ImageStreamPartTypeImage,
			fantasy.ImageStreamPartTypeFinish,
		}, imageStreamPartTypes(parts))
		require.Equal(t, []byte("preview-0"), parts[0].Image.Data)
		require.Equal(t, []byte("preview-1"), parts[1].Image.Data)
		require.Equal(t, []byte("final"), parts[2].Image.Data)
		require.Equal(t, "image/png", parts[2].Image.MediaType)
		require.Equal(t, "gpt-image-1", parts[3].Model)
		require.Equal(t, fantasy.Usage{InputTokens: 11, OutputTokens: 22, TotalTokens: 33}, parts[3].Usage)
		require.Equal(t, fantasy.ProviderMetadata{Name: &ImageProviderMetadata{
			Created:      1700000000,
			Background:   "opaque",
			OutputFormat: "png",
			Quality:      "high",
			Size:         "1024x1024",
		}}, parts[3].ProviderMetadata)

		require.Equal(t, "/images/generations", request.path)
		body := request.jsonBody(t)
		require.Equal(t, true, body["stream"])
		require.EqualValues(t, 2, body["partial_images"])
	})

	t.Run("should stream only the final image without partial images", func(t *testing.T) {
		t.Parallel()

		model, request := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(
			completedImageEvent("image_generation", "final"),
		))

		parts := collectImageStream(t, model, fantasy.ImageCall{Prompt: "a cat"})

		require.Equal(t, []fantasy.ImageStreamPartType{fantasy.ImageStreamPartTypeImage, fantasy.ImageStreamPartTypeFinish}, imageStreamPartTypes(parts))
		body := request.jsonBody(t)
		require.Equal(t, true, body["stream"])
		require.NotContains(t, body, "partial_images")
	})

	t.Run("should stream warnings first", func(t *testing.T) {
		t.Parallel()

		model, _ := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(
			completedImageEvent("image_generation", "final"),
		))

		parts := collectImageStream(t, model, fantasy.ImageCall{Prompt: "a cat", Seed: new(int64(1))})

		require.Equal(t, fantasy.ImageStreamPartTypeWarnings, parts[0].Type)
		require.Equal(t, "seed", parts[0].Warnings[0].Setting)
		require.Len(t, parts, 3)
	})

	t.Run("should stream an edit", func(t *testing.T) {
		t.Parallel()

		model, request := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(
			partialImageEvent("image_edit", 0, "preview"),
			completedImageEvent("image_edit", "edited"),
		))

		parts := collectImageStream(t, model, fantasy.ImageCall{
			Prompt:          "add a hat",
			Files:           []fantasy.FilePart{{Data: []byte("cat-bytes"), MediaType: "image/png"}},
			ProviderOptions: NewImageProviderOptions(&ImageProviderOptions{PartialImages: new(int64(1))}),
		})

		require.Equal(t, []fantasy.ImageStreamPartType{
			fantasy.ImageStreamPartTypePartialImage,
			fantasy.ImageStreamPartTypeImage,
			fantasy.ImageStreamPartTypeFinish,
		}, imageStreamPartTypes(parts))
		require.Equal(t, []byte("edited"), parts[1].Image.Data)
		require.Equal(t, fantasy.Usage{InputTokens: 11, OutputTokens: 22, TotalTokens: 33}, parts[2].Usage)

		require.Equal(t, "/images/edits", request.path)
		form := request.multipartForm(t)
		require.Equal(t, []string{"true"}, form.Value["stream"])
		require.Equal(t, []string{"1"}, form.Value["partial_images"])
	})

	t.Run("dall-e models stream the generated image", func(t *testing.T) {
		t.Parallel()

		p, request := newImageTestProvider(t, imageResponse([]byte("image")))
		model, err := p.ImageModel(t.Context(), "dall-e-3")
		require.NoError(t, err)

		parts := collectImageStream(t, model, fantasy.ImageCall{Prompt: "a cat"})

		require.Equal(t, []fantasy.ImageStreamPartType{fantasy.ImageStreamPartTypeImage, fantasy.ImageStreamPartTypeFinish}, imageStreamPartTypes(parts))
		require.Equal(t, []byte("image"), parts[0].Image.Data)
		require.NotContains(t, request.jsonBody(t), "stream")
	})

	t.Run("a call that is not valid fails before streaming", func(t *testing.T) {
		t.Parallel()

		model, request := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, "")

		stream, err := model.Stream(t.Context(), fantasy.ImageCall{})

		var apiErr *fantasy.Error
		require.ErrorAs(t, err, &apiErr)
		require.Equal(t, "invalid argument", apiErr.Title)
		require.Nil(t, stream)
		require.Empty(t, request.path)
	})

	t.Run("a stream without a final image is an incomplete stream", func(t *testing.T) {
		t.Parallel()

		model, _ := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(
			partialImageEvent("image_generation", 0, "preview"),
		))

		parts := collectImageStream(t, model, fantasy.ImageCall{Prompt: "a cat"})

		require.Equal(t, []fantasy.ImageStreamPartType{fantasy.ImageStreamPartTypePartialImage, fantasy.ImageStreamPartTypeError}, imageStreamPartTypes(parts))
		requireRetryableUnexpectedEOF(t, parts[1].Error)
	})

	t.Run("an image that is not valid base64 ends the stream", func(t *testing.T) {
		t.Parallel()

		event := partialImageEvent("image_generation", 0, "")
		event["b64_json"] = "%%%"
		model, _ := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(event, completedImageEvent("image_generation", "final")))

		parts := collectImageStream(t, model, fantasy.ImageCall{Prompt: "a cat"})

		require.Len(t, parts, 1)
		require.Equal(t, fantasy.ImageStreamPartTypeError, parts[0].Type)
		require.ErrorContains(t, parts[0].Error, "not valid base64")
	})

	t.Run("a failed request is the only part", func(t *testing.T) {
		t.Parallel()

		model, _ := newImageStreamTestModel(t, "gpt-image-1", http.StatusBadRequest, `{"error":{"message":"bad prompt","type":"invalid_request_error"}}`)

		parts := collectImageStream(t, model, fantasy.ImageCall{Prompt: "a cat"})

		require.Len(t, parts, 1)
		require.Equal(t, fantasy.ImageStreamPartTypeError, parts[0].Type)
		var providerErr *fantasy.ProviderError
		require.ErrorAs(t, parts[0].Error, &providerErr)
		require.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
	})

	t.Run("stops when the consumer stops", func(t *testing.T) {
		t.Parallel()

		model, _ := newImageStreamTestModel(t, "gpt-image-1", http.StatusOK, imageStreamBody(
			partialImageEvent("image_generation", 0, "preview"),
			completedImageEvent("image_generation", "final"),
		))

		stream, err := model.Stream(t.Context(), fantasy.ImageCall{Prompt: "a cat"})
		require.NoError(t, err)
		var got []fantasy.ImageStreamPart
		for part := range stream {
			got = append(got, part)
			break
		}
		require.Len(t, got, 1)
	})
}

func TestImageModel_Generate_PartialImagesWarning(t *testing.T) {
	t.Parallel()

	model, request := newImageTestModel(t, imageResponse([]byte("image")))

	response, err := model.Generate(t.Context(), fantasy.ImageCall{
		Prompt:          "a cat",
		ProviderOptions: NewImageProviderOptions(&ImageProviderOptions{PartialImages: new(int64(2))}),
	})
	require.NoError(t, err)

	require.Len(t, response.Warnings, 1)
	require.Equal(t, fantasy.CallWarningTypeUnsupportedSetting, response.Warnings[0].Type)
	require.Equal(t, "partial_images", response.Warnings[0].Setting)
	require.NotContains(t, request.jsonBody(t), "partial_images")
}
