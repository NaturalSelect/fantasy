package openai

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/packages/param"
)

type imageModel struct {
	modelID  string
	provider string
	client   openai.Client
}

var _ fantasy.ImageModelProvider = (*provider)(nil)

func newImageModel(modelID, provider string, client openai.Client) imageModel {
	return imageModel{modelID: modelID, provider: provider, client: client}
}

// Model implements fantasy.ImageModel.
func (m imageModel) Model() string {
	return m.modelID
}

// Provider implements fantasy.ImageModel.
func (m imageModel) Provider() string {
	return m.provider
}

// Generate implements fantasy.ImageModel. It edits the reference images when
// the call has any, and generates from the prompt alone otherwise.
func (m imageModel) Generate(ctx context.Context, call fantasy.ImageCall) (*fantasy.ImageResponse, error) {
	options, warnings, err := m.prepareCall(call)
	if err != nil {
		return nil, err
	}
	if options.PartialImages != nil {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: "partial_images",
			Message: "only used when streaming GPT image models",
		})
	}
	requestOptions := imageCallRequestOptions(call)

	var response *openai.ImagesResponse
	if len(call.Files) == 0 {
		response, err = m.client.Images.Generate(ctx, m.generateParams(call, options), requestOptions...)
	} else {
		params, paramsErr := m.editParams(call, options)
		if paramsErr != nil {
			return nil, paramsErr
		}
		response, err = m.client.Images.Edit(ctx, params, requestOptions...)
	}
	if err != nil {
		return nil, toProviderErr(err)
	}

	return toImageResponse(response, m.modelID, warnings)
}

// prepareCall validates the call and returns the options and warnings that
// apply to it, whether it is sent as a request or as a stream.
func (m imageModel) prepareCall(call fantasy.ImageCall) (*ImageProviderOptions, []fantasy.CallWarning, error) {
	if err := call.Validate(); err != nil {
		return nil, nil, err
	}
	if call.Prompt == "" {
		return nil, nil, &fantasy.Error{Title: "invalid argument", Message: "image prompt is empty"}
	}
	if call.N != nil && *call.N > 10 {
		return nil, nil, &fantasy.Error{Title: "invalid argument", Message: "n must be between 1 and 10"}
	}
	if m.modelID == "dall-e-3" && len(call.Files) == 0 && call.N != nil && *call.N != 1 {
		return nil, nil, &fantasy.Error{Title: "invalid argument", Message: "dall-e-3 requires n = 1"}
	}
	if strings.HasPrefix(m.modelID, "gpt-image") && len(call.Files) > 16 {
		return nil, nil, &fantasy.Error{Title: "invalid argument", Message: "GPT image edits accept at most 16 input images"}
	}
	options, err := imageProviderOptions(call)
	if err != nil {
		return nil, nil, err
	}
	if options.InputFidelity != nil {
		switch openai.ImageEditParamsInputFidelity(*options.InputFidelity) {
		case openai.ImageEditParamsInputFidelityHigh, openai.ImageEditParamsInputFidelityLow:
		default:
			return nil, nil, &fantasy.Error{Title: "invalid argument", Message: `input_fidelity must be "high" or "low"`}
		}
	}
	return options, imageCallWarnings(call, options), nil
}

func imageProviderOptions(call fantasy.ImageCall) (*ImageProviderOptions, error) {
	v := call.ProviderOptions[Name]
	if v == nil {
		return &ImageProviderOptions{}, nil
	}
	options, ok := v.(*ImageProviderOptions)
	if !ok {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "openai provider options should be *openai.ImageProviderOptions"}
	}
	return cmp.Or(options, &ImageProviderOptions{}), nil
}

func imageCallWarnings(call fantasy.ImageCall, options *ImageProviderOptions) []fantasy.CallWarning {
	var warnings []fantasy.CallWarning
	if call.AspectRatio != "" {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: "aspect_ratio",
			Message: "use size instead",
		})
	}
	if call.Seed != nil {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: "seed",
		})
	}
	if len(call.Files) == 0 && options.InputFidelity != nil {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: "input_fidelity",
			Message: "only used when editing images",
		})
	}
	if len(call.Files) > 0 && options.Moderation != nil {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: "moderation",
			Message: "not supported when editing images",
		})
	}
	if len(call.Files) > 0 && options.Style != nil {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: "style",
			Message: "not supported when editing images",
		})
	}
	return warnings
}

// isDallE reports whether the model returns image URLs unless asked for base64.
func (m imageModel) isDallE() bool {
	return strings.HasPrefix(m.modelID, "dall-e")
}

func (m imageModel) generateParams(call fantasy.ImageCall, options *ImageProviderOptions) openai.ImageGenerateParams {
	params := openai.ImageGenerateParams{
		Model:  m.modelID,
		Prompt: call.Prompt,
		Size:   openai.ImageGenerateParamsSize(call.Size),
	}
	if call.N != nil {
		params.N = param.NewOpt(*call.N)
	}
	if m.isDallE() {
		params.ResponseFormat = openai.ImageGenerateParamsResponseFormatB64JSON
	}
	if options.Quality != nil {
		params.Quality = openai.ImageGenerateParamsQuality(*options.Quality)
	}
	if options.Background != nil {
		params.Background = openai.ImageGenerateParamsBackground(*options.Background)
	}
	if options.OutputFormat != nil {
		params.OutputFormat = openai.ImageGenerateParamsOutputFormat(*options.OutputFormat)
	}
	if options.OutputCompression != nil {
		params.OutputCompression = param.NewOpt(*options.OutputCompression)
	}
	if options.Moderation != nil {
		params.Moderation = openai.ImageGenerateParamsModeration(*options.Moderation)
	}
	if options.Style != nil {
		params.Style = openai.ImageGenerateParamsStyle(*options.Style)
	}
	if options.User != nil {
		params.User = param.NewOpt(*options.User)
	}
	return params
}

func (m imageModel) editParams(call fantasy.ImageCall, options *ImageProviderOptions) (openai.ImageEditParams, error) {
	params := openai.ImageEditParams{
		Model:  m.modelID,
		Prompt: call.Prompt,
		Size:   openai.ImageEditParamsSize(call.Size),
	}
	for _, file := range call.Files {
		upload, err := toImageUpload(file)
		if err != nil {
			return params, err
		}
		if len(call.Files) == 1 {
			params.Image.OfFile = upload
		} else {
			params.Image.OfFileArray = append(params.Image.OfFileArray, upload)
		}
	}
	if call.Mask != nil {
		mask, err := toImageUpload(*call.Mask)
		if err != nil {
			return params, err
		}
		params.Mask = mask
	}
	if options.InputFidelity != nil {
		params.InputFidelity = openai.ImageEditParamsInputFidelity(*options.InputFidelity)
	}
	if call.N != nil {
		params.N = param.NewOpt(*call.N)
	}
	if m.isDallE() {
		params.ResponseFormat = openai.ImageEditParamsResponseFormatB64JSON
	}
	if options.Quality != nil {
		params.Quality = openai.ImageEditParamsQuality(*options.Quality)
	}
	if options.Background != nil {
		params.Background = openai.ImageEditParamsBackground(*options.Background)
	}
	if options.OutputFormat != nil {
		params.OutputFormat = openai.ImageEditParamsOutputFormat(*options.OutputFormat)
	}
	if options.OutputCompression != nil {
		params.OutputCompression = param.NewOpt(*options.OutputCompression)
	}
	if options.User != nil {
		params.User = param.NewOpt(*options.User)
	}
	return params, nil
}

// NOTE: the API reads the image type from the filename, so derive a missing name from the media type.
func toImageUpload(file fantasy.FilePart) (io.Reader, error) {
	if file.MediaType == "" {
		file.MediaType = http.DetectContentType(file.Data)
		if !strings.HasPrefix(file.MediaType, "image/") {
			return nil, &fantasy.Error{Title: "invalid argument", Message: "could not detect an image media type"}
		}
	}
	mediaType, _, err := mime.ParseMediaType(file.MediaType)
	if err != nil {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "invalid image media type", Cause: err}
	}
	filename := file.Filename
	if filename == "" {
		filename = "image"
		if subtype, ok := strings.CutPrefix(mediaType, "image/"); ok {
			filename += "." + subtype
		}
	}
	return openai.File(bytes.NewReader(file.Data), filename, file.MediaType), nil
}

func toImageResponse(response *openai.ImagesResponse, modelID string, warnings []fantasy.CallWarning) (*fantasy.ImageResponse, error) {
	if response == nil {
		return nil, &fantasy.Error{Title: "invalid response", Message: "provider returned nil response"}
	}

	urlOnly, empty := 0, 0
	images := make([]fantasy.FileContent, 0, len(response.Data))
	for _, image := range response.Data {
		file, err := toImageFile(image.B64JSON, string(response.OutputFormat))
		if err != nil {
			return nil, err
		}
		if len(file.Data) == 0 {
			if image.URL != "" {
				urlOnly++
			} else {
				empty++
			}
			continue
		}
		if image.RevisedPrompt != "" {
			file.ProviderMetadata = fantasy.ProviderMetadata{Name: &ImageFileMetadata{RevisedPrompt: image.RevisedPrompt}}
		}
		images = append(images, file)
	}
	if urlOnly > 0 {
		if len(images) == 0 {
			return nil, &fantasy.Error{
				Title:   "invalid response",
				Message: "images were returned as URLs, which this provider does not download; use a model or endpoint that returns b64_json",
			}
		}
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeOther,
			Message: fmt.Sprintf("URL-only images skipped: %d (this provider does not download URLs)", urlOnly),
		})
	}
	if len(images) == 0 {
		return nil, &fantasy.Error{Title: "no image generated", Message: "the response contained no image data"}
	}
	if empty > 0 {
		warnings = append(warnings, fantasy.CallWarning{Type: fantasy.CallWarningTypeOther, Message: fmt.Sprintf("empty images skipped: %d", empty)})
	}

	return &fantasy.ImageResponse{
		Images:           images,
		Model:            modelID,
		ProviderMetadata: imageResponseMetadata(response),
		Warnings:         warnings,
		Usage: fantasy.Usage{
			InputTokens:  response.Usage.InputTokens,
			OutputTokens: response.Usage.OutputTokens,
			TotalTokens:  response.Usage.TotalTokens,
		},
	}, nil
}

// toImageFile decodes a base64 image. It returns an empty file when there is no data.
func toImageFile(b64JSON, outputFormat string) (fantasy.FileContent, error) {
	data, err := base64.StdEncoding.DecodeString(b64JSON)
	if err != nil {
		return fantasy.FileContent{}, &fantasy.Error{Title: "invalid response", Message: "generated image is not valid base64", Cause: err}
	}
	if len(data) == 0 {
		return fantasy.FileContent{}, nil
	}
	mediaType := http.DetectContentType(data)
	if outputFormat != "" {
		mediaType = "image/" + outputFormat
	}
	return fantasy.FileContent{MediaType: mediaType, Data: data}, nil
}

func imageResponseMetadata(response *openai.ImagesResponse) fantasy.ProviderMetadata {
	metadata := ImageProviderMetadata{
		Created:      response.Created,
		Background:   string(response.Background),
		OutputFormat: string(response.OutputFormat),
		Quality:      string(response.Quality),
		Size:         string(response.Size),
	}
	input := response.Usage.InputTokensDetails
	if input.JSON.ImageTokens.Valid() {
		metadata.InputImageTokens = new(input.ImageTokens)
	}
	if input.JSON.TextTokens.Valid() {
		metadata.InputTextTokens = new(input.TextTokens)
	}
	output := response.Usage.OutputTokensDetails
	if output.JSON.ImageTokens.Valid() {
		metadata.OutputImageTokens = new(output.ImageTokens)
	}
	if output.JSON.TextTokens.Valid() {
		metadata.OutputTextTokens = new(output.TextTokens)
	}
	if metadata == (ImageProviderMetadata{}) {
		return nil
	}
	return fantasy.ProviderMetadata{Name: &metadata}
}
