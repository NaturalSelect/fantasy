package google

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"net/http"
	"strings"

	"charm.land/fantasy"
	"google.golang.org/genai"
)

type imageModel struct {
	modelID  string
	provider string
	client   *genai.Client
}

var _ fantasy.ImageModelProvider = (*provider)(nil)

// ImageModel implements fantasy.ImageModelProvider. Imagen models and Gemini
// image models are both supported, and told apart by their model ID.
func (a *provider) ImageModel(ctx context.Context, modelID string) (fantasy.ImageModel, error) {
	if modelID == "" {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "image model ID is empty"}
	}
	client, err := a.newClient(ctx)
	if err != nil {
		return nil, err
	}
	return &imageModel{
		modelID:  modelID,
		provider: a.options.name,
		client:   client,
	}, nil
}

// Model implements fantasy.ImageModel.
func (m *imageModel) Model() string {
	return m.modelID
}

// Provider implements fantasy.ImageModel.
func (m *imageModel) Provider() string {
	return m.provider
}

func modelName(id string) string {
	return id[strings.LastIndexByte(id, '/')+1:]
}

func (m *imageModel) isImagen() bool {
	return strings.HasPrefix(modelName(m.modelID), "imagen-")
}

// Generate implements fantasy.ImageModel.
func (m *imageModel) Generate(ctx context.Context, call fantasy.ImageCall) (*fantasy.ImageResponse, error) {
	if err := call.Validate(); err != nil {
		return nil, err
	}
	if call.Seed != nil && (*call.Seed < math.MinInt32 || *call.Seed > math.MaxInt32) {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "seed must fit in a signed 32-bit integer"}
	}
	if call.Prompt == "" {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "image prompt is empty"}
	}
	options, err := imageProviderOptions(call)
	if err != nil {
		return nil, err
	}
	if m.client.ClientConfig().Backend != genai.BackendVertexAI && (options.PersonGeneration != nil || options.OutputMIMEType != nil ||
		options.OutputCompressionQuality != nil || options.ProminentPeople != nil) {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "person_generation, output_mime_type, output_compression_quality and prominent_people are only supported on Vertex AI"}
	}
	if q := options.OutputCompressionQuality; q != nil && (*q < math.MinInt32 || *q > math.MaxInt32) {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "output_compression_quality must fit in a signed 32-bit integer"}
	}
	if options.ProminentPeople != nil {
		switch genai.ProminentPeople(*options.ProminentPeople) {
		case genai.ProminentPeopleAllowProminentPeople, genai.ProminentPeopleBlockProminentPeople:
		default:
			return nil, &fantasy.Error{Title: "invalid argument", Message: "prominent_people must be ALLOW_PROMINENT_PEOPLE or BLOCK_PROMINENT_PEOPLE"}
		}
	}
	ctx = withImageCallUA(ctx, call)

	if m.isImagen() {
		return m.generateWithImagen(ctx, call, options)
	}
	return m.generateWithGemini(ctx, call, options)
}

func (m *imageModel) Stream(ctx context.Context, call fantasy.ImageCall) (fantasy.ImageStreamResponse, error) {
	return fantasy.StreamGeneratedImages(ctx, m, call), nil
}

func imageProviderOptions(call fantasy.ImageCall) (*ImageProviderOptions, error) {
	v, ok := call.ProviderOptions[Name]
	if !ok {
		return &ImageProviderOptions{}, nil
	}
	options, ok := v.(*ImageProviderOptions)
	if !ok {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "google provider options should be *google.ImageProviderOptions"}
	}
	return cmp.Or(options, &ImageProviderOptions{}), nil
}

func unsupportedSettingWarning(setting, message string) fantasy.CallWarning {
	return fantasy.CallWarning{
		Type:    fantasy.CallWarningTypeUnsupportedSetting,
		Setting: setting,
		Message: message,
	}
}

func (m *imageModel) generateWithImagen(ctx context.Context, call fantasy.ImageCall, opts *ImageProviderOptions) (*fantasy.ImageResponse, error) {
	// NOTE: The genai SDK only implements GenerateImages for the Vertex backend.
	if m.client.ClientConfig().Backend != genai.BackendVertexAI {
		return nil, &fantasy.Error{Title: "unsupported model", Message: "imagen models need the Vertex AI backend (google.WithVertex); use a gemini image model with an API key"}
	}
	if len(call.Files) > 0 {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "this adapter does not support editing with Imagen models; use a Gemini image model"}
	}

	var warnings []fantasy.CallWarning
	if call.Size != "" {
		warnings = append(warnings, unsupportedSettingWarning("size", "use aspect_ratio and the image_size option instead"))
	}

	if opts.ProminentPeople != nil {
		warnings = append(warnings, unsupportedSettingWarning("prominent_people", "only supported by Gemini image models"))
	}

	// NOTE: The SDK defaults to four images when NumberOfImages is unset.
	config := &genai.GenerateImagesConfig{
		NumberOfImages:   1,
		AspectRatio:      call.AspectRatio,
		IncludeRAIReason: true,
	}
	if call.N != nil {
		if *call.N > 4 {
			return nil, &fantasy.Error{Title: "invalid argument", Message: "Imagen n must be between 1 and 4"}
		}
		config.NumberOfImages = int32(*call.N)
	}
	if call.Seed != nil {
		if *call.Seed < 0 {
			return nil, &fantasy.Error{Title: "invalid argument", Message: "Imagen seed must be non-negative"}
		}
		config.Seed = new(int32(*call.Seed))
		// NOTE: A seed needs both settings off, but genai omits false booleans.
		config.HTTPOptions = &genai.HTTPOptions{
			ExtraBody: map[string]any{"parameters": map[string]any{"addWatermark": false, "enhancePrompt": false}},
		}
	}
	if opts.ImageSize != nil {
		config.ImageSize = *opts.ImageSize
	}
	if opts.PersonGeneration != nil {
		value := strings.ToLower(*opts.PersonGeneration)
		if value == "allow_none" {
			value = "dont_allow"
		}
		config.PersonGeneration = genai.PersonGeneration(value)
	}
	if opts.OutputMIMEType != nil {
		config.OutputMIMEType = *opts.OutputMIMEType
	}
	if q := opts.OutputCompressionQuality; q != nil {
		if *q < 0 || *q > 100 {
			return nil, &fantasy.Error{Title: "invalid argument", Message: "Imagen output_compression_quality must be between 0 and 100"}
		}
		config.OutputCompressionQuality = new(int32(*q))
	}
	if opts.NegativePrompt != nil {
		config.NegativePrompt = *opts.NegativePrompt
	}
	if opts.GuidanceScale != nil {
		config.GuidanceScale = new(float32(*opts.GuidanceScale))
	}
	if opts.SafetyFilterLevel != nil {
		config.SafetyFilterLevel = genai.SafetyFilterLevel(*opts.SafetyFilterLevel)
	}

	ctx, errorResponse := captureErrorResponse(ctx)
	response, err := callGenAI(func() (*genai.GenerateImagesResponse, error) {
		return m.client.Models.GenerateImages(ctx, m.modelID, call.Prompt, config)
	})
	if err != nil {
		return nil, errorResponse.toProviderErr(err)
	}

	return imagenImageResponse(response, m.modelID, config.NumberOfImages, warnings)
}

func imagenImageResponse(response *genai.GenerateImagesResponse, modelID string, requested int32, warnings []fantasy.CallWarning) (*fantasy.ImageResponse, error) {
	if response == nil {
		return nil, &fantasy.Error{Title: "invalid response", Message: "missing Imagen response"}
	}
	var reasons []string
	images := make([]fantasy.FileContent, 0, len(response.GeneratedImages))
	for _, generated := range response.GeneratedImages {
		if generated == nil {
			return nil, &fantasy.Error{Title: "invalid response", Message: "null generated image"}
		}
		message := "an image contained no data"
		if img := generated.Image; img != nil && len(img.ImageBytes) > 0 {
			file, err := imageFile(img.ImageBytes, img.MIMEType)
			if err == nil {
				if generated.EnhancedPrompt != "" {
					file.ProviderMetadata = fantasy.ProviderMetadata{Name: &ImageFileMetadata{EnhancedPrompt: generated.EnhancedPrompt}}
				}
				images = append(images, file)
				continue
			}
			message = err.Error()
		}
		if generated.RAIFilteredReason != "" {
			message = "an image was filtered: " + generated.RAIFilteredReason
		}
		reasons = append(reasons, message)
		warnings = append(warnings, fantasy.CallWarning{Type: fantasy.CallWarningTypeOther, Message: message})
	}
	if len(images) == 0 {
		return nil, noImageError(reasons)
	}
	if len(response.GeneratedImages) < int(requested) {
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeOther,
			Message: fmt.Sprintf("requested %d images but received only %d results", requested, len(response.GeneratedImages)),
		})
	}

	return &fantasy.ImageResponse{Model: modelID, Images: images, Warnings: warnings}, nil
}

func noImageError(reasons []string) error {
	message := "the response contained no image data"
	if len(reasons) > 0 {
		message += ": " + strings.Join(reasons, "; ")
	}
	return &fantasy.Error{Title: "no image generated", Message: message}
}

func imageFile(data []byte, mediaType string) (fantasy.FileContent, error) {
	if mediaType == "" {
		mediaType = http.DetectContentType(data)
	}
	if !strings.HasPrefix(strings.ToLower(mediaType), "image/") {
		return fantasy.FileContent{}, fmt.Errorf("expected an image media type, got %q", mediaType)
	}
	return fantasy.FileContent{MediaType: mediaType, Data: data}, nil
}

func (m *imageModel) generateWithGemini(ctx context.Context, call fantasy.ImageCall, opts *ImageProviderOptions) (*fantasy.ImageResponse, error) {
	var warnings []fantasy.CallWarning
	if call.N != nil && *call.N > 1 {
		warnings = append(warnings, unsupportedSettingWarning("n", "gemini image models generate one image per call"))
	}
	if call.Size != "" {
		warnings = append(warnings, unsupportedSettingWarning("size", "use aspect_ratio and the image_size option instead"))
	}
	if call.Mask != nil {
		warnings = append(warnings, unsupportedSettingWarning("mask", ""))
	}
	for _, option := range []struct {
		setting string
		isSet   bool
	}{
		{"negative_prompt", opts.NegativePrompt != nil},
		{"guidance_scale", opts.GuidanceScale != nil},
		{"safety_filter_level", opts.SafetyFilterLevel != nil},
	} {
		if option.isSet {
			warnings = append(warnings, unsupportedSettingWarning(option.setting, "only supported by imagen models"))
		}
	}

	parts := make([]*genai.Part, 0, len(call.Files)+1)
	for i, ref := range call.Files {
		file, err := imageFile(ref.Data, ref.MediaType)
		if err != nil {
			return nil, &fantasy.Error{Title: "invalid argument", Message: fmt.Sprintf("file %d: %s", i, err)}
		}
		parts = append(parts, &genai.Part{InlineData: &genai.Blob{Data: file.Data, MIMEType: file.MediaType}})
	}
	parts = append(parts, &genai.Part{Text: call.Prompt})
	contents := []*genai.Content{{Role: genai.RoleUser, Parts: parts}}

	imageConfig := &genai.ImageConfig{AspectRatio: call.AspectRatio}
	if opts.ImageSize != nil {
		imageConfig.ImageSize = *opts.ImageSize
	}
	if opts.PersonGeneration != nil {
		value := strings.ToUpper(*opts.PersonGeneration)
		if value == "DONT_ALLOW" {
			value = "ALLOW_NONE"
		}
		imageConfig.PersonGeneration = value
	}
	if opts.OutputMIMEType != nil {
		imageConfig.OutputMIMEType = *opts.OutputMIMEType
	}
	if q := opts.OutputCompressionQuality; q != nil {
		imageConfig.OutputCompressionQuality = new(int32(*q))
	}
	if opts.ProminentPeople != nil {
		imageConfig.ProminentPeople = genai.ProminentPeople(*opts.ProminentPeople)
	}
	config := &genai.GenerateContentConfig{
		ResponseModalities: []string{string(genai.ModalityText), string(genai.ModalityImage)},
		ImageConfig:        imageConfig,
	}
	if call.Seed != nil {
		config.Seed = new(int32(*call.Seed))
	}

	ctx, errorResponse := captureErrorResponse(ctx)
	response, err := callGenAI(func() (*genai.GenerateContentResponse, error) {
		return m.client.Models.GenerateContent(ctx, m.modelID, contents, config)
	})
	if err != nil {
		return nil, errorResponse.toProviderErr(err)
	}

	if response == nil {
		return nil, &fantasy.Error{Title: "invalid response", Message: "missing Gemini image response"}
	}
	var images []fantasy.FileContent
	var text strings.Builder
	var reasons []string
	for _, candidate := range response.Candidates {
		// NOTE: The Developer API converter turns null into an empty candidate. A filtered candidate can lack content but has a finish reason.
		if candidate == nil || (candidate.Content == nil && candidate.FinishReason == "" && candidate.FinishMessage == "") {
			return nil, &fantasy.Error{Title: "invalid response", Message: "missing image candidate"}
		}
		if reason := strings.TrimSpace(string(candidate.FinishReason) + " " + candidate.FinishMessage); reason != "" {
			reasons = append(reasons, reason)
			switch candidate.FinishReason {
			case "", genai.FinishReasonStop, genai.FinishReasonUnspecified:
			default:
				warnings = append(warnings, fantasy.CallWarning{
					Type:            fantasy.CallWarningTypeOther,
					Message:         "image generation ended with " + reason,
					RawFinishReason: string(candidate.FinishReason),
				})
			}
		}
		if candidate.Content == nil {
			continue
		}
		for _, part := range candidate.Content.Parts {
			if part == nil {
				return nil, &fantasy.Error{Title: "invalid response", Message: "null image part"}
			}
			switch {
			case part.Thought:
				// NOTE: Thought parts can carry draft images that are not the result.
			case part.InlineData != nil && len(part.InlineData.Data) > 0:
				file, err := imageFile(part.InlineData.Data, part.InlineData.MIMEType)
				if err != nil {
					reasons = append(reasons, err.Error())
					warnings = append(warnings, fantasy.CallWarning{Type: fantasy.CallWarningTypeOther, Message: err.Error()})
					continue
				}
				images = append(images, file)
			case part.Text != "":
				text.WriteString(part.Text)
			}
		}
	}
	if len(images) == 0 {
		if feedback := response.PromptFeedback; feedback != nil {
			if reason := strings.TrimSpace(string(feedback.BlockReason) + " " + feedback.BlockReasonMessage); reason != "" {
				reasons = append(reasons, reason)
			}
		}
		if text.Len() > 0 {
			reasons = append(reasons, text.String())
		}
		return nil, noImageError(reasons)
	}

	imageResponse := &fantasy.ImageResponse{Model: cmp.Or(response.ModelVersion, m.modelID), Images: images, Warnings: warnings}
	if text.Len() > 0 {
		imageResponse.ProviderMetadata = fantasy.ProviderMetadata{Name: &ImageProviderMetadata{Text: text.String()}}
	}
	if response.UsageMetadata != nil {
		imageResponse.Usage = languageModel{providerOptions: options{backend: m.client.ClientConfig().Backend}}.mapUsage(response.UsageMetadata)
	}
	return imageResponse, nil
}
