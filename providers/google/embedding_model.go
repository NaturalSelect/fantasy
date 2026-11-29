package google

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"runtime"
	"slices"
	"strings"

	"charm.land/fantasy"
	"google.golang.org/genai"
)

type embeddingModel struct {
	modelID  string
	provider string
	client   *genai.Client
}

var _ fantasy.EmbeddingModelProvider = (*provider)(nil)

// EmbeddingModel implements fantasy.EmbeddingModelProvider. The Gemini API and
// Vertex AI backends are both supported, and the SDK routes each request by
// model ID. There is no default model.
//
// What a model accepts is decided by the service, not by this package.
// gemini-embedding-2 embeds text, images, audio, video and PDFs and produces
// one vector for all parts of an input.
// gemini-embedding-001 embeds text only and takes a task type.
//
// NOTE: On Vertex AI the SDK sends models whose final name segment contains
// neither "gemini" nor "maas" to :predict. It requires text in the first part
// of each input. The response warns about ignored later parts and ignored
// DocumentOCR and AudioTrackExtraction settings.
func (a *provider) EmbeddingModel(ctx context.Context, modelID string) (fantasy.EmbeddingModel, error) {
	if modelID == "" {
		return nil, invalidEmbeddingArgument("embedding model ID is empty")
	}
	if strings.HasPrefix(modelName(modelID), "multimodalembedding") {
		return nil, &fantasy.Error{Title: "unsupported", Message: "the SDK does not support the multimodalembedding request format; use gemini-embedding-2"}
	}
	client, err := a.newClient(ctx)
	if err != nil {
		return nil, err
	}
	return &embeddingModel{
		modelID:  modelID,
		provider: a.options.name,
		client:   client,
	}, nil
}

// Model implements fantasy.EmbeddingModel.
func (m *embeddingModel) Model() string {
	return m.modelID
}

// Provider implements fantasy.EmbeddingModel.
func (m *embeddingModel) Provider() string {
	return m.provider
}

// Embed implements fantasy.EmbeddingModel. All inputs go out in one request,
// which is neither split nor retried, and the vectors are returned as the
// service made them, without normalizing shortened ones.
func (m *embeddingModel) Embed(ctx context.Context, call fantasy.EmbeddingCall) (*fantasy.EmbeddingResponse, error) {
	if err := call.Validate(); err != nil {
		return nil, err
	}
	options, err := embeddingProviderOptions(call)
	if err != nil {
		return nil, err
	}
	// NOTE: The SDK would fail these on the Gemini API backend with a plain
	// error, which would not look like an invalid argument.
	backend := m.client.ClientConfig().Backend
	if backend != genai.BackendVertexAI {
		if options.AutoTruncate != nil {
			return nil, invalidEmbeddingArgument("the auto_truncate option needs the Vertex AI backend (google.WithVertex)")
		}
		if options.DocumentOCR != nil {
			return nil, invalidEmbeddingArgument("the document_ocr option needs the Vertex AI backend (google.WithVertex)")
		}
		if options.AudioTrackExtraction != nil {
			return nil, invalidEmbeddingArgument("the audio_track_extraction option needs the Vertex AI backend (google.WithVertex)")
		}
	}
	if call.Dimensions != nil && *call.Dimensions > math.MaxInt32 {
		return nil, invalidEmbeddingArgument("dimensions must be at most %d, got %d", math.MaxInt32, *call.Dimensions)
	}
	contents, err := embeddingContents(call.Inputs)
	if err != nil {
		return nil, err
	}

	if backend == genai.BackendVertexAI && strings.Contains(modelName(m.modelID), "maas") && len(contents) > 1 {
		return nil, invalidEmbeddingArgument("Vertex MaaS embedding models accept only one input per request")
	}
	predict := usesVertexPredict(backend, m.modelID)
	if predict {
		for i, content := range contents {
			if content.Parts[0].Text == "" {
				return nil, invalidEmbeddingArgument("input %d: the Vertex :predict route requires text in the first part", i)
			}
		}
	}

	config := &genai.EmbedContentConfig{
		DocumentOcr:          options.DocumentOCR,
		AudioTrackExtraction: options.AudioTrackExtraction,
	}
	if options.AutoTruncate != nil {
		if *options.AutoTruncate {
			config.AutoTruncate = true
		} else {
			config.HTTPOptions = &genai.HTTPOptions{ExtrasRequestProvider: disableEmbeddingAutoTruncate}
		}
	}
	if options.TaskType != nil {
		config.TaskType = *options.TaskType
	}
	if options.Title != nil {
		config.Title = *options.Title
	}
	if call.Dimensions != nil {
		config.OutputDimensionality = new(int32(*call.Dimensions))
	}

	// NOTE: The SDK sends the request once because the client has no retry
	// options, so retrying is left to the caller.
	ctx, errorResponse := captureErrorResponse(withEmbeddingCallUA(ctx, call))
	response, err := callGenAI(func() (*genai.EmbedContentResponse, error) {
		return m.client.Models.EmbedContent(ctx, m.modelID, contents, config)
	})
	if err != nil {
		return nil, errorResponse.toProviderErr(err)
	}

	result, err := m.toEmbeddingResponse(response, len(contents))
	if err != nil {
		return nil, err
	}
	if dims := call.Dimensions; dims != nil && int64(len(result.Embeddings[0])) != *dims {
		result.Warnings = append(result.Warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeOther,
			Message: fmt.Sprintf("requested %d dimensions, received %d", *dims, len(result.Embeddings[0])),
		})
	}
	if predict {
		if options.DocumentOCR != nil {
			result.Warnings = append(result.Warnings, unsupportedSettingWarning("document_ocr", "ignored by the Vertex :predict route"))
		}
		if options.AudioTrackExtraction != nil {
			result.Warnings = append(result.Warnings, unsupportedSettingWarning("audio_track_extraction", "ignored by the Vertex :predict route"))
		}
		for i, input := range call.Inputs {
			if len(input.Parts) > 1 {
				result.Warnings = append(result.Warnings, fantasy.CallWarning{
					Type:    fantasy.CallWarningTypeOther,
					Message: fmt.Sprintf("input %d: the Vertex :predict route ignored all parts after the first", i),
				})
			}
		}
	}
	for _, input := range call.Inputs {
		if slices.ContainsFunc(input.Parts, func(part fantasy.MessagePart) bool {
			opts, _ := part.Options()[Name].(*ProviderFileOptions)
			return opts != nil
		}) {
			result.Warnings = append(result.Warnings, unsupportedSettingWarning("file_options", "embedding models do not read file options"))
			break
		}
	}
	return result, nil
}

// NOTE: genai uses unchecked type assertions on response JSON fields.
func callGenAI[T any](call func() (*T, error)) (response *T, err error) {
	defer func() {
		if p := recover(); p != nil {
			cause, ok := p.(*runtime.TypeAssertionError)
			if !ok {
				panic(p)
			}
			err = &fantasy.Error{Title: "invalid response", Message: "unexpected type in Google response: " + cause.Error(), Cause: cause}
		}
	}()
	return call()
}

// NOTE: genai omits false; recheck these internal body shapes when upgrading genai.
func disableEmbeddingAutoTruncate(body map[string]any) map[string]any {
	set := func(request map[string]any, key string) {
		config, _ := request[key].(map[string]any)
		if config == nil {
			config = make(map[string]any)
			request[key] = config
		}
		config["autoTruncate"] = false
	}
	if requests, ok := body["requests"].([]map[string]any); ok {
		for _, request := range requests {
			set(request, "embedContentConfig")
		}
	} else if body["instances"] != nil {
		set(body, "parameters")
	} else {
		set(body, "embedContentConfig")
	}
	return body
}

func usesVertexPredict(backend genai.Backend, id string) bool {
	// NOTE: Match genai's tIsVertexEmbedContentModel, including case sensitivity.
	name := modelName(id)
	return backend == genai.BackendVertexAI && !strings.Contains(name, "gemini") && !strings.Contains(name, "maas")
}

func embeddingProviderOptions(call fantasy.EmbeddingCall) (*EmbeddingProviderOptions, error) {
	v, ok := call.ProviderOptions[Name]
	if !ok {
		return &EmbeddingProviderOptions{}, nil
	}
	options, ok := v.(*EmbeddingProviderOptions)
	if !ok {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "google provider options should be *google.EmbeddingProviderOptions"}
	}
	return cmp.Or(options, &EmbeddingProviderOptions{}), nil
}

// embeddingContents turns every input into one content, so the service returns
// one vector per input. The role is left empty, as embeddings have no turns.
func embeddingContents(inputs []fantasy.EmbeddingInput) ([]*genai.Content, error) {
	contents := make([]*genai.Content, len(inputs))
	for i, input := range inputs {
		parts := make([]*genai.Part, len(input.Parts))
		for j, part := range input.Parts {
			if text, ok := fantasy.AsMessagePart[fantasy.TextPart](part); ok {
				parts[j] = &genai.Part{Text: text.Text}
				continue
			}
			var mediaType string
			if file, ok := fantasy.AsMessagePart[fantasy.FilePart](part); ok {
				mediaType = file.MediaType
				parts[j] = &genai.Part{InlineData: &genai.Blob{Data: file.Data, MIMEType: mediaType}}
			} else if u, ok := fantasy.AsMessagePart[fantasy.FileURLPart](part); ok {
				mediaType = u.MediaType
				parts[j] = &genai.Part{FileData: &genai.FileData{FileURI: u.URL, MIMEType: mediaType}}
			} else {
				return nil, invalidEmbeddingArgument("input %d part %d: unsupported part type, use text or files", i, j)
			}
			// NOTE: The service decides which of these modalities a particular model accepts.
			if !isEmbeddingMediaType(mediaType) {
				return nil, invalidEmbeddingArgument("input %d part %d: media type %q is not supported, use image/*, audio/*, video/* or application/pdf", i, j, mediaType)
			}
		}
		contents[i] = &genai.Content{Parts: parts}
	}
	return contents, nil
}

func isEmbeddingMediaType(mediaType string) bool {
	mediaType = strings.ToLower(mediaType)
	return strings.HasPrefix(mediaType, "image/") ||
		strings.HasPrefix(mediaType, "audio/") ||
		strings.HasPrefix(mediaType, "video/") ||
		mediaType == "application/pdf"
}

func (m *embeddingModel) toEmbeddingResponse(response *genai.EmbedContentResponse, inputs int) (*fantasy.EmbeddingResponse, error) {
	if len(response.Embeddings) != inputs {
		return nil, invalidEmbeddingResponse("expected %d embeddings, got %d", inputs, len(response.Embeddings))
	}

	embeddings := make([][]float32, inputs)
	var warnings []fantasy.CallWarning
	var metadata EmbeddingProviderMetadata
	var statisticsTokens int64
	completeStatistics := true
	for i, embedding := range response.Embeddings {
		if embedding == nil {
			return nil, invalidEmbeddingResponse("embedding %d is missing", i)
		}
		if len(embedding.Values) == 0 {
			return nil, invalidEmbeddingResponse("embedding %d is empty", i)
		}
		if i > 0 && len(embedding.Values) != len(embeddings[0]) {
			return nil, invalidEmbeddingResponse("embedding %d has width %d, expected %d", i, len(embedding.Values), len(embeddings[0]))
		}
		embeddings[i] = embedding.Values
		stats := embedding.Statistics
		if stats == nil {
			completeStatistics = false
			continue
		}
		if metadata.Inputs == nil {
			metadata.Inputs = make([]EmbeddingInputStatistics, inputs)
		}
		input := &metadata.Inputs[i]
		for _, detail := range stats.TokensDetails {
			if detail == nil {
				continue
			}
			if input.Modalities == nil {
				input.Modalities = make(map[string]int64)
			}
			input.Modalities[string(detail.Modality)] += int64(detail.TokenCount)
		}
		if stats.TokenCount > 0 {
			input.TokenCount = new(int64(stats.TokenCount))
			statisticsTokens += *input.TokenCount
		} else {
			completeStatistics = false
		}
		if stats.Truncated {
			input.Truncated = true
			warnings = append(warnings, fantasy.CallWarning{Type: fantasy.CallWarningTypeOther, Message: fmt.Sprintf("input %d was truncated by the service", i)})
		}
	}

	var usage fantasy.Usage
	if metadata := response.UsageMetadata; metadata != nil {
		usage = fantasy.Usage{
			InputTokens: int64(metadata.PromptTokenCount),
			TotalTokens: int64(cmp.Or(metadata.TotalTokenCount, metadata.PromptTokenCount)),
		}
	} else if completeStatistics {
		// NOTE: Vertex :predict reports per-input counts, not a batch total.
		usage = fantasy.Usage{InputTokens: statisticsTokens, TotalTokens: statisticsTokens}
	}

	if response.Metadata != nil {
		metadata.BillableCharacterCount = new(int64(response.Metadata.BillableCharacterCount))
	}
	var providerMetadata fantasy.ProviderMetadata
	if metadata.BillableCharacterCount != nil || metadata.Inputs != nil {
		providerMetadata = fantasy.ProviderMetadata{Name: &metadata}
	}
	return &fantasy.EmbeddingResponse{
		Embeddings:       embeddings,
		ProviderMetadata: providerMetadata,
		// NOTE: The response carries no model, so this is the requested one.
		Model:    m.modelID,
		Usage:    usage,
		Warnings: warnings,
	}, nil
}

func invalidEmbeddingArgument(format string, args ...any) error {
	return &fantasy.Error{Title: "invalid argument", Message: fmt.Sprintf(format, args...)}
}

func invalidEmbeddingResponse(format string, args ...any) error {
	return &fantasy.Error{Title: "invalid response", Message: fmt.Sprintf(format, args...)}
}
