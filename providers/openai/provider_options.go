// Package openai provides an implementation of the fantasy AI SDK for OpenAI's language models.
package openai

import (
	"encoding/json"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/packages/respjson"
)

// ReasoningEffort represents the reasoning effort level for OpenAI models.
type ReasoningEffort string

const (
	// ReasoningEffortNone represents ReasoningEffortNone reasoning effort.
	ReasoningEffortNone ReasoningEffort = "none"
	// ReasoningEffortMinimal represents minimal reasoning effort.
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	// ReasoningEffortLow represents low reasoning effort.
	ReasoningEffortLow ReasoningEffort = "low"
	// ReasoningEffortMedium represents medium reasoning effort.
	ReasoningEffortMedium ReasoningEffort = "medium"
	// ReasoningEffortHigh represents high reasoning effort.
	ReasoningEffortHigh ReasoningEffort = "high"
	// ReasoningEffortXHigh represents extra-high reasoning effort.
	ReasoningEffortXHigh ReasoningEffort = "xhigh"
	// ReasoningEffortMax represents maximum reasoning effort.
	ReasoningEffortMax ReasoningEffort = "max"
)

// Global type identifiers for OpenAI-specific provider data.
const (
	TypeProviderOptions     = Name + ".options"
	TypeProviderFileOptions = Name + ".file_options"
	TypeProviderMetadata    = Name + ".metadata"

	TypeProviderImageOptions      = Name + ".image_options"
	TypeProviderImageMetadata     = Name + ".image_metadata"
	TypeProviderImageFileMetadata = Name + ".image_file_metadata"

	TypeProviderEmbeddingOptions = Name + ".embedding_options"
)

// Register OpenAI provider-specific types with the global registry.
func init() {
	fantasy.RegisterProviderType(TypeProviderOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ProviderOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderFileOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ProviderFileOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ProviderMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderImageOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ImageProviderOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderImageMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ImageProviderMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderImageFileMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ImageFileMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderEmbeddingOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v EmbeddingProviderOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
}

// ProviderMetadata represents additional metadata from OpenAI provider.
type ProviderMetadata struct {
	Logprobs                 []openai.ChatCompletionTokenLogprob `json:"logprobs"`
	AcceptedPredictionTokens int64                               `json:"accepted_prediction_tokens"`
	RejectedPredictionTokens int64                               `json:"rejected_prediction_tokens"`
	// ExtraFields captures non-standard fields from the usage object.
	// Keys are field names, values are raw JSON.
	ExtraFields map[string]json.RawMessage `json:"extra_fields,omitempty"`
}

// ExtraField parses an extra usage field into the provided target.
// Returns false if the field is not present or cannot be parsed.
func (m *ProviderMetadata) ExtraField(key string, target any) bool {
	if m == nil || m.ExtraFields == nil {
		return false
	}
	raw, ok := m.ExtraFields[key]
	if !ok {
		return false
	}
	return json.Unmarshal(raw, target) == nil
}

// ExtractExtraFields reads non-standard fields from the SDK's
// ExtraFields map and returns them as a map of raw JSON values.
func ExtractExtraFields(extraFields map[string]respjson.Field) map[string]json.RawMessage {
	if len(extraFields) == 0 {
		return nil
	}
	ext := make(map[string]json.RawMessage, len(extraFields))
	for k, f := range extraFields {
		if raw := f.Raw(); raw != "" && raw != "null" {
			ext[k] = json.RawMessage(raw)
		}
	}
	if len(ext) == 0 {
		return nil
	}
	return ext
}

// Options implements the ProviderOptions interface.
func (*ProviderMetadata) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ProviderMetadata.
func (m ProviderMetadata) MarshalJSON() ([]byte, error) {
	type plain ProviderMetadata
	return fantasy.MarshalProviderType(TypeProviderMetadata, plain(m))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ProviderMetadata.
func (m *ProviderMetadata) UnmarshalJSON(data []byte) error {
	type plain ProviderMetadata
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*m = ProviderMetadata(p)
	return nil
}

// ProviderOptions represents additional options for OpenAI provider.
type ProviderOptions struct {
	LogitBias           map[string]int64 `json:"logit_bias"`
	LogProbs            *bool            `json:"log_probs"`
	TopLogProbs         *int64           `json:"top_log_probs"`
	ParallelToolCalls   *bool            `json:"parallel_tool_calls"`
	User                *string          `json:"user"`
	ReasoningEffort     *ReasoningEffort `json:"reasoning_effort"`
	MaxCompletionTokens *int64           `json:"max_completion_tokens"`
	TextVerbosity       *string          `json:"text_verbosity"`
	Prediction          map[string]any   `json:"prediction"`
	Store               *bool            `json:"store"`
	Metadata            map[string]any   `json:"metadata"`
	PromptCacheKey      *string          `json:"prompt_cache_key"`
	SafetyIdentifier    *string          `json:"safety_identifier"`
	ServiceTier         *string          `json:"service_tier"`
	StructuredOutputs   *bool            `json:"structured_outputs"`
}

// Options implements the ProviderOptions interface.
func (*ProviderOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ProviderOptions.
func (o ProviderOptions) MarshalJSON() ([]byte, error) {
	type plain ProviderOptions
	return fantasy.MarshalProviderType(TypeProviderOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ProviderOptions.
func (o *ProviderOptions) UnmarshalJSON(data []byte) error {
	type plain ProviderOptions
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*o = ProviderOptions(p)
	return nil
}

// ProviderFileOptions represents file options for OpenAI provider.
type ProviderFileOptions struct {
	ImageDetail string `json:"image_detail"`
}

// Options implements the ProviderOptions interface.
func (*ProviderFileOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ProviderFileOptions.
func (o ProviderFileOptions) MarshalJSON() ([]byte, error) {
	type plain ProviderFileOptions
	return fantasy.MarshalProviderType(TypeProviderFileOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ProviderFileOptions.
func (o *ProviderFileOptions) UnmarshalJSON(data []byte) error {
	type plain ProviderFileOptions
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*o = ProviderFileOptions(p)
	return nil
}

// ImageProviderOptions represents additional options for OpenAI image generation.
type ImageProviderOptions struct {
	Quality           *string `json:"quality"`
	Background        *string `json:"background"`
	OutputFormat      *string `json:"output_format"`
	OutputCompression *int64  `json:"output_compression"`
	Moderation        *string `json:"moderation"`
	// NOTE: input fidelity ("high" or "low") applies only to edits; gpt-image-2 ignores it.
	InputFidelity *string `json:"input_fidelity,omitempty"`
	// NOTE: style only applies when generating without reference images.
	Style *string `json:"style"`
	User  *string `json:"user"`
	// NOTE: partial images (0-3) is the number of previews a GPT image model streams before the final image.
	PartialImages *int64 `json:"partial_images,omitempty"`
}

// Options implements the ProviderOptions interface.
func (*ImageProviderOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ImageProviderOptions.
func (o ImageProviderOptions) MarshalJSON() ([]byte, error) {
	type plain ImageProviderOptions
	return fantasy.MarshalProviderType(TypeProviderImageOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ImageProviderOptions.
func (o *ImageProviderOptions) UnmarshalJSON(data []byte) error {
	type plain ImageProviderOptions
	return unmarshalImageProviderData(data, (*plain)(o))
}

func unmarshalImageProviderData[T any](data []byte, target *T) error {
	// NOTE: the registry passes the inner payload; standalone JSON includes the envelope.
	var envelope struct {
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(data, &envelope); err != nil {
		return err
	}
	if envelope.Data != nil {
		data = envelope.Data
	}
	var p T
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*target = p
	return nil
}

// NewImageProviderOptions creates new image generation options for OpenAI.
func NewImageProviderOptions(opts *ImageProviderOptions) fantasy.ProviderOptions {
	if opts == nil {
		return fantasy.ProviderOptions{}
	}
	return fantasy.ProviderOptions{
		Name: opts,
	}
}

// NOTE: ImageProviderMetadata is set on ImageResponse.ProviderMetadata["openai"].
type ImageProviderMetadata struct {
	Created           int64  `json:"created,omitempty"`
	Background        string `json:"background,omitempty"`
	OutputFormat      string `json:"output_format,omitempty"`
	Quality           string `json:"quality,omitempty"`
	Size              string `json:"size,omitempty"`
	InputImageTokens  *int64 `json:"input_image_tokens,omitempty"`
	InputTextTokens   *int64 `json:"input_text_tokens,omitempty"`
	OutputImageTokens *int64 `json:"output_image_tokens,omitempty"`
	OutputTextTokens  *int64 `json:"output_text_tokens,omitempty"`
}

func (*ImageProviderMetadata) Options() {}

func (m ImageProviderMetadata) MarshalJSON() ([]byte, error) {
	type plain ImageProviderMetadata
	return fantasy.MarshalProviderType(TypeProviderImageMetadata, plain(m))
}

func (m *ImageProviderMetadata) UnmarshalJSON(data []byte) error {
	type plain ImageProviderMetadata
	return unmarshalImageProviderData(data, (*plain)(m))
}

// NOTE: ImageFileMetadata is set on each generated image's ProviderMetadata["openai"].
type ImageFileMetadata struct {
	RevisedPrompt string `json:"revised_prompt,omitempty"`
}

func (*ImageFileMetadata) Options() {}

func (m ImageFileMetadata) MarshalJSON() ([]byte, error) {
	type plain ImageFileMetadata
	return fantasy.MarshalProviderType(TypeProviderImageFileMetadata, plain(m))
}

func (m *ImageFileMetadata) UnmarshalJSON(data []byte) error {
	type plain ImageFileMetadata
	return unmarshalImageProviderData(data, (*plain)(m))
}

// EmbeddingProviderOptions represents additional options for OpenAI embeddings.
type EmbeddingProviderOptions struct {
	User *string `json:"user"`
}

// Options implements the ProviderOptions interface.
func (*EmbeddingProviderOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for EmbeddingProviderOptions.
func (o EmbeddingProviderOptions) MarshalJSON() ([]byte, error) {
	type plain EmbeddingProviderOptions
	return fantasy.MarshalProviderType(TypeProviderEmbeddingOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for EmbeddingProviderOptions.
func (o *EmbeddingProviderOptions) UnmarshalJSON(data []byte) error {
	type plain EmbeddingProviderOptions
	// NOTE: the registry passes the inner payload; standalone JSON includes the envelope.
	var p struct {
		plain
		Data *plain `json:"data"`
	}
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	if p.Data != nil {
		p.plain = *p.Data
	}
	*o = EmbeddingProviderOptions(p.plain)
	return nil
}

// NewEmbeddingProviderOptions creates new embedding options for OpenAI.
func NewEmbeddingProviderOptions(opts *EmbeddingProviderOptions) fantasy.ProviderOptions {
	if opts == nil {
		return fantasy.ProviderOptions{}
	}
	return fantasy.ProviderOptions{
		Name: opts,
	}
}

// ReasoningEffortOption creates a pointer to a ReasoningEffort value.
//
//go:fix inline
func ReasoningEffortOption(e ReasoningEffort) *ReasoningEffort {
	return new(e)
}

// NewProviderOptions creates new provider options for OpenAI.
func NewProviderOptions(opts *ProviderOptions) fantasy.ProviderOptions {
	return fantasy.ProviderOptions{
		Name: opts,
	}
}

// NewProviderFileOptions creates new file options for OpenAI.
func NewProviderFileOptions(opts *ProviderFileOptions) fantasy.ProviderOptions {
	return fantasy.ProviderOptions{
		Name: opts,
	}
}

// ParseOptions parses provider options from a map.
func ParseOptions(data map[string]any) (*ProviderOptions, error) {
	var options ProviderOptions
	if err := fantasy.ParseOptions(data, &options); err != nil {
		return nil, err
	}
	return &options, nil
}
