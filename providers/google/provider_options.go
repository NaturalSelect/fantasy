// Package google provides an implementation of the fantasy AI SDK for Google's language models.
package google

import (
	"encoding/json"
	"time"

	"charm.land/fantasy"
)

// Global type identifiers for Google-specific provider data.
const (
	TypeProviderOptions          = Name + ".options"
	TypeProviderImageOptions     = Name + ".image_options"
	TypeImageMetadata            = Name + ".image_metadata"
	TypeImageFileMetadata        = Name + ".image_file_metadata"
	TypeProviderFileOptions      = Name + ".file_options"
	TypeProviderEmbeddingOptions = Name + ".embedding_options"
	TypeEmbeddingMetadata        = Name + ".embedding_metadata"
	TypeReasoningMetadata        = Name + ".reasoning_metadata"
)

// Register Google provider-specific types with the global registry.
func init() {
	fantasy.RegisterProviderType(TypeProviderOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ProviderOptions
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
	fantasy.RegisterProviderType(TypeImageMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ImageProviderMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeImageFileMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ImageFileMetadata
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
	fantasy.RegisterProviderType(TypeProviderEmbeddingOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v EmbeddingProviderOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeEmbeddingMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v EmbeddingProviderMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeReasoningMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ReasoningMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
}

// ThinkingLevel controls the amount of thinking a model does.
// Use this for Gemini 3+ models instead of ThinkingBudget.
// Mutually exclusive with ThinkingBudget.
type ThinkingLevel = string

// Predefined thinking levels for the Google provider.
const (
	ThinkingLevelLow     ThinkingLevel = "LOW"
	ThinkingLevelMedium  ThinkingLevel = "MEDIUM"
	ThinkingLevelHigh    ThinkingLevel = "HIGH"
	ThinkingLevelMinimal ThinkingLevel = "MINIMAL"
)

// ThinkingConfig represents thinking configuration for the Google provider.
type ThinkingConfig struct {
	ThinkingBudget  *int64  `json:"thinking_budget,omitempty"`
	IncludeThoughts *bool   `json:"include_thoughts,omitempty"`
	ThinkingLevel   *string `json:"thinking_level,omitempty"`
}

// ReasoningMetadata represents reasoning metadata for the Google provider.
type ReasoningMetadata struct {
	// Signature is the thought signature, encoded as standard base64.
	Signature string `json:"signature"`
	ToolID    string `json:"tool_id"`
}

// Options implements the ProviderOptionsData interface for ReasoningMetadata.
func (m *ReasoningMetadata) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ReasoningMetadata.
func (m ReasoningMetadata) MarshalJSON() ([]byte, error) {
	type plain ReasoningMetadata
	return fantasy.MarshalProviderType(TypeReasoningMetadata, plain(m))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ReasoningMetadata.
func (m *ReasoningMetadata) UnmarshalJSON(data []byte) error {
	type plain ReasoningMetadata
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*m = ReasoningMetadata(p)
	return nil
}

// SafetySetting represents safety settings for the Google provider.
type SafetySetting struct {
	// 'HARM_CATEGORY_UNSPECIFIED',
	// 'HARM_CATEGORY_HATE_SPEECH',
	// 'HARM_CATEGORY_DANGEROUS_CONTENT',
	// 'HARM_CATEGORY_HARASSMENT',
	// 'HARM_CATEGORY_SEXUALLY_EXPLICIT',
	// 'HARM_CATEGORY_CIVIC_INTEGRITY',
	Category string `json:"category"`

	// 'HARM_BLOCK_THRESHOLD_UNSPECIFIED',
	// 'BLOCK_LOW_AND_ABOVE',
	// 'BLOCK_MEDIUM_AND_ABOVE',
	// 'BLOCK_ONLY_HIGH',
	// 'BLOCK_NONE',
	// 'OFF',
	Threshold string `json:"threshold"`
}

// ProviderOptions represents additional options for the Google provider.
type ProviderOptions struct {
	ThinkingConfig *ThinkingConfig `json:"thinking_config"`

	// Optional.
	// The name of the cached content used as context to serve the prediction.
	// Format: cachedContents/{cachedContent}
	CachedContent string `json:"cached_content"`

	// Optional. A list of unique safety settings for blocking unsafe content.
	SafetySettings []SafetySetting `json:"safety_settings"`
	// 'HARM_BLOCK_THRESHOLD_UNSPECIFIED',
	// 'BLOCK_LOW_AND_ABOVE',
	// 'BLOCK_MEDIUM_AND_ABOVE',
	// 'BLOCK_ONLY_HIGH',
	// 'BLOCK_NONE',
	// 'OFF',
	Threshold string `json:"threshold"`
}

// Options implements the ProviderOptionsData interface for ProviderOptions.
func (o *ProviderOptions) Options() {}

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

// ImageProviderOptions represents additional options for Google image generation.
// Fields marked Imagen only are ignored, with a warning, by Gemini image models.
type ImageProviderOptions struct {
	// ImageSize is the output resolution, e.g. "1K" or "2K".
	ImageSize *string `json:"image_size"`
	// NOTE: Person generation is configurable only on Vertex AI.
	PersonGeneration *string `json:"person_generation"`
	// NOTE: Only Vertex AI accepts an output MIME type.
	OutputMIMEType *string `json:"output_mime_type"`
	// NOTE: Only Vertex AI supports compression quality, and only for JPEG output.
	OutputCompressionQuality *int64 `json:"output_compression_quality,omitempty"`
	// NOTE: Only Vertex Gemini image models accept ALLOW_PROMINENT_PEOPLE or BLOCK_PROMINENT_PEOPLE.
	ProminentPeople *string `json:"prominent_people,omitempty"`

	// Imagen only.
	NegativePrompt    *string  `json:"negative_prompt"`
	GuidanceScale     *float64 `json:"guidance_scale"`
	SafetyFilterLevel *string  `json:"safety_filter_level"`
}

// Options implements the ProviderOptionsData interface for ImageProviderOptions.
func (o *ImageProviderOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ImageProviderOptions.
func (o ImageProviderOptions) MarshalJSON() ([]byte, error) {
	type plain ImageProviderOptions
	return fantasy.MarshalProviderType(TypeProviderImageOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ImageProviderOptions.
func (o *ImageProviderOptions) UnmarshalJSON(data []byte) error {
	type plain ImageProviderOptions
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
	*o = ImageProviderOptions(p.plain)
	return nil
}

// NOTE: A nil pointer must not become a non-nil options interface in the map.
func NewImageProviderOptions(opts *ImageProviderOptions) fantasy.ProviderOptions {
	if opts == nil {
		return fantasy.ProviderOptions{}
	}
	return fantasy.ProviderOptions{Name: opts}
}

type ImageProviderMetadata struct {
	Text string `json:"text,omitempty"`
}

func (m *ImageProviderMetadata) Options() {}

func (m ImageProviderMetadata) MarshalJSON() ([]byte, error) {
	type plain ImageProviderMetadata
	return fantasy.MarshalProviderType(TypeImageMetadata, plain(m))
}

func (m *ImageProviderMetadata) UnmarshalJSON(data []byte) error {
	type plain ImageProviderMetadata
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
	*m = ImageProviderMetadata(p.plain)
	return nil
}

type ImageFileMetadata struct {
	EnhancedPrompt string `json:"enhanced_prompt,omitempty"`
}

func (m *ImageFileMetadata) Options() {}

func (m ImageFileMetadata) MarshalJSON() ([]byte, error) {
	type plain ImageFileMetadata
	return fantasy.MarshalProviderType(TypeImageFileMetadata, plain(m))
}

func (m *ImageFileMetadata) UnmarshalJSON(data []byte) error {
	type plain ImageFileMetadata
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
	*m = ImageFileMetadata(p.plain)
	return nil
}

// ProviderFileOptions tune how a Gemini decision model reads one file part.
type ProviderFileOptions struct {
	Resolution *string `json:"resolution,omitempty"` // NOTE: low, medium, high or ultra_high for images, video and documents.
	// NOTE: The Decisions API takes audio and video offsets as seconds, e.g. "10.5s".
	StartOffset *time.Duration `json:"start_offset,omitempty"`
	EndOffset   *time.Duration `json:"end_offset,omitempty"`
	FPS         *float64       `json:"fps,omitempty"` // NOTE: Video only.
	// NOTE: Document pages are 1-indexed and both endpoints are inclusive.
	StartPage    *int    `json:"start_page,omitempty"`
	EndPage      *int    `json:"end_page,omitempty"`
	SheetIndex   *int    `json:"sheet_index,omitempty"`   // NOTE: Sheets are 1-indexed in workbook order.
	VisibleCells *string `json:"visible_cells,omitempty"` // NOTE: Spreadsheet range in A1 notation.
}

func (o *ProviderFileOptions) Options() {}

func (o ProviderFileOptions) MarshalJSON() ([]byte, error) {
	type plain ProviderFileOptions
	return fantasy.MarshalProviderType(TypeProviderFileOptions, plain(o))
}

func (o *ProviderFileOptions) UnmarshalJSON(data []byte) error {
	type plain ProviderFileOptions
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
	*o = ProviderFileOptions(p.plain)
	return nil
}

func NewProviderFileOptions(o *ProviderFileOptions) fantasy.ProviderOptions {
	if o == nil {
		return fantasy.ProviderOptions{}
	}
	return fantasy.ProviderOptions{Name: o}
}

// Task types for EmbeddingProviderOptions.TaskType.
const (
	TaskTypeRetrievalQuery     = "RETRIEVAL_QUERY"
	TaskTypeRetrievalDocument  = "RETRIEVAL_DOCUMENT"
	TaskTypeSemanticSimilarity = "SEMANTIC_SIMILARITY"
	TaskTypeClassification     = "CLASSIFICATION"
	TaskTypeClustering         = "CLUSTERING"
	TaskTypeQuestionAnswering  = "QUESTION_ANSWERING"
	TaskTypeFactVerification   = "FACT_VERIFICATION"
	TaskTypeCodeRetrievalQuery = "CODE_RETRIEVAL_QUERY"
)

// EmbeddingProviderOptions represents additional options for Google embeddings.
// NOTE: The Vertex :predict route ignores DocumentOCR and AudioTrackExtraction;
// the response includes a warning for each of these options when set.
type EmbeddingProviderOptions struct {
	// NOTE: TaskType and Title are forwarded as is; the service may ignore or
	// reject them for models that do not support them.
	TaskType *string `json:"task_type"`
	// Title describes the text. It only has an effect with the
	// RETRIEVAL_DOCUMENT task type.
	Title *string `json:"title"`

	// DocumentOCR reads the text of document inputs. Vertex only: the Gemini API
	// backend rejects it before the request is sent.
	DocumentOCR *bool `json:"document_ocr"`
	// AudioTrackExtraction embeds the audio track of video inputs. Vertex only:
	// the Gemini API backend rejects it before the request is sent.
	AudioTrackExtraction *bool `json:"audio_track_extraction"`
	// NOTE: Vertex only; when unset the service default applies.
	AutoTruncate *bool `json:"auto_truncate,omitempty"`
}

// Options implements the ProviderOptionsData interface for EmbeddingProviderOptions.
func (o *EmbeddingProviderOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for EmbeddingProviderOptions.
func (o EmbeddingProviderOptions) MarshalJSON() ([]byte, error) {
	type plain EmbeddingProviderOptions
	return fantasy.MarshalProviderType(TypeProviderEmbeddingOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for EmbeddingProviderOptions.
func (o *EmbeddingProviderOptions) UnmarshalJSON(data []byte) error {
	type plain EmbeddingProviderOptions
	// NOTE: The registry passes the inner payload, while json.Marshal emits the envelope.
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

// NewEmbeddingProviderOptions creates new embedding options for Google.
func NewEmbeddingProviderOptions(opts *EmbeddingProviderOptions) fantasy.ProviderOptions {
	if opts == nil {
		return fantasy.ProviderOptions{}
	}
	return fantasy.ProviderOptions{Name: opts}
}

type EmbeddingProviderMetadata struct {
	BillableCharacterCount *int64                     `json:"billable_character_count,omitempty"`
	Inputs                 []EmbeddingInputStatistics `json:"inputs,omitempty"`
}

type EmbeddingInputStatistics struct {
	TokenCount *int64           `json:"token_count,omitempty"` // NOTE: Nil when the service did not report a count.
	Truncated  bool             `json:"truncated"`
	Modalities map[string]int64 `json:"modalities,omitempty"`
}

func (m *EmbeddingProviderMetadata) Options() {}

func (m EmbeddingProviderMetadata) MarshalJSON() ([]byte, error) {
	type plain EmbeddingProviderMetadata
	return fantasy.MarshalProviderType(TypeEmbeddingMetadata, plain(m))
}

func (m *EmbeddingProviderMetadata) UnmarshalJSON(data []byte) error {
	type plain EmbeddingProviderMetadata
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
	*m = EmbeddingProviderMetadata(p.plain)
	return nil
}

// ParseOptions parses provider options from a map for the Google provider.
func ParseOptions(data map[string]any) (*ProviderOptions, error) {
	var options ProviderOptions
	if err := fantasy.ParseOptions(data, &options); err != nil {
		return nil, err
	}
	return &options, nil
}
