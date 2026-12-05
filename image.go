package fantasy

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
)

// ImageCall represents a call to an image generation model.
type ImageCall struct {
	Prompt string `json:"prompt"`
	// Files are reference images, or the images to edit.
	Files []FilePart `json:"files"`
	// Mask marks the region of the first file to edit, where supported.
	Mask *FilePart `json:"mask"`
	// N is the number of images to generate. Providers generate one image when it is nil.
	N *int64 `json:"n"`
	// Size is the output size as "WIDTHxHEIGHT", e.g. "1024x1024".
	Size string `json:"size"`
	// AspectRatio is the output aspect ratio, e.g. "16:9".
	AspectRatio string `json:"aspect_ratio"`
	Seed        *int64 `json:"seed"`

	// UserAgent overrides the provider-level User-Agent header for this call.
	UserAgent string `json:"-"`

	// Headers overrides matching provider-level headers for this call.
	Headers map[string]string `json:"-"`

	// for provider specific options, the key is the provider id
	ProviderOptions ProviderOptions `json:"provider_options"`
}

// Validate checks the provider-independent structure of the call. Limits that
// differ between providers and models are left to the provider.
func (c ImageCall) Validate() error {
	if c.N != nil && *c.N <= 0 {
		return invalidArgument("n must be greater than zero, got %d", *c.N)
	}
	for i, file := range c.Files {
		if len(file.Data) == 0 {
			return invalidArgument("file %d has no data", i)
		}
	}
	if c.Mask != nil {
		if len(c.Files) == 0 {
			return invalidArgument("a mask needs a file to edit")
		}
		if len(c.Mask.Data) == 0 {
			return invalidArgument("mask has no data")
		}
	}
	return nil
}

func invalidArgument(format string, args ...any) error {
	return &Error{Title: "invalid argument", Message: fmt.Sprintf(format, args...)}
}

// ImageResponse represents a response from an image generation model.
type ImageResponse struct {
	Images []FileContent `json:"images"`
	// Model is the model that produced the images, or the requested model when
	// the provider does not report one.
	Model    string        `json:"model"`
	Warnings []CallWarning `json:"warnings"`
	Usage    Usage         `json:"usage"`

	// for provider specific response metadata, the key is the provider id
	ProviderMetadata ProviderMetadata `json:"provider_metadata"`
}

func (r *ImageResponse) UnmarshalJSON(data []byte) error {
	var wire struct {
		Images           []FileContent   `json:"images"`
		Model            string          `json:"model"`
		Usage            Usage           `json:"usage"`
		Warnings         rawWarnings     `json:"warnings"`
		ProviderMetadata rawProviderData `json:"provider_metadata"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	warnings, err := wire.Warnings.decode()
	if err != nil {
		return err
	}
	metadata, err := wire.ProviderMetadata.metadata()
	if err != nil {
		return err
	}
	*r = ImageResponse{Images: wire.Images, Model: wire.Model, Usage: wire.Usage, Warnings: warnings, ProviderMetadata: metadata}
	return nil
}

// ImageStreamPartType represents the type of an image stream part.
type ImageStreamPartType string

const (
	// ImageStreamPartTypeWarnings carries the call warnings in Warnings.
	ImageStreamPartTypeWarnings ImageStreamPartType = "warnings"
	// ImageStreamPartTypePartialImage carries a preview of an image that is still being rendered in Image.
	ImageStreamPartTypePartialImage ImageStreamPartType = "partial_image"
	// ImageStreamPartTypeImage carries a finished image in Image.
	ImageStreamPartTypeImage ImageStreamPartType = "image"
	// ImageStreamPartTypeFinish ends the stream and carries Model, Usage and ProviderMetadata.
	ImageStreamPartTypeFinish ImageStreamPartType = "finish"
	// ImageStreamPartTypeError ends the stream and carries the failure in Error.
	ImageStreamPartTypeError ImageStreamPartType = "error"
)

// ImageStreamPart represents a part of a streaming image response.
type ImageStreamPart struct {
	Type     ImageStreamPartType `json:"type"`
	Image    FileContent         `json:"image"`
	Warnings []CallWarning       `json:"warnings"`
	Model    string              `json:"model"`
	Usage    Usage               `json:"usage"`
	Error    error               `json:"error"`

	ProviderMetadata ProviderMetadata `json:"provider_metadata"`
}

// ImageStreamResponse represents a streaming image response sequence.
type ImageStreamResponse = iter.Seq[ImageStreamPart]

// StreamGeneratedImages streams the result of model.Generate, for models that
// cannot stream natively. Generate runs when iteration starts, so every
// failure, including an invalid call, arrives as an error part.
func StreamGeneratedImages(ctx context.Context, model ImageModel, call ImageCall) ImageStreamResponse {
	return func(yield func(ImageStreamPart) bool) {
		response, err := model.Generate(ctx, call)
		if err != nil {
			yield(ImageStreamPart{Type: ImageStreamPartTypeError, Error: err})
			return
		}
		if len(response.Warnings) > 0 && !yield(ImageStreamPart{Type: ImageStreamPartTypeWarnings, Warnings: response.Warnings}) {
			return
		}
		for _, image := range response.Images {
			if !yield(ImageStreamPart{Type: ImageStreamPartTypeImage, Image: image}) {
				return
			}
		}
		yield(ImageStreamPart{
			Type:             ImageStreamPartTypeFinish,
			Model:            response.Model,
			Usage:            response.Usage,
			ProviderMetadata: response.ProviderMetadata,
		})
	}
}

// ImageModel represents a model that can generate images.
type ImageModel interface {
	Generate(context.Context, ImageCall) (*ImageResponse, error)
	Stream(context.Context, ImageCall) (ImageStreamResponse, error)

	Provider() string
	Model() string
}

// ImageModelProvider is implemented by providers that offer image generation models.
// Check for it with a type assertion on a Provider.
type ImageModelProvider interface {
	ImageModel(ctx context.Context, modelID string) (ImageModel, error)
}
