package openai

import (
	"context"
	"errors"
	"io"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/packages/param"
	"github.com/charmbracelet/openai-go/packages/ssestream"
)

// imageStreamEvent is what image generation and image edit stream events have in common.
type imageStreamEvent struct {
	completed    bool
	b64JSON      string
	outputFormat string
	usage        fantasy.Usage
	metadata     ImageProviderMetadata
}

// Stream implements fantasy.ImageModel. GPT image models stream natively and
// dall-e models, which cannot, stream the result of Generate.
func (m imageModel) Stream(ctx context.Context, call fantasy.ImageCall) (fantasy.ImageStreamResponse, error) {
	if m.isDallE() {
		return fantasy.StreamGeneratedImages(ctx, m, call), nil
	}
	options, warnings, err := m.prepareCall(call)
	if err != nil {
		return nil, err
	}
	requestOptions := imageCallRequestOptions(call)

	if len(call.Files) == 0 {
		params := m.generateParams(call, options)
		if options.PartialImages != nil {
			params.PartialImages = param.NewOpt(*options.PartialImages)
		}
		stream := m.client.Images.GenerateStreaming(ctx, params, requestOptions...)
		return streamImageParts(ctx, stream, generateStreamEvent, m.modelID, warnings), nil
	}
	params, err := m.editParams(call, options)
	if err != nil {
		return nil, err
	}
	if options.PartialImages != nil {
		params.PartialImages = param.NewOpt(*options.PartialImages)
	}
	stream := m.client.Images.EditStreaming(ctx, params, requestOptions...)
	return streamImageParts(ctx, stream, editStreamEvent, m.modelID, warnings), nil
}

func generateStreamEvent(e openai.ImageGenStreamEventUnion) (imageStreamEvent, bool) {
	var completed bool
	switch e.Type {
	case "image_generation.partial_image":
	case "image_generation.completed":
		completed = true
	default:
		return imageStreamEvent{}, false
	}
	return imageStreamEvent{
		completed:    completed,
		b64JSON:      e.B64JSON,
		outputFormat: e.OutputFormat,
		usage:        fantasy.Usage{InputTokens: e.Usage.InputTokens, OutputTokens: e.Usage.OutputTokens, TotalTokens: e.Usage.TotalTokens},
		metadata: ImageProviderMetadata{
			Created:      e.CreatedAt,
			Background:   e.Background,
			OutputFormat: e.OutputFormat,
			Quality:      e.Quality,
			Size:         e.Size,
		},
	}, true
}

func editStreamEvent(e openai.ImageEditStreamEventUnion) (imageStreamEvent, bool) {
	var completed bool
	switch e.Type {
	case "image_edit.partial_image":
	case "image_edit.completed":
		completed = true
	default:
		return imageStreamEvent{}, false
	}
	return imageStreamEvent{
		completed:    completed,
		b64JSON:      e.B64JSON,
		outputFormat: e.OutputFormat,
		usage:        fantasy.Usage{InputTokens: e.Usage.InputTokens, OutputTokens: e.Usage.OutputTokens, TotalTokens: e.Usage.TotalTokens},
		metadata: ImageProviderMetadata{
			Created:      e.CreatedAt,
			Background:   e.Background,
			OutputFormat: e.OutputFormat,
			Quality:      e.Quality,
			Size:         e.Size,
		},
	}, true
}

func streamImageParts[E any](
	ctx context.Context,
	stream *ssestream.Stream[E],
	toEvent func(E) (imageStreamEvent, bool),
	modelID string,
	warnings []fantasy.CallWarning,
) fantasy.ImageStreamResponse {
	return func(yield func(fantasy.ImageStreamPart) bool) {
		defer stream.Close()

		if len(warnings) > 0 && !yield(fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypeWarnings, Warnings: warnings}) {
			return
		}

		var (
			images   int
			usage    fantasy.Usage
			metadata ImageProviderMetadata
		)
		for stream.Next() {
			event, ok := toEvent(stream.Current())
			if !ok {
				continue
			}
			file, err := toImageFile(event.b64JSON, event.outputFormat)
			if err != nil {
				yield(fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypeError, Error: err})
				return
			}
			if len(file.Data) == 0 {
				continue
			}
			if !event.completed {
				if !yield(fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypePartialImage, Image: file}) {
					return
				}
				continue
			}
			images++
			// NOTE: The API does not say whether each completed event of an n > 1 call reports its own usage or the whole call's, so the last one wins.
			usage, metadata = event.usage, event.metadata
			if !yield(fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypeImage, Image: file}) {
				return
			}
		}

		if err := stream.Err(); err != nil && !errors.Is(err, io.EOF) {
			yield(fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypeError, Error: toProviderErr(err)})
			return
		}
		if images == 0 {
			err := ctx.Err()
			if err == nil {
				err = fantasy.NewIncompleteStreamError()
			}
			yield(fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypeError, Error: err})
			return
		}

		finish := fantasy.ImageStreamPart{Type: fantasy.ImageStreamPartTypeFinish, Model: modelID, Usage: usage}
		if metadata != (ImageProviderMetadata{}) {
			finish.ProviderMetadata = fantasy.ProviderMetadata{Name: &metadata}
		}
		yield(finish)
	}
}
