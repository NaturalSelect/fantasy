package google

import (
	"cmp"
	"encoding/base64"
	"math"
	"mime"
	"slices"
	"strconv"
	"time"

	"charm.land/fantasy"
	"google.golang.org/genai/interactions/models/decisions"
	gi "google.golang.org/genai/interactions/models/interactions"
)

var (
	decisionImageTypes = []gi.ImageContentMimeType{
		gi.ImageContentMimeTypeImagePng, gi.ImageContentMimeTypeImageJpeg, gi.ImageContentMimeTypeImageWebp, gi.ImageContentMimeTypeImageHeic,
		gi.ImageContentMimeTypeImageHeif, gi.ImageContentMimeTypeImageGif, gi.ImageContentMimeTypeImageBmp, gi.ImageContentMimeTypeImageTiff,
	}
	decisionAudioTypes = []gi.AudioContentMimeType{
		gi.AudioContentMimeTypeAudioWav, gi.AudioContentMimeTypeAudioMp3, gi.AudioContentMimeTypeAudioAiff, gi.AudioContentMimeTypeAudioAac,
		gi.AudioContentMimeTypeAudioOgg, gi.AudioContentMimeTypeAudioFlac, gi.AudioContentMimeTypeAudioMpeg, gi.AudioContentMimeTypeAudioM4a,
		gi.AudioContentMimeTypeAudioL16, gi.AudioContentMimeTypeAudioOpus, gi.AudioContentMimeTypeAudioAlaw, gi.AudioContentMimeTypeAudioMulaw, gi.AudioContentMimeTypeAudioWebm,
	}
	decisionVideoTypes = []gi.VideoContentMimeType{
		gi.VideoContentMimeTypeVideoMp4, gi.VideoContentMimeTypeVideoMpeg, gi.VideoContentMimeTypeVideoMpg, gi.VideoContentMimeTypeVideoMov,
		gi.VideoContentMimeTypeVideoAvi, gi.VideoContentMimeTypeVideoXFlv, gi.VideoContentMimeTypeVideoWebm, gi.VideoContentMimeTypeVideoWmv, gi.VideoContentMimeTypeVideo3gpp,
	}
	decisionSpreadsheetTypes = []gi.DocumentContentMimeType{
		gi.DocumentContentMimeTypeTextCsv, gi.DocumentContentMimeTypeApplicationVndMsExcel,
		gi.DocumentContentMimeTypeApplicationVndOpenxmlformatsOfficedocumentSpreadsheetmlSheet, gi.DocumentContentMimeTypeApplicationVndOasisOpendocumentSpreadsheet,
	}
	decisionDocumentTypes = slices.Concat(decisionSpreadsheetTypes, []gi.DocumentContentMimeType{
		gi.DocumentContentMimeTypeApplicationPdf, gi.DocumentContentMimeTypeApplicationVndOpenxmlformatsOfficedocumentPresentationmlPresentation,
		gi.DocumentContentMimeTypeApplicationVndMsPowerpoint, gi.DocumentContentMimeTypeApplicationVndOasisOpendocumentPresentation,
		gi.DocumentContentMimeTypeApplicationVndOpenxmlformatsOfficedocumentWordprocessingmlDocument, gi.DocumentContentMimeTypeApplicationMsword,
		gi.DocumentContentMimeTypeApplicationVndOpenxmlformatsOfficedocumentWordprocessingmlTemplate, gi.DocumentContentMimeTypeApplicationVndOasisOpendocumentText,
	})
)

type decisionFile struct {
	mediaType string
	filename  string
	options   fantasy.ProviderOptions
	data      []byte
	uri       *string
}

func decisionFileContent(i int, file decisionFile) (decisions.DecisionInputContent, error) {
	mediaType, _, err := mime.ParseMediaType(file.mediaType)
	if err != nil {
		return decisions.DecisionInputContent{}, invalidDecisionArgument("input part %d: invalid media type %q", i, file.mediaType)
	}
	var kind decisions.DecisionInputContentType
	switch {
	case slices.Contains(decisionImageTypes, gi.ImageContentMimeType(mediaType)):
		kind = decisions.DecisionInputContentTypeImage
	case slices.Contains(decisionAudioTypes, gi.AudioContentMimeType(mediaType)):
		kind = decisions.DecisionInputContentTypeAudio
	case slices.Contains(decisionVideoTypes, gi.VideoContentMimeType(mediaType)):
		kind = decisions.DecisionInputContentTypeVideo
	case slices.Contains(decisionDocumentTypes, gi.DocumentContentMimeType(mediaType)):
		kind = decisions.DecisionInputContentTypeDocument
	default:
		return decisions.DecisionInputContent{}, invalidDecisionArgument("input part %d: media type %q is not supported; images: %v; audio: %v; video: %v; documents: %v",
			i, mediaType, decisionImageTypes, decisionAudioTypes, decisionVideoTypes, decisionDocumentTypes)
	}
	raw := file.options[Name]
	opts, ok := raw.(*ProviderFileOptions)
	if raw != nil && !ok {
		return decisions.DecisionInputContent{}, invalidDecisionArgument("input part %d: expected *google.ProviderFileOptions, got %T", i, raw)
	}
	opts = cmp.Or(opts, &ProviderFileOptions{})
	if err := opts.validateDecisionFile(i, kind, mediaType); err != nil {
		return decisions.DecisionInputContent{}, err
	}
	var data *string
	if file.data != nil {
		data = new(base64.StdEncoding.EncodeToString(file.data))
	}
	resolution := (*gi.MediaResolution)(opts.Resolution)
	switch kind {
	case decisions.DecisionInputContentTypeImage:
		return decisions.NewDecisionInputContent(gi.ImageContent{Data: data, URI: file.uri, MimeType: new(gi.ImageContentMimeType(mediaType)), Resolution: resolution}), nil
	case decisions.DecisionInputContentTypeAudio:
		audio := gi.AudioContent{Data: data, URI: file.uri, MimeType: new(gi.AudioContentMimeType(mediaType))}
		if opts.StartOffset != nil || opts.EndOffset != nil {
			audio.Processing = new(gi.NewAudioProcessing(gi.NewAudioMediaProcessing(gi.AudioStaticMediaProcessing{
				StartOffset: decisionOffset(opts.StartOffset), EndOffset: decisionOffset(opts.EndOffset),
			})))
		}
		return decisions.NewDecisionInputContent(audio), nil
	case decisions.DecisionInputContentTypeVideo:
		video := gi.VideoContent{Data: data, URI: file.uri, MimeType: new(gi.VideoContentMimeType(mediaType)), Resolution: resolution}
		if file.filename != "" {
			video.Name = &file.filename
		}
		if opts.StartOffset != nil || opts.EndOffset != nil || opts.FPS != nil {
			video.Processing = new(gi.NewProcessing(gi.NewMediaProcessing(gi.StaticMediaProcessing{
				StartOffset: decisionOffset(opts.StartOffset), EndOffset: decisionOffset(opts.EndOffset), Fps: opts.FPS,
			})))
		}
		return decisions.NewDecisionInputContent(video), nil
	default:
		doc := gi.DocumentContent{Data: data, URI: file.uri, MimeType: new(gi.DocumentContentMimeType(mediaType)), Resolution: resolution}
		var processing gi.DocumentStaticMediaProcessing
		if opts.StartPage != nil || opts.EndPage != nil {
			processing.PageOptions = &gi.PageProcessingOptions{StartPage: opts.StartPage, EndPage: opts.EndPage}
		}
		if opts.SheetIndex != nil || opts.VisibleCells != nil {
			processing.SpreadsheetOptions = &gi.SpreadsheetProcessingOptions{SheetIndex: opts.SheetIndex, VisibleCells: opts.VisibleCells}
		}
		if processing.PageOptions != nil || processing.SpreadsheetOptions != nil {
			doc.Processing = new(gi.NewDocumentProcessing(gi.NewDocumentMediaProcessing(processing)))
		}
		return decisions.NewDecisionInputContent(doc), nil
	}
}

func decisionOffset(d *time.Duration) *string {
	if d == nil {
		return nil
	}
	return new(strconv.FormatFloat(d.Seconds(), 'f', -1, 64) + "s")
}

func (o *ProviderFileOptions) validateDecisionFile(i int, kind decisions.DecisionInputContentType, mediaType string) error {
	audio, video := kind == decisions.DecisionInputContentTypeAudio, kind == decisions.DecisionInputContentTypeVideo
	sheet := slices.Contains(decisionSpreadsheetTypes, gi.DocumentContentMimeType(mediaType))
	switch {
	case o.Resolution != nil && audio:
		return invalidDecisionArgument("input part %d: audio has no resolution setting", i)
	case o.Resolution != nil && !(*gi.MediaResolution)(o.Resolution).IsExact():
		return invalidDecisionArgument("input part %d: resolution must be low, medium, high or ultra_high", i)
	case (o.StartOffset != nil || o.EndOffset != nil) && !audio && !video:
		return invalidDecisionArgument("input part %d: offsets are only supported for audio and video", i)
	case o.StartOffset != nil && *o.StartOffset < 0:
		return invalidDecisionArgument("input part %d: start_offset must be non-negative", i)
	case o.EndOffset != nil && *o.EndOffset < 0:
		return invalidDecisionArgument("input part %d: end_offset must be non-negative", i)
	case audio && o.EndOffset != nil && *o.EndOffset == 0:
		return invalidDecisionArgument("input part %d: audio end_offset must be positive", i)
	case o.StartOffset != nil && o.EndOffset != nil && *o.EndOffset <= *o.StartOffset:
		return invalidDecisionArgument("input part %d: end_offset must be greater than start_offset", i)
	case o.FPS != nil && !video:
		return invalidDecisionArgument("input part %d: fps is only supported for video", i)
	case o.FPS != nil && (!(*o.FPS > 0) || math.IsInf(*o.FPS, 1)):
		return invalidDecisionArgument("input part %d: fps must be finite and positive", i)
	case (o.StartPage != nil || o.EndPage != nil) && (kind != decisions.DecisionInputContentTypeDocument || sheet):
		return invalidDecisionArgument("input part %d: page ranges are only supported for paginated documents", i)
	case o.StartPage != nil && *o.StartPage < 1:
		return invalidDecisionArgument("input part %d: start_page must be at least 1", i)
	case o.EndPage != nil && *o.EndPage < 1:
		return invalidDecisionArgument("input part %d: end_page must be at least 1", i)
	case o.StartPage != nil && o.EndPage != nil && *o.EndPage < *o.StartPage:
		return invalidDecisionArgument("input part %d: end_page must not precede start_page", i)
	case (o.SheetIndex != nil || o.VisibleCells != nil) && !sheet:
		return invalidDecisionArgument("input part %d: sheet_index and visible_cells are only supported for spreadsheets", i)
	case o.SheetIndex != nil && *o.SheetIndex < 1:
		return invalidDecisionArgument("input part %d: sheet_index must be at least 1", i)
	}
	return nil
}
