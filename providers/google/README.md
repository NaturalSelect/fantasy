# Google Provider

This document describes how to get an API keys for Google Gemini and Vertex.

## Gemini

Simply navigate to [this page](https://aistudio.google.com/apikey) in the
Google AI Studio and create a new API key. For local tests or replay,
`WithSkipAuth(true)` substitutes a dummy Gemini key instead of using your
configured key or one from the environment. Explicit custom headers still apply.

### Decisions

Decisions are available only on the Gemini Developer API and always use
`/v1beta/decisions`, even when `GOOGLE_GENAI_API_VERSION` selects another
version. Other Gemini requests use `v1beta` unless that variable is set.

Combine text, images, audio, video and documents in `DecisionCall.Input`.
Use `fantasy.FilePart` with `Data` and `MediaType` to send inline bytes. The
[Decisions API guide](https://ai.google.dev/gemini-api/docs/decisions-api)
limits inline data to 100 MB per request, or 50 MB for PDFs. The provider does
not enforce these sizes locally.

Use `fantasy.FileURLPart` with an absolute `URL` and a `MediaType` to send `uri`
instead of `data` on the matching image, audio, video or document block. The service
decides which URLs it accepts. Pass the full URI returned by the Files API;
a relative resource name such as `files/abc` is rejected locally.

Set `ProviderOptions` on either file part with `google.NewProviderFileOptions`
to request processing for that file:

| Input | `google.ProviderFileOptions` fields |
| --- | --- |
| Image | `Resolution` |
| Audio | `StartOffset`, `EndOffset` (`time.Duration`) |
| Video | `Resolution`, `StartOffset`, `EndOffset`, `FPS` (positive sampling rate) |
| Paginated document (PDF, Word, OpenDocument text, or presentation) | `Resolution`, `StartPage`, `EndPage` (1-indexed, inclusive) |
| Spreadsheet (CSV, XLS, XLSX or ODS) | `Resolution`, `SheetIndex` (1-indexed), `VisibleCells` (A1 range, e.g. `A1:D10`) |

The provider accepts `low`, `medium`, `high` and `ultra_high` for `Resolution`.
The SDK exposes this field on documents too, but the Decisions guide documents
resolution controls for images and video, with `ultra_high` for images only.
A non-empty `Filename` on either file part sets the video block's `name`.
Other input kinds ignore filenames. Google options on text parts are ignored with
an `unsupported-setting` warning.

## Vertex

### Install `gcloud`

Install the `gcloud` command line tool. Install via Homebrew, Nix, or download
it from [here](https://cloud.google.com/sdk/docs/install).

```bash
# Homebrew
brew install --cask google-cloud-sdk

# Nix
nix-env -iA nixpkgs.google-cloud-sdk
```

### Authenticate

Then authenticate with your Google account:

```bash
gcloud auth login
```

### Create And Setup Project

Navigate here to create a new project if you haven't already:
https://console.cloud.google.com/projectcreate

Alternatively, you can create a new project via the command line:

```bash
gcloud projects create {YOUR_PROJECT_ID} --name="{YOUR_PROJECT_NAME}"
```

Set the project on your machine:

```bash
gcloud config set project {YOUR_PROJECT_ID}
```

Enable the Vertex AI API:

```bash
gcloud services enable aiplatform.googleapis.com
```

### Setup Env

Finally, you need to run this command to ensure that libraries will be able to
find your credentials.

```bash
gcloud auth application-default login
```

## Images

Set `google.ImageProviderOptions` with `google.NewImageProviderOptions`.
On Vertex AI, `OutputCompressionQuality` controls JPEG output quality;
[Imagen accepts 0–100](https://cloud.google.com/vertex-ai/generative-ai/docs/image/generate-images).
`ProminentPeople` accepts `ALLOW_PROMINENT_PEOPLE` or `BLOCK_PROMINENT_PEOPLE`
for native Gemini image models on Vertex. Imagen ignores it with an
`unsupported-setting` warning. The Gemini Developer API rejects both options.

`ImageResponse.Model` contains the reported model version, or the requested ID
when none is reported. If Gemini returns text with the images,
`response.ProviderMetadata[google.Name]` holds a `*google.ImageProviderMetadata`
with that text in `Text`. If Imagen returns a rewritten prompt, the corresponding
image's `ProviderMetadata[google.Name]` holds a `*google.ImageFileMetadata`
with the prompt in `EnhancedPrompt`.

The genai SDK deprecates `GenerateImages` and `EditImage`: they will be removed in the next major release, not before Jan. 1 2027. Imagen support may change on an SDK upgrade.

## Embeddings

The provider implements `fantasy.EmbeddingModelProvider` on both the Gemini API
and Vertex. There is no default model, so pass a model ID.

```go
provider, err := google.New(google.WithGeminiAPIKey(apiKey))
if err != nil {
	return err
}
embeddings, ok := provider.(fantasy.EmbeddingModelProvider)
if !ok {
	return errors.New("provider has no embedding models")
}
model, err := embeddings.EmbeddingModel(ctx, "gemini-embedding-2")
if err != nil {
	return err
}

response, err := model.Embed(ctx, fantasy.EmbeddingCall{
	// One vector per input, in the same order.
	Inputs: fantasy.TextEmbeddingInputs("first text", "second text"),
	// Optional: shorten the vectors.
	Dimensions: new(int64(768)),
})
```

All inputs go out in one request. The request is not split and not retried.

### Models and modalities

`EmbeddingModel` rejects `multimodalembedding` models (including
`multimodalembedding@001`): the SDK sends a text-only request that does not
match their protocol. Use `gemini-embedding-2` for multimodal inputs.
For supported routes, the provider checks that each file is an image, audio,
video or PDF; the service decides which modalities the model accepts.

| | `gemini-embedding-2` | `gemini-embedding-001` |
|---|---|---|
| Inputs | text, images, audio, video, PDF | text only |
| Several parts in one input | one vector for the whole input | not applicable |
| Task type | write the task into the text | supported |
| Dimensions | 128 to 3072, shortened vectors are normalized | 128 to 3072, shortened vectors are not normalized |

An input with several parts is how you embed an image together with a caption:

```go
input := fantasy.EmbeddingInput{Parts: []fantasy.MessagePart{
	fantasy.TextPart{Text: "a red bicycle"},
	fantasy.FilePart{Data: png, MediaType: "image/png"},
}}
```

To reference a file instead of sending its bytes, use `fantasy.FileURLPart`.
On the Developer API and Vertex content routes, the absolute `URL` and `MediaType` map to
`fileData.fileUri` and `fileData.mimeType`. The service decides which URLs it
accepts. Pass the full Files API URI, not a relative name such as `files/abc`,
which is rejected locally. `Filename` is not sent: `displayName` is only used
with server-side tools.

The provider forwards `TaskType` and `Title` as is. The service may ignore or
reject them for models that do not support them. For `gemini-embedding-001`,
the title only has an effect with `TaskTypeRetrievalDocument`.

```go
call := fantasy.EmbeddingCall{
	Inputs: fantasy.TextEmbeddingInputs("a document"),
	ProviderOptions: google.NewEmbeddingProviderOptions(&google.EmbeddingProviderOptions{
		TaskType: new(google.TaskTypeRetrievalDocument),
		Title:    new("Release notes"),
	}),
}
```

### Vertex

- `DocumentOCR` and `AudioTrackExtraction` are sent on the Vertex `:embedContent`
  and `:batchEmbedContents` routes. The Gemini Developer API rejects these
  options before sending a request.
- If the final segment of the model ID contains neither `gemini` nor `maas`
  (case-sensitive), the SDK uses `:predict`, as for `text-embedding-005`.
  This route uses only the text of the first part of each input. The response
  warns about ignored later parts and about either option above if set.
- `AutoTruncate` is Vertex-only. Leave it nil for the service default, or set
  `new(false)` to disable automatic truncation. The provider sends an explicit
  `autoTruncate: false` in the request (in every entry for a batch), which the
  SDK would otherwise omit.
- When Vertex reports billing or input statistics, `response.ProviderMetadata[google.Name]`
  holds a `*google.EmbeddingProviderMetadata`. `BillableCharacterCount` is the
  reported batch count. When any input has statistics, `Inputs` follows vector
  order and includes each input's token count (nil if unreported), truncation
  flag, and token counts by modality. Otherwise `Inputs` is nil.
- A warning identifies each input the service reports as truncated. On
  `:predict`, usage is empty unless every input has a positive token count.
- Models whose final name segment contains `maas` embed one input per request.
