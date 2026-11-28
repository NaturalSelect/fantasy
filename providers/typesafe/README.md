# TypeSafe Provider

[TypeSafe](https://typesafe.ai) serves System One models such as Jev. They do
not generate text. You send one shared input and several typed questions, and
each answer comes back as a value with probabilities that your code can branch
on.

This provider implements `fantasy.DecisionModelProvider`, not
`fantasy.LanguageModel`. Calling `LanguageModel` returns an error.

## API key

Create a key in the [TypeSafe console](https://console.typesafe.ai/home). The
TypeSafe SDKs read it from `TYPESAFE_API_KEY`. This provider does not read the
environment, so pass the key yourself.

```go
p, err := typesafe.New(typesafe.WithAPIKey(os.Getenv("TYPESAFE_API_KEY")))
if err != nil {
	return err
}
model, err := p.(fantasy.DecisionModelProvider).DecisionModel(ctx, "") // "" is jev-latest
if err != nil {
	return err
}

resp, err := model.Decide(ctx, fantasy.DecisionCall{
	Input: []fantasy.MessagePart{fantasy.TextPart{Text: "I was charged twice this month."}},
	Questions: map[string]fantasy.Question{
		"billing": fantasy.NoulQuestion{Instructions: fantasy.String("Is this message about billing?")},
		"tone": fantasy.ChoiceQuestion{
			Instructions: fantasy.String("What is the tone of this message?"),
			Options: []fantasy.ChoiceOption{
				{Name: "angry", Description: fantasy.String("An upset or hostile message")},
				{Name: "calm", Description: fantasy.String("A neutral or polite message")},
			},
		},
	},
})
if err != nil {
	return err
}
tone, _ := resp.Choice("tone")
fmt.Println(tone.Choice, tone.Probabilities)
```

## Behaviour to know

- **Confidence and probabilities.** Noul has no separate confidence. Choice and
  Score must include confidence and a probability for every option or level.
  Box confidence can be null, in which case `BoxAnswer.Confidence` is nil.
- **Choice order matters.** Options are sent in the order you give them, and
  TypeSafe leans toward the first option.
- **Limits.** A choice question has 1 to 255 options and a score question has 1
  to 10 levels. Both are checked before the request is sent.
- **Images.** PNG and JPEG only. The provider sends requests with images as
  multipart uploads; requests without images remain plain JSON. It checks the
  16 MiB limit per image and the 32 MiB limit for the complete multipart body,
  including framing. TypeSafe checks image dimensions, pixel counts, and the
  size after it processes the images and expands their references.
- **Score levels.** A level is sent as `Label: Description`, or just the label
  when it has no description. A structured description is sent as
  `{"label": ..., "description": ...}`. `ScoreAnswer.Legend` uses your labels.
- **Model name.** The response `model` field can echo an alias such as
  `jev-latest` instead of a version. If omitted, the requested model ID is used.

## Structured values and named images

Question instructions and criteria can be strings, objects, arrays, or null.
`fantasy.JSONText(v)` now sends the JSON **value**, not a string containing its
JSON encoding. Use `fantasy.String` to send literal text. TypeSafe allows up to
64 nested objects and arrays in each state, instructions, or criteria field.

By default, `Input` becomes one string, with generated references for any
`FilePart` images. TypeSafe does not support `FileURLPart` because it needs image
bytes, supplied as a `FilePart` in `Input` or as named `FilePart` values in `Assets`.
To send an object or array as `state`, set `StructuredState` and pass exactly one
`TextPart` containing the JSON. Put images in `Assets`:

```go
call := fantasy.DecisionCall{
	Input: []fantasy.MessagePart{fantasy.TextPart{Text: `{"camera":"door-photo"}`}},
	Questions: map[string]fantasy.Question{
		"badge": typesafe.BoxQuestion{Instructions: fantasy.JSONText(map[string]string{
			"find": "Locate the badge in the camera image",
		})},
	},
	ProviderOptions: typesafe.NewDecisionProviderOptions(&typesafe.DecisionProviderOptions{
		StructuredState: new(true),
		Assets: map[string]fantasy.FilePart{
			"door-photo": {MediaType: "image/jpeg", Data: jpegBytes},
		},
	}),
}
```

`Assets` also works with plain text input. Each key must occur in a string
**value** in the state, instructions, or criteria, either alone or inside a
longer string. The local reference check cannot tell when a key occurs only
as a JSON object key; TypeSafe does not substitute object keys and will reject
that request. Use nonblank UTF-8 keys that are not substrings of one another:
at most 1,024 bytes per key and 65,536 bytes across all references (including
generated ones). Reuse the same key to upload an image only once. Distinct
user keys need separate file parts even if their bytes match.

## Differences from other decision providers

The Google provider also implements `fantasy.DecisionModelProvider` with the
Gemini Decisions API. The core types are the same, but the providers differ.

| | TypeSafe | Gemini |
|---|---|---|
| Default model | `jev-latest` | `gemini-decision-1` |
| Noul confidence | nil | set |
| Choice options | 1 to 255, order kept | 2 to 255, sorted by name by the server |
| Score levels | 1 to 10 | 2 to 255 |
| Instructions | optional | required |
| Image formats | PNG, JPEG | PNG, JPEG, WebP, HEIC, HEIF, GIF, BMP, TIFF |
| Box questions | yes | no, returns an unsupported error |
| Blocked content | not reported | returns a content blocked error |
| Backend | `api.typesafe.ai` | Gemini Developer API only, not Vertex AI |

## HTTP client

`WithHTTPClient` accepts any `typesafe.HTTPClient` implementing
`Do(*http.Request) (*http.Response, error)`, including `*http.Client`.
If none is configured, the provider uses `http.DefaultClient`.

## Long context

Send a longer input by turning on TypeSafe's long-context mode. It raises the
context limit to 262k tokens and is slower and less accurate.

```go
call.ProviderOptions = typesafe.NewDecisionProviderOptions(&typesafe.DecisionProviderOptions{
	LongContext: new(true),
})
```

## Box questions

`typesafe.BoxQuestion` finds something in an image. It needs at least one image
in `Input` or `Assets` and a model from Jev 1.14 on, so `jev-1.13.0` rejects it. The
other providers do not support it.

```go
box, ok := fantasy.AsAnswer[typesafe.BoxAnswer](resp.Answers["logo"])
```

`Top` and `Bottom` are fractions of the image height measured from the top.
`Left` and `Right` are fractions of the width measured from the left.

## Retries

The provider sends one request and does not retry. Errors with status 429 and
529 report `IsRetryable()`, and the `retry-after` header is kept on the error.
Wrap the call to retry:

```go
retry := fantasy.RetryWithExponentialBackoffRespectingRetryHeaders[*fantasy.DecisionResponse](fantasy.DefaultRetryOptions())
resp, err := retry(ctx, func() (*fantasy.DecisionResponse, error) {
	return model.Decide(ctx, call)
})
```
