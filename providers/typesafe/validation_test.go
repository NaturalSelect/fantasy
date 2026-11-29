package typesafe

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

type customQuestion struct{}

func (customQuestion) GetType() fantasy.QuestionType { return "custom" }

func TestDecide_ValidationBeforeSending(t *testing.T) {
	t.Parallel()

	tooManyOptions := make([]fantasy.ChoiceOption, 256)
	for i := range tooManyOptions {
		tooManyOptions[i] = fantasy.ChoiceOption{Name: fmt.Sprintf("option-%d", i)}
	}
	tooManyLevels := make([]fantasy.ScoreLevel, 11)
	for i := range tooManyLevels {
		tooManyLevels[i] = fantasy.ScoreLevel{Label: fmt.Sprintf("level-%d", i)}
	}

	tests := []struct {
		name      string
		call      fantasy.DecisionCall
		wantTitle string
		want      string
	}{
		{
			name:      "box without image",
			call:      textCall(map[string]fantasy.Question{"logo": BoxQuestion{Instructions: fantasy.String("Find it")}}),
			wantTitle: "invalid argument",
			want:      `question "logo": a box question needs at least one image`,
		},
		{
			name:      "256 choice options",
			call:      textCall(map[string]fantasy.Question{"tone": fantasy.ChoiceQuestion{Options: tooManyOptions}}),
			wantTitle: "invalid argument",
			want:      `question "tone": a choice question has at most 255 options, got 256`,
		},
		{
			name:      "11 score levels",
			call:      textCall(map[string]fantasy.Question{"urgency": fantasy.ScoreQuestion{Levels: tooManyLevels}}),
			wantTitle: "invalid argument",
			want:      `question "urgency": a score question has at most 10 levels, got 11`,
		},
		{
			name: "webp image",
			call: fantasy.DecisionCall{
				Input:     []fantasy.MessagePart{fantasy.FilePart{Data: []byte("webp"), MediaType: "image/webp"}},
				Questions: map[string]fantasy.Question{"q": fantasy.NoulQuestion{}},
			},
			wantTitle: "invalid argument",
			want:      `input part 0: TypeSafe accepts only PNG and JPEG files, got "image/webp"`,
		},
		{
			name:      "custom question type",
			call:      textCall(map[string]fantasy.Question{"odd": customQuestion{}}),
			wantTitle: "unsupported",
			want:      `question "odd"`,
		},
		{
			name:      "pointer to a core question type",
			call:      textCall(map[string]fantasy.Question{"odd": &fantasy.NoulQuestion{}}),
			wantTitle: "invalid argument",
			want:      `question "odd"`,
		},
		{
			name:      "pointer to the box question type",
			call:      imageCall(&BoxQuestion{}),
			wantTitle: "unsupported",
			want:      `question "q"`,
		},
		{
			name:      "no input",
			call:      fantasy.DecisionCall{Questions: map[string]fantasy.Question{"q": fantasy.NoulQuestion{}}},
			wantTitle: "invalid argument",
			want:      "input must have at least one part",
		},
		{
			name:      "no questions",
			call:      fantasy.DecisionCall{Input: []fantasy.MessagePart{fantasy.TextPart{Text: "hello"}}},
			wantTitle: "invalid argument",
			want:      "at least one question is required",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			model, server := newTestModel(t, answerAll)
			response, err := model.Decide(t.Context(), tt.call)
			require.Nil(t, response)

			var fantasyErr *fantasy.Error
			require.ErrorAs(t, err, &fantasyErr)
			require.Equal(t, tt.wantTitle, fantasyErr.Title)
			require.Contains(t, fantasyErr.Message, tt.want)
			require.Zero(t, server.count(), "no request may be sent")
		})
	}
}

func requireInvalidCall(t *testing.T, call fantasy.DecisionCall, messages ...string) {
	t.Helper()
	model, server := newTestModel(t, answerAll)
	_, err := model.Decide(t.Context(), call)
	var invalid *fantasy.Error
	require.ErrorAs(t, err, &invalid)
	require.Equal(t, "invalid argument", invalid.Title)
	require.Zero(t, server.count())
	for _, message := range messages {
		require.Contains(t, invalid.Message, message)
	}
}

func TestDecide_UnsupportedFiles(t *testing.T) {
	for _, media := range []string{"audio/wav", "application/pdf"} {
		t.Run(media, func(t *testing.T) {
			call := noulCall()
			call.Input = append(call.Input, fantasy.FilePart{Data: []byte("file"), MediaType: media})
			requireInvalidCall(t, call, "input part 1", media, "PNG and JPEG")
		})
	}
}

func TestDecide_ImageSignatures(t *testing.T) {
	for _, tt := range []struct{ name, mediaType, data string }{
		{"JPEG as PNG", "image/png", jpegHeader},
		{"PNG as JPEG", "image/jpeg", pngHeader},
		{"truncated JPEG as JPG", "image/jpg", "\xff\xd8"},
		{"truncated PNG", "image/png", "\x89PNG"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			file := fantasy.FilePart{Data: []byte(tt.data), MediaType: tt.mediaType}
			call := noulCall()
			call.Input = append(call.Input, file)
			requireInvalidCall(t, call, "input part 1", "image signature does not match")
			call = noulCall()
			call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{Assets: map[string]fantasy.FilePart{"hello": file}})
			requireInvalidCall(t, call, `asset "hello"`, "image signature does not match")
		})
	}
}

func nested(depth int) json.RawMessage {
	return json.RawMessage(strings.Repeat("[", depth) + "0" + strings.Repeat("]", depth))
}

func TestDecide_StructuredValueLimits(t *testing.T) {
	for name, value := range map[string]json.RawMessage{"depth": nested(65), "number": []byte(`[1e400]`), "scalar": []byte(`true`)} {
		t.Run(name, func(t *testing.T) {
			requireInvalidCall(t, imageCall(BoxQuestion{Instructions: fantasy.JSONText(value)}))
			requireInvalidCall(t, textCall(map[string]fantasy.Question{"q": fantasy.NoulQuestion{TrueDescription: fantasy.JSONText(value)}}))
		})
	}
	model, server := newTestModel(t, answerAll)
	_, err := model.Decide(t.Context(), textCall(map[string]fantasy.Question{"q": fantasy.NoulQuestion{Instructions: fantasy.JSONText(nested(64))}}))
	require.NoError(t, err)
	require.JSONEq(t, `{"type":"noul","instructions":`+string(nested(64))+`}`, server.last(t).question(t, "q"))
}

func TestDecide_UploadLimits(t *testing.T) {
	image := fantasy.FilePart{MediaType: "image/jpeg", Data: make([]byte, 16<<20+1)}
	call := noulCall()
	call.Input = append(call.Input, image)
	requireInvalidCall(t, call, "16 MiB", "TypeSafe")
	image.Data = image.Data[:16<<20]
	copy(image.Data, jpegHeader)
	other := fantasy.FilePart{MediaType: "image/png", Data: make([]byte, 16<<20)}
	copy(other.Data, pngHeader)
	call.Input = []fantasy.MessagePart{image, other}
	requireInvalidCall(t, call, "32 MiB", "TypeSafe")
}

func TestDecide_RequestBodyLimit(t *testing.T) {
	for _, format := range []string{"JSON", "multipart"} {
		t.Run(format, func(t *testing.T) {
			var sent []int
			model := modelWithClient(t, func(r *http.Request) (*http.Response, error) {
				sent = append(sent, int(r.ContentLength))
				r.Body.Close()
				const response = `{"model":"m","answers":{"q":{"type":"noul","noul":0}},"usage":{"input_tokens":0,"output_tokens":0}}`
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(response))}, nil
			})
			call := noulCall()
			if format == "multipart" {
				call.Input = append(call.Input, pngPart("limit"))
			}
			_, err := model.Decide(t.Context(), call)
			require.NoError(t, err)
			require.Len(t, sent, 1)
			padding := maxRequestBodyBytes - sent[0]
			text := "hello" + strings.Repeat("<", padding/6) + strings.Repeat("x", padding%6)
			call.Input[0] = fantasy.TextPart{Text: text}
			_, err = model.Decide(t.Context(), call)
			require.NoError(t, err)
			require.Equal(t, []int{sent[0], maxRequestBodyBytes}, sent)

			call.Input[0] = fantasy.TextPart{Text: text + "x"}
			_, err = model.Decide(t.Context(), call)
			var invalid *fantasy.Error
			require.ErrorAs(t, err, &invalid)
			require.Equal(t, "invalid argument", invalid.Title)
			require.Contains(t, invalid.Message, "exceeds TypeSafe's documented limit of 32 MiB")
			require.Len(t, sent, 2, "an oversized body must never reach the client")
		})
	}
}

func TestDecide_InvalidStructuredState(t *testing.T) {
	for _, raw := range []string{"not JSON", `{} []`, `"hello"`, "42", "true", "null", string(nested(65)), `[1e400]`} {
		call := noulCall()
		call.Input = []fantasy.MessagePart{fantasy.TextPart{Text: raw}}
		call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{StructuredState: new(true)})
		requireInvalidCall(t, call, "state")
	}
	call := noulCall()
	call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{StructuredState: new(true)})
	call.Input = []fantasy.MessagePart{fantasy.TextPart{Text: "{}"}, fantasy.TextPart{Text: "[]"}}
	requireInvalidCall(t, call, "one TextPart")
	call.Input[1] = pngPart("image")
	requireInvalidCall(t, call, "Assets")
	call.Input[1] = fantasy.FilePart{}
	requireInvalidCall(t, call, "Assets")
}

func TestDecide_InvalidAssets(t *testing.T) {
	for _, tc := range []struct {
		assets map[string]fantasy.FilePart
		want   string
	}{
		{map[string]fantasy.FilePart{"missing": pngPart("x")}, "not referenced"},
		{map[string]fantasy.FilePart{"": pngPart("x")}, "empty"},
		{map[string]fantasy.FilePart{"\xff": pngPart("x")}, "UTF-8"},
		{map[string]fantasy.FilePart{"ell": pngPart("x"), "hello": pngPart("y")}, "substring"},
		{map[string]fantasy.FilePart{strings.Repeat("é", 513): pngPart("x")}, "1024"},
		{map[string]fantasy.FilePart{"hello": {Data: []byte("sound"), MediaType: "audio/wav"}}, "audio/wav"},
		{map[string]fantasy.FilePart{"hello": {MediaType: "image/png"}}, "no data"},
	} {
		call := noulCall()
		call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{Assets: tc.assets})
		requireInvalidCall(t, call, tc.want)
	}
}

func TestDecide_AssetNeedsSubstitutableValue(t *testing.T) {
	for _, tt := range []struct {
		name, key, state string
		question         fantasy.Question
	}{
		{"type value", "noul", `{}`, fantasy.NoulQuestion{}},
		{"protocol key", "type", `{}`, fantasy.NoulQuestion{}},
		{"question id", "q", `{}`, fantasy.NoulQuestion{}},
		{"state key", "asset", `[{"asset":"other"}]`, fantasy.NoulQuestion{}},
		{"instruction key", "asset", `{}`, fantasy.NoulQuestion{Instructions: fantasy.JSONText(map[string]string{"asset": "other"})}},
		{"choice name", "asset", `{}`, fantasy.ChoiceQuestion{Options: []fantasy.ChoiceOption{{Name: "asset"}}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			call := textCall(map[string]fantasy.Question{"q": tt.question})
			call.Input = []fantasy.MessagePart{fantasy.TextPart{Text: tt.state}}
			call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{StructuredState: new(true), Assets: map[string]fantasy.FilePart{tt.key: pngPart("named")}})
			requireInvalidCall(t, call, fmt.Sprintf("asset %q is not referenced", tt.key))
		})
	}
}

func TestDecide_OverlappingAssetMatches(t *testing.T) {
	call := noulCall()
	call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{Assets: map[string]fantasy.FilePart{"ab": pngPart("first"), "bc": pngPart("second")}})
	call.Input[0] = fantasy.TextPart{Text: "abc"}
	requireInvalidCall(t, call, `asset "bc" is not referenced`)

	call.Input[0] = fantasy.TextPart{Text: "abc bc"}
	model, server := newTestModel(t, answerAll)
	_, err := model.Decide(t.Context(), call)
	require.NoError(t, err)
	require.Len(t, server.last(t).parts, 3)
}

func TestDecide_AssetInFinalState(t *testing.T) {
	call := noulCall()
	call.Input = []fantasy.MessagePart{fantasy.TextPart{Text: "before"}, pngPart("input"), fantasy.TextPart{Text: "after"}}
	call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{Assets: map[string]fantasy.FilePart{"before\n\n\n\nafter": pngPart("named")}})
	requireInvalidCall(t, call, "not referenced")
}

func TestDecide_ReferenceBytes(t *testing.T) {
	assets := map[string]fantasy.FilePart{}
	var keys []string
	for i := range 64 {
		key := fmt.Sprintf("%02d%s", i, strings.Repeat("x", 1022))
		assets[key] = pngPart("x")
		keys = append(keys, key)
	}
	call := noulCall()
	call.ProviderOptions = NewDecisionProviderOptions(&DecisionProviderOptions{Assets: assets})
	call.Input = []fantasy.MessagePart{fantasy.TextPart{Text: strings.Join(keys, " ")}}
	model, _ := newTestModel(t, answerAll)
	_, err := model.Decide(t.Context(), call)
	require.NoError(t, err)
	call.Input = append(call.Input, pngPart("another"))
	requireInvalidCall(t, call, "65536")
}

func TestDecide_Canceled(t *testing.T) {
	t.Parallel()

	t.Run("before the request", func(t *testing.T) {
		t.Parallel()

		called := false
		model := modelWithClient(t, func(r *http.Request) (*http.Response, error) {
			called = true
			return nil, r.Context().Err()
		})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := model.Decide(ctx, noulCall())
		require.Equal(t, context.Canceled, err)
		require.False(t, called)
		var providerErr *fantasy.ProviderError
		require.False(t, errors.As(err, &providerErr), "a cancellation is not a provider error")
	})

	t.Run("while waiting for the response", func(t *testing.T) {
		t.Parallel()

		started := make(chan struct{})
		model, _ := newTestModel(t, func(_ http.ResponseWriter, r *http.Request) {
			close(started)
			<-r.Context().Done()
		})
		ctx, cancel := context.WithCancel(t.Context())
		go func() {
			<-started
			cancel()
		}()

		_, err := model.Decide(ctx, noulCall())
		require.ErrorIs(t, err, context.Canceled)
		var providerErr *fantasy.ProviderError
		require.False(t, errors.As(err, &providerErr), "a cancellation is not a provider error")
	})
}
