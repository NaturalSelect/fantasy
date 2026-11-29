package typesafe

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func allQuestionsCall() fantasy.DecisionCall {
	return fantasy.DecisionCall{
		Input: []fantasy.MessagePart{fantasy.TextPart{Text: "an email"}, pngPart("logo")},
		Questions: map[string]fantasy.Question{
			"tone": fantasy.ChoiceQuestion{
				Instructions: fantasy.String("What is the tone?"),
				Options:      []fantasy.ChoiceOption{{Name: "angry"}, {Name: "calm"}, {Name: "excited"}},
			},
			"urgency": fantasy.ScoreQuestion{
				Instructions: fantasy.String("How urgent?"),
				Levels: []fantasy.ScoreLevel{
					{Label: "Can wait", Description: fantasy.String("no rush")},
					{Label: "Soon"},
					{Label: "Now", Description: fantasy.String("drop everything")},
				},
			},
			"spam": fantasy.NoulQuestion{Instructions: fantasy.String("Is it spam?")},
			"logo": BoxQuestion{Instructions: fantasy.String("Find the logo")},
		},
	}
}

func TestDecide_Answers(t *testing.T) {
	t.Parallel()

	t.Run("all question types", func(t *testing.T) {
		t.Parallel()

		model, _ := newTestModel(t, respond(http.StatusOK, `{
			"model": "jev-1.14.0",
			"answers": {
				"tone": {"type": "choice", "choice": "calm", "confidence": 0.7, "probabilities": {"angry": 0.15, "calm": 0.8, "excited": 0.05}},
				"urgency": {
					"type": "score", "score": 1.7, "confidence": 0.55,
					"legend": {"0": "server zero", "1": "server one", "2": "server two"},
					"probabilities": {"0": 0.1, "1": 0.1, "2": 0.8}
				},
				"spam": {"type": "noul", "noul": 0.98},
				"logo": {"type": "box", "box": {"top": 0.2, "bottom": 0.66, "left": 0.19, "right": 0.68}, "confidence": null}
			},
			"usage": {"input_tokens": 120, "output_tokens": 12}
		}`, "Content-Type", "application/json", "X-Typesafe-Request-Id", "req_123"))

		response, err := model.Decide(t.Context(), allQuestionsCall())
		require.NoError(t, err)

		require.Equal(t, "jev-1.14.0", response.Model)
		require.Len(t, response.Answers, 4)
		require.Empty(t, response.Warnings)

		confidence := 0.7
		require.Equal(t, fantasy.ChoiceAnswer{
			Choice:        "calm",
			Probabilities: map[string]float64{"angry": 0.15, "calm": 0.8, "excited": 0.05},
			Confidence:    &confidence,
		}, response.Answers["tone"])

		confidence = 0.55
		require.Equal(t, fantasy.ScoreAnswer{
			Score:         1.7,
			Probabilities: map[int]float64{0: 0.1, 1: 0.1, 2: 0.8},
			Legend:        map[int]string{0: "Can wait", 1: "Soon", 2: "Now"},
			Confidence:    &confidence,
		}, response.Answers["urgency"])

		require.Equal(t, fantasy.NoulAnswer{Probability: 0.98}, response.Answers["spam"])

		box, ok := fantasy.AsAnswer[BoxAnswer](response.Answers["logo"])
		require.True(t, ok)
		require.Equal(t, BoxAnswer{Top: 0.2, Bottom: 0.66, Left: 0.19, Right: 0.68}, box)

		noul, ok := response.Noul("spam")
		require.True(t, ok)
		require.Equal(t, 0.98, noul.Probability)
		choice, ok := response.Choice("tone")
		require.True(t, ok)
		require.Equal(t, "calm", choice.Choice)
		score, ok := response.Score("urgency")
		require.True(t, ok)
		require.Equal(t, 1.7, score.Score)
	})

	t.Run("noul has no confidence", func(t *testing.T) {
		t.Parallel()

		model, _ := newTestModel(t, respond(http.StatusOK, `{"model":"jev-latest","usage":{"input_tokens":0,"output_tokens":0},"answers":{"q":{"type":"noul","noul":0.98,"confidence":0.7}}}`))
		response, err := model.Decide(t.Context(), noulCall())
		require.NoError(t, err)

		noul, ok := response.Noul("q")
		require.True(t, ok)
		require.Nil(t, noul.Confidence)
		require.Equal(t, "jev-latest", response.Model, "an alias is passed through")
	})

	t.Run("box confidence", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name       string
			confidence string
			want       *float64
		}{
			{name: "null", confidence: `"confidence": null`, want: nil},
			{name: "number", confidence: `"confidence": 0.4`, want: new(0.4)},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				model, _ := newTestModel(t, respond(http.StatusOK,
					`{"model":"m","usage":{"input_tokens":0,"output_tokens":0},"answers":{"q":{"type":"box","box":{"top":0,"bottom":1,"left":0,"right":1},`+tt.confidence+`}}}`))
				call := imageCall(BoxQuestion{})
				response, err := model.Decide(t.Context(), call)
				require.NoError(t, err)

				box, ok := fantasy.AsAnswer[BoxAnswer](response.Answers["q"])
				require.True(t, ok)
				require.Equal(t, tt.want, box.Confidence)
			})
		}
	})

	t.Run("usage", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name    string
			usage   string
			want    fantasy.Usage
			wantErr string
		}{
			{name: "max total", usage: `"usage":{"input_tokens":9223372036854775806,"output_tokens":1}`, want: fantasy.Usage{InputTokens: 9223372036854775806, OutputTokens: 1, TotalTokens: 9223372036854775807}},
			{name: "both counts", usage: `"usage":{"input_tokens":120,"output_tokens":12}`, want: fantasy.Usage{InputTokens: 120, OutputTokens: 12, TotalTokens: 132}},
			{name: "explicit zeros", usage: `"usage":{"input_tokens":0,"output_tokens":0}`, want: fantasy.Usage{}},
			{name: "usage missing", wantErr: "response must have usage"},
			{name: "usage null", usage: `"usage":null`, wantErr: "response must have usage"},
			{name: "input null", usage: `"usage":{"input_tokens":null,"output_tokens":7}`, wantErr: "usage must have input_tokens"},
			{name: "input missing", usage: `"usage":{"output_tokens":7}`, wantErr: "usage must have input_tokens"},
			{name: "output null", usage: `"usage":{"input_tokens":5,"output_tokens":null}`, wantErr: "usage must have output_tokens"},
			{name: "output missing", usage: `"usage":{"input_tokens":5}`, wantErr: "usage must have output_tokens"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				body := `{"model":"m","answers":{"q":{"type":"noul","noul":0.1}}`
				if tt.usage != "" {
					body += "," + tt.usage
				}
				model, _ := newTestModel(t, respond(http.StatusOK, body+"}"))
				response, err := model.Decide(t.Context(), noulCall())
				if tt.wantErr != "" {
					var invalid *fantasy.Error
					require.ErrorAs(t, err, &invalid)
					require.Equal(t, "invalid response", invalid.Title)
					require.Equal(t, tt.wantErr, invalid.Message)
					require.Nil(t, response)
					return
				}
				require.NoError(t, err)
				require.Equal(t, tt.want, response.Usage)
			})
		}
	})

	t.Run("request id metadata", func(t *testing.T) {
		t.Parallel()

		body := `{"model":"m","usage":{"input_tokens":0,"output_tokens":0},"answers":{"q":{"type":"noul","noul":0.1}}}`

		model, _ := newTestModel(t, respond(http.StatusOK, body, "x-typesafe-request-id", "req_abc"))
		response, err := model.Decide(t.Context(), noulCall())
		require.NoError(t, err)
		require.Equal(t, fantasy.ProviderMetadata{Name: &ProviderMetadata{RequestID: "req_abc"}}, response.ProviderMetadata)

		model, _ = newTestModel(t, respond(http.StatusOK, body))
		response, err = model.Decide(t.Context(), noulCall())
		require.NoError(t, err)
		require.Empty(t, response.ProviderMetadata, "no metadata entry without a request id")
	})

	t.Run("extra answers are ignored", func(t *testing.T) {
		t.Parallel()

		provider, _ := newTestProvider(t, respond(http.StatusOK,
			`{"usage":{"input_tokens":0,"output_tokens":0},"answers":{"q":{"type":"noul","noul":0.1},"unasked":{"type":"unknown"}}}`))
		model, err := provider.DecisionModel(t.Context(), "requested-alias")
		require.NoError(t, err)
		response, err := model.Decide(t.Context(), noulCall())
		require.NoError(t, err)
		require.Equal(t, map[string]fantasy.Answer{"q": fantasy.NoulAnswer{Probability: 0.1}}, response.Answers)
		require.Equal(t, model.Model(), response.Model)
	})
}

func TestBoxEdges(t *testing.T) {
	t.Parallel()

	for _, edge := range []string{"top", "bottom", "left", "right"} {
		for name, value := range map[string]string{"missing": "", "null": "null", "negative": "-0.1", "above one": "1.1", "overflow": "1e1000"} {
			t.Run(edge+"/"+name, func(t *testing.T) {
				edges := map[string]json.RawMessage{"top": []byte("0"), "bottom": []byte("1"), "left": []byte("0"), "right": []byte("1")}
				if value == "" {
					delete(edges, edge)
				} else {
					edges[edge] = []byte(value)
				}
				box, err := json.Marshal(edges)
				require.NoError(t, err)
				requireInvalidAnswer(t, BoxQuestion{}, `{"type":"box","confidence":null,"box":`+string(box)+`}`)
			})
		}
	}
	for name, box := range map[string]string{
		"inverted vertically":   `{"top":1,"bottom":0,"left":0,"right":1}`,
		"inverted horizontally": `{"top":0,"bottom":1,"left":1,"right":0}`,
		"zero height":           `{"top":0,"bottom":0,"left":0,"right":1}`,
		"zero width":            `{"top":0,"bottom":1,"left":1,"right":1}`,
	} {
		t.Run(name, func(t *testing.T) {
			requireInvalidAnswer(t, BoxQuestion{}, `{"type":"box","confidence":null,"box":`+box+`}`)
		})
	}
	for name, field := range map[string]string{"missing": "", "negative": `,"confidence":-0.1`, "above one": `,"confidence":2`} {
		t.Run("confidence/"+name, func(t *testing.T) {
			requireInvalidAnswer(t, BoxQuestion{}, `{"type":"box","box":{"top":0,"bottom":1,"left":0,"right":1}`+field+`}`)
		})
	}
}

func requireInvalidAnswer(t *testing.T, q fantasy.Question, answer string) {
	t.Helper()
	got, err := toAnswer("q", q, []byte(answer))
	var invalid *fantasy.Error
	require.ErrorAs(t, err, &invalid)
	require.Equal(t, "invalid response", invalid.Title)
	require.Nil(t, got)
}

func TestAnswerMatchesQuestion(t *testing.T) {
	t.Parallel()
	choice := fantasy.ChoiceQuestion{Options: []fantasy.ChoiceOption{{Name: "a"}, {Name: "b"}}}
	score := fantasy.ScoreQuestion{Levels: []fantasy.ScoreLevel{{Label: "low"}, {Label: "high"}}}
	for _, tt := range []struct {
		name     string
		question fantasy.Question
		answer   string
	}{
		{"choice missing confidence", choice, `{"type":"choice","choice":"a","probabilities":{"a":1,"b":0}}`},
		{"choice confidence null", choice, `{"type":"choice","choice":"a","confidence":null,"probabilities":{"a":1,"b":0}}`},
		{"choice confidence above one", choice, `{"type":"choice","choice":"a","confidence":2,"probabilities":{"a":1,"b":0}}`},
		{"choice missing probabilities", choice, `{"type":"choice","choice":"a","confidence":1}`},
		{"choice missing option", choice, `{"type":"choice","choice":"a","confidence":1,"probabilities":{"a":1}}`},
		{"duplicate choice probability", choice, `{"type":"choice","choice":"a","confidence":1,"probabilities":{"a":1,"a":1,"b":0}}`},
		{"score missing confidence", score, `{"type":"score","score":0,"probabilities":{"0":1,"1":0}}`},
		{"score negative confidence", score, `{"type":"score","score":0,"confidence":-1,"probabilities":{"0":1,"1":0}}`},
		{"score null probabilities", score, `{"type":"score","score":0,"confidence":1,"probabilities":null}`},
		{"score missing level", score, `{"type":"score","score":0,"confidence":1,"probabilities":{"0":1}}`},
		{"unknown winner", choice, `{"type":"choice","choice":"other","confidence":1,"probabilities":{"a":1,"b":0}}`},
		{"unknown option", choice, `{"type":"choice","choice":"a","confidence":1,"probabilities":{"a":1,"other":0}}`},
		{"null choice probability", choice, `{"type":"choice","choice":"a","probabilities":{"b":null}}`},
		{"choice probability above one", choice, `{"type":"choice","choice":"a","probabilities":{"b":1.1}}`},
		{"choice probability overflow", choice, `{"type":"choice","choice":"a","probabilities":{"b":1e1000}}`},
		{"negative noul", fantasy.NoulQuestion{}, `{"type":"noul","noul":-0.1}`},
		{"noul above one", fantasy.NoulQuestion{}, `{"type":"noul","noul":1.2}`},
		{"noul overflow", fantasy.NoulQuestion{}, `{"type":"noul","noul":1e1000}`},
		{"negative score", score, `{"type":"score","score":-0.1}`},
		{"above highest score", score, `{"type":"score","score":1.1}`},
		{"negative level", score, `{"type":"score","score":0,"probabilities":{"-1":0}}`},
		{"level not requested", score, `{"type":"score","score":0,"probabilities":{"2":0}}`},
		{"level alias", score, `{"type":"score","score":0,"confidence":1,"probabilities":{"01":1,"1":0}}`},
		{"unpaired level alias", score, `{"type":"score","score":0,"probabilities":{"+1":1}}`},
		{"duplicate level", score, `{"type":"score","score":0,"confidence":1,"probabilities":{"0":1,"1":1,"1":0}}`},
		{"null score probability", score, `{"type":"score","score":0,"probabilities":{"0":null}}`},
		{"negative score probability", score, `{"type":"score","score":0,"probabilities":{"0":-0.1}}`},
	} {
		t.Run(tt.name, func(t *testing.T) { requireInvalidAnswer(t, tt.question, tt.answer) })
	}
	got, err := toAnswer("q", choice, []byte(`{"type":"choice","choice":"a","confidence":0,"probabilities":{"a":0.5,"b":0.5}}`))
	require.NoError(t, err)
	require.Equal(t, fantasy.ChoiceAnswer{Choice: "a", Confidence: new(0.0), Probabilities: map[string]float64{"a": 0.5, "b": 0.5}}, got)
	got, err = toAnswer("q", score, []byte(`{"type":"score","score":0.5,"confidence":0,"probabilities":{"0":0.5,"1":0.499},"legend":{"0":[],"1":{"example":1}}}`))
	require.NoError(t, err)
	require.Equal(t, fantasy.ScoreAnswer{Score: 0.5, Confidence: new(0.0), Probabilities: map[int]float64{0: 0.5, 1: 0.499}, Legend: map[int]string{0: "low", 1: "high"}}, got)
}

func TestAnswerConsistency(t *testing.T) {
	choice := fantasy.ChoiceQuestion{Options: []fantasy.ChoiceOption{{Name: "a"}, {Name: "b"}}}
	score := fantasy.ScoreQuestion{Levels: []fantasy.ScoreLevel{{Label: "low"}, {Label: "high"}}}
	const choiceAnswer = `{"type":"choice","choice":"a","confidence":1,"probabilities":{"a":1,"b":0}}`
	const scoreAnswer = `{"type":"score","score":0,"confidence":1,"probabilities":{"0":1,"1":0},"legend":{"0":"low","1":"high"}}`
	for _, tt := range []struct {
		name                 string
		q                    fantasy.Question
		base, from, to, want string
	}{
		{"choice winner", choice, choiceAnswer, `"choice":"a"`, `"choice":"b"`, "does not have the highest probability"},
		{"choice total", choice, choiceAnswer, `"a":1`, `"a":0.5`, "probabilities must sum to approximately 1"},
		{"score total", score, scoreAnswer, `"1":0`, `"1":1`, "probabilities must sum to approximately 1"},
		{"score mean", score, scoreAnswer, `"score":0`, `"score":1`, "score does not match the probability-weighted average"},
		{"legend missing", score, scoreAnswer, `,"legend":{"0":"low","1":"high"}`, ``, "legend entry for every level"},
		{"legend null", score, scoreAnswer, `{"0":"low","1":"high"}`, `null`, "legend entry for every level"},
		{"legend missing key", score, scoreAnswer, `,"1":"high"`, ``, "legend entry for every level"},
		{"legend extra key", score, scoreAnswer, `"1":"high"`, `"1":"high","2":"extra"`, "legend entry for every level"},
		{"legend wrong key", score, scoreAnswer, `"1":"high"`, `"01":"high"`, "legend entry for every level"},
		{"legend boolean", score, scoreAnswer, `"high"`, `true`, "legend level 1 must be a string, object, or array"},
		{"legend number", score, scoreAnswer, `"high"`, `7`, "legend level 1 must be a string, object, or array"},
		{"legend null value", score, scoreAnswer, `"high"`, `null`, "legend level 1 must be a string, object, or array"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			raw := strings.Replace(tt.base, tt.from, tt.to, 1)
			_, err := toAnswer("q", tt.q, []byte(raw))
			var invalid *fantasy.Error
			require.ErrorAs(t, err, &invalid)
			require.Equal(t, "invalid response", invalid.Title)
			require.Contains(t, invalid.Message, tt.want)
		})
	}
}

func TestDecide_InvalidResponse(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		call fantasy.DecisionCall
		body string
		want string
	}{
		{name: "duplicate answer", call: noulCall(), body: `{"answers":{"q":{"type":"noul","noul":0},"\u0071":{"type":"noul","noul":1}}}`, want: "duplicate"},
		{name: "duplicate answer field", call: noulCall(), body: `{"answers":{"q":{"type":"noul","noul":0,"noul":1}}}`, want: "duplicate"},
		{name: "usage overflow", call: noulCall(), body: `{"answers":{"q":{"type":"noul","noul":1}},"usage":{"input_tokens":9223372036854775807,"output_tokens":1}}`, want: "usage"},
		{name: "negative input usage", call: noulCall(), body: `{"answers":{"q":{"type":"noul","noul":1}},"usage":{"input_tokens":-1,"output_tokens":0}}`, want: "nonnegative"},
		{name: "negative output usage", call: noulCall(), body: `{"answers":{"q":{"type":"noul","noul":1}},"usage":{"input_tokens":0,"output_tokens":-1}}`, want: "nonnegative"},
		{name: "missing answer", call: noulCall(), body: `{"model":"m","answers":{}}`, want: `no answer for question "q"`},
		{name: "answers missing", call: noulCall(), body: `{"model":"m"}`, want: `no answer for question "q"`},
		{name: "null answer", call: noulCall(), body: `{"model":"m","answers":{"q":null}}`, want: `has type ""`},
		{name: "unknown type", call: noulCall(), body: `{"model":"m","answers":{"q":{"type":"banana","noul":0.5}}}`, want: `has type "banana", expected "noul"`},
		{name: "mismatched type", call: noulCall(), body: `{"model":"m","answers":{"q":{"type":"choice","choice":"a"}}}`, want: `has type "choice", expected "noul"`},
		{name: "refusal is not expected", call: noulCall(), body: `{"model":"m","answers":{"q":{"type":"refusal"}}}`, want: `has type "refusal"`},
		{name: "noul value missing", call: noulCall(), body: `{"model":"m","answers":{"q":{"type":"noul"}}}`, want: "no noul value"},
		{
			name: "choice missing",
			call: textCall(map[string]fantasy.Question{"q": fantasy.ChoiceQuestion{Options: []fantasy.ChoiceOption{{Name: "a"}}}}),
			body: `{"model":"m","answers":{"q":{"type":"choice"}}}`,
			want: "no choice",
		},
		{
			name: "score missing",
			call: textCall(map[string]fantasy.Question{"q": fantasy.ScoreQuestion{Levels: []fantasy.ScoreLevel{{Label: "a"}}}}),
			body: `{"model":"m","answers":{"q":{"type":"score"}}}`,
			want: "no score",
		},
		{
			name: "score level is not a number",
			call: textCall(map[string]fantasy.Question{"q": fantasy.ScoreQuestion{Levels: []fantasy.ScoreLevel{{Label: "a"}}}}),
			body: `{"model":"m","answers":{"q":{"type":"score","score":0,"probabilities":{"low":1}}}}`,
			want: `level "low"`,
		},
		{
			name: "box missing",
			call: imageCall(BoxQuestion{}),
			body: `{"model":"m","answers":{"q":{"type":"box"}}}`,
			want: "no box",
		},
		{name: "not json", call: noulCall(), body: `not json`, want: "decode response"},
		{name: "wrong field type", call: noulCall(), body: `{"model":"m","answers":{"q":{"type":"noul","noul":"high"}}}`, want: `answer "q"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			model, _ := newTestModel(t, respond(http.StatusOK, tt.body))
			response, err := model.Decide(t.Context(), tt.call)
			require.Nil(t, response)

			var fantasyErr *fantasy.Error
			require.ErrorAs(t, err, &fantasyErr)
			require.Equal(t, "invalid response", fantasyErr.Title)
			require.Contains(t, fantasyErr.Message, tt.want)
		})
	}
}
