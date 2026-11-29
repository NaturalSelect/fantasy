package fantasy

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

type customQuestion struct {
	Threshold int `json:"threshold"`
}

func (customQuestion) GetType() QuestionType { return "test.custom" }

type customAnswer struct {
	Result bool `json:"result"`
}

func (customAnswer) GetType() QuestionType { return "test.custom" }

func init() {
	for typ, v := range map[QuestionType]Question{"test.nil-value": nil, "test.nil-pointer": (*pointerDecisionValue)(nil)} {
		RegisterQuestionType(typ, func([]byte) (Question, error) { return v, nil })
		RegisterAnswerType(typ, func([]byte) (Answer, error) { return v, nil })
	}
	RegisterQuestionType("test.custom", func(data []byte) (Question, error) {
		var q customQuestion
		err := json.Unmarshal(data, &q)
		return q, err
	})
	RegisterAnswerType("test.custom", func(data []byte) (Answer, error) {
		var a customAnswer
		err := json.Unmarshal(data, &a)
		return a, err
	})
}

func TestDecisionCall_JSON(t *testing.T) {
	t.Parallel()

	want := validDecisionCall()
	want.Input = append(want.Input, FilePart{MediaType: "image/png", Data: []byte{42}})
	want.Input = append(want.Input, FileURLPart{URL: "gs://bucket/cat.png", MediaType: "image/png"})
	want.ProviderOptions = ProviderOptions{"test": new(roundTripProviderData("options"))}
	want.Questions["likely"] = NoulQuestion{
		Instructions:     String("likely?"),
		TrueDescription:  String("yes"),
		FalseDescription: String(""),
	}
	want.Questions["rating"] = ScoreQuestion{
		Instructions: String("rate"),
		Levels:       []ScoreLevel{{Label: "low"}, {Label: "high", Description: String("urgent")}},
	}
	require.Equal(t, want, roundTripJSON(t, want))
}

func TestDecisionResponse_JSON(t *testing.T) {
	t.Parallel()

	want := DecisionResponse{
		Model:    "test",
		Warnings: []CallWarning{{Message: "note", Tool: FunctionTool{Name: "tool"}}},
		Usage:    Usage{InputTokens: 4, OutputTokens: 2},
		Answers: map[string]Answer{
			"likely": NoulAnswer{Probability: 0.8, Confidence: new(0.0)},
			"tone":   ChoiceAnswer{Choice: "calm", Probabilities: map[string]float64{"calm": 0.9, "angry": 0.1}},
			"rating": ScoreAnswer{
				Score:         0.3,
				Probabilities: map[int]float64{0: 0.7, 1: 0.3},
				Legend:        map[int]string{0: "low", 1: "high"},
				Confidence:    new(0.91),
			},
			"declined":             RefusalAnswer{},
			"tone-with-confidence": ChoiceAnswer{Choice: "angry", Confidence: new(0.5)},
			"no-score-confidence":  ScoreAnswer{},
			"no-noul-confidence":   NoulAnswer{},
		},
	}
	for _, metadata := range []ProviderMetadata{nil, {}, {"test": new(roundTripProviderData("metadata"))}} {
		want.ProviderMetadata = metadata
		require.Equal(t, want, roundTripJSON(t, want))
	}
}

func TestDecisionJSON_RequiredAnswerFields(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		kind  QuestionType
		field string
		value string
		want  Answer
	}{
		{QuestionTypeNoul, "probability", `0`, NoulAnswer{Probability: 0}},
		{QuestionTypeChoice, "choice", `"calm"`, ChoiceAnswer{Choice: "calm"}},
		{QuestionTypeScore, "score", `0`, ScoreAnswer{Score: 0}},
	} {
		for _, input := range []struct {
			payload string
			want    Answer
		}{
			{`{}`, nil},
			{fmt.Sprintf(`{%q:null}`, tc.field), nil},
			{fmt.Sprintf(`{%q:%s}`, tc.field, tc.value), tc.want},
		} {
			t.Run(string(tc.kind)+"/"+input.payload, func(t *testing.T) {
				var r DecisionResponse
				data := fmt.Sprintf(`{"answers":{"result":{"type":%q,"data":%s}}}`, tc.kind, input.payload)
				err := json.Unmarshal([]byte(data), &r)
				if input.want == nil {
					require.ErrorContains(t, err, tc.field+" must not be missing or null")
					return
				}
				require.NoError(t, err)
				require.Equal(t, input.want, r.Answers["result"])
			})
		}
	}
}

func TestDecisionJSON_CustomTypes(t *testing.T) {
	t.Parallel()

	call := DecisionCall{Questions: map[string]Question{"q": customQuestion{Threshold: 17}}}
	encoded, err := json.Marshal(call)
	require.NoError(t, err)
	require.JSONEq(t, `{"input":null,"questions":{"q":{"type":"test.custom","data":{"threshold":17}}},"provider_options":null}`, string(encoded))
	require.Equal(t, call, roundTripJSON(t, call))

	response := DecisionResponse{Answers: map[string]Answer{"q": customAnswer{Result: true}}}
	encoded, err = json.Marshal(response)
	require.NoError(t, err)
	var raw struct {
		Answers json.RawMessage `json:"answers"`
	}
	require.NoError(t, json.Unmarshal(encoded, &raw))
	require.JSONEq(t, `{"q":{"type":"test.custom","data":{"result":true}}}`, string(raw.Answers))
	require.Equal(t, response, roundTripJSON(t, response))
}

func TestDecisionJSON_InvalidValues(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		field  string
		target any
		types  []string
	}{
		{"questions", new(DecisionCall), []string{"noul", "choice", "score", "test.custom"}},
		{"answers", new(DecisionResponse), []string{"noul", "choice", "score", "test.custom", "refusal"}},
	} {
		for _, typ := range tc.types {
			t.Run(tc.field+"/null/"+typ, func(t *testing.T) {
				data := fmt.Sprintf(`{%q:{"q":{"type":%q,"data":null}}}`, tc.field, typ)
				require.ErrorContains(t, json.Unmarshal([]byte(data), tc.target), "null")
			})
		}
		t.Run(tc.field+"/duplicate", func(t *testing.T) {
			data := fmt.Sprintf(`{%q:{"q":{"type":"noul","data":{}},"\u0071":{"type":"choice","data":{}}}}`, tc.field)
			require.ErrorContains(t, json.Unmarshal([]byte(data), tc.target), "duplicate")
		})
	}
}

func TestDecisionRegistry_RejectsMisuse(t *testing.T) {
	for _, tc := range []struct {
		name     string
		register func()
	}{
		{"nil question decoder", func() { RegisterQuestionType("test.nil", nil) }},
		{"nil answer decoder", func() { RegisterAnswerType("test.nil", nil) }},
		{"duplicate question", func() { RegisterQuestionType(QuestionTypeNoul, decodeBuiltinQuestion[ChoiceQuestion]) }},
		{"duplicate answer", func() { RegisterAnswerType(QuestionTypeNoul, decodeChoiceAnswer) }},
	} {
		t.Run(tc.name, func(t *testing.T) { require.Panics(t, tc.register) })
	}
	q, err := decodeQuestion(QuestionTypeNoul, []byte(`{}`))
	require.NoError(t, err)
	require.IsType(t, NoulQuestion{}, q)
	a, err := decodeAnswer(QuestionTypeNoul, []byte(`{"probability":0}`))
	require.NoError(t, err)
	require.IsType(t, NoulAnswer{}, a)
}

func TestDecisionJSON_NilDecoderResult(t *testing.T) {
	t.Parallel()

	for _, typ := range []string{"test.nil-value", "test.nil-pointer"} {
		for _, tc := range []struct {
			kind   string
			target any
		}{
			{"question", new(DecisionCall)},
			{"answer", new(DecisionResponse)},
		} {
			t.Run(tc.kind+"/"+typ, func(t *testing.T) {
				data := fmt.Sprintf(`{%q:{"result":{"type":%q,"data":{}}}}`, tc.kind+"s", typ)
				err := json.Unmarshal([]byte(data), tc.target)
				require.ErrorContains(t, err, fmt.Sprintf(`%s "result": decoder for %q returned nil`, tc.kind, typ))
			})
		}
	}
}

func TestDecisionJSON_MarshalNilValues(t *testing.T) {
	t.Parallel()

	for _, v := range []Question{nil, (*pointerDecisionValue)(nil)} {
		for _, tc := range []struct {
			kind  string
			value any
		}{
			{"question", DecisionCall{Questions: map[string]Question{"result": v}}},
			{"answer", DecisionResponse{Answers: map[string]Answer{"result": v}}},
		} {
			t.Run(fmt.Sprintf("%s/%T", tc.kind, v), func(t *testing.T) {
				_, err := json.Marshal(tc.value)
				require.ErrorContains(t, err, tc.kind+` "result" is nil`)
				var argErr *Error
				require.ErrorAs(t, err, &argErr)
				require.Equal(t, "invalid argument", argErr.Title)
			})
		}
	}
}

func TestDecisionJSON_UnknownTypes(t *testing.T) {
	t.Parallel()

	err := json.Unmarshal([]byte(`{"questions":{"q":{"type":"unregistered","data":{}}}}`), new(DecisionCall))
	require.ErrorContains(t, err, "unknown question type: unregistered")
	err = json.Unmarshal([]byte(`{"answers":{"q":{"type":"unregistered","data":{}}}}`), new(DecisionResponse))
	require.ErrorContains(t, err, "unknown answer type: unregistered")
}

func TestDecisionJSON_StructuredText(t *testing.T) {
	t.Parallel()

	check := func(text Text, want string) {
		t.Helper()
		require.IsType(t, JSONText(nil), text)
		value, err := text.(StructuredText).DecisionValue()
		require.NoError(t, err)
		require.Equal(t, want, string(value))
	}
	instructions := customStructuredText{String: "fallback", value: json.RawMessage(`{ "b": 9007199254740993, "a": true }`)}
	const want = `{"b":9007199254740993,"a":true}`

	choice := roundTripJSON(t, ChoiceQuestion{Instructions: instructions, Options: []ChoiceOption{{Description: JSONText([]string{"a", "b"})}}})
	check(choice.Instructions, want)
	check(choice.Options[0].Description, `["a","b"]`)

	score := roundTripJSON(t, ScoreQuestion{Instructions: instructions, Levels: []ScoreLevel{{Description: JSONText("low")}}})
	check(score.Instructions, want)
	check(score.Levels[0].Description, `"low"`)

	q := NoulQuestion{Instructions: instructions, TrueDescription: JSONText(true), FalseDescription: JSONText(nil)}
	encoded, err := json.Marshal(q)
	require.NoError(t, err)
	require.JSONEq(t, `{"instructions":{"json":`+want+`},"true_description":{"json":true},"false_description":{"json":null}}`, string(encoded))
	noul := roundTripJSON(t, q)
	check(noul.Instructions, want)
	check(noul.TrueDescription, `true`)
	check(noul.FalseDescription, `null`)
}

func TestDecisionJSON_LegacyText(t *testing.T) {
	t.Parallel()

	var q NoulQuestion
	require.NoError(t, json.Unmarshal([]byte(`{"instructions":"[1,2]"}`), &q))
	require.Equal(t, String(`[1,2]`), q.Instructions)
}

func TestDecisionJSON_InvalidText(t *testing.T) {
	t.Parallel()

	for _, text := range []string{`{}`, `{"json":1,"x":2}`, `{"JSON":1}`, `{"json":1,"json":2}`, `{"json":{"a":1,"a":2}}`, `[]`, `1`, `false`} {
		var q NoulQuestion
		require.Error(t, json.Unmarshal([]byte(`{"instructions":`+text+`}`), &q), text)
	}
}

func TestDecisionJSON_NilText(t *testing.T) {
	t.Parallel()

	for _, absent := range []Text{nil, (*String)(nil), (*customStructuredText)(nil)} {
		q := NoulQuestion{TrueDescription: absent, FalseDescription: String("")}
		encoded, err := json.Marshal(q)
		require.NoError(t, err)
		require.JSONEq(t, `{"instructions":null,"true_description":null,"false_description":""}`, string(encoded))
		require.Equal(t, NoulQuestion{FalseDescription: String("")}, roundTripJSON(t, q))
	}
}

func TestDecisionJSON_RenderError(t *testing.T) {
	t.Parallel()

	for _, q := range []Question{
		NoulQuestion{TrueDescription: failingText{}},
		ChoiceQuestion{Options: []ChoiceOption{{Description: failingText{}}}},
		ScoreQuestion{Levels: []ScoreLevel{{Description: failingText{}}}},
	} {
		_, err := json.Marshal(DecisionCall{Questions: map[string]Question{"q": q}})
		require.ErrorContains(t, err, "boom")
	}
}
