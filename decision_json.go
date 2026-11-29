package fantasy

import (
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"errors"
	"fmt"
)

func init() {
	RegisterQuestionType(QuestionTypeNoul, decodeBuiltinQuestion[NoulQuestion])
	RegisterQuestionType(QuestionTypeChoice, decodeBuiltinQuestion[ChoiceQuestion])
	RegisterQuestionType(QuestionTypeScore, decodeBuiltinQuestion[ScoreQuestion])
	RegisterAnswerType(QuestionTypeNoul, decodeNoulAnswer)
	RegisterAnswerType(QuestionTypeChoice, decodeChoiceAnswer)
	RegisterAnswerType(QuestionTypeScore, decodeScoreAnswer)
	RegisterAnswerType(AnswerTypeRefusal, decodeRefusalAnswer)
}

func decodeBuiltinQuestion[T Question](data []byte) (Question, error) {
	var q T
	err := json.Unmarshal(data, &q)
	return q, err
}

func decodeNoulAnswer(data []byte) (Answer, error) {
	var wire struct {
		NoulAnswer
		Probability *float64 `json:"probability"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, err
	}
	if wire.Probability == nil {
		return nil, invalidArgument("probability must not be missing or null")
	}
	wire.NoulAnswer.Probability = *wire.Probability
	return wire.NoulAnswer, nil
}

func decodeChoiceAnswer(data []byte) (Answer, error) {
	var wire struct {
		ChoiceAnswer
		Choice *string `json:"choice"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, err
	}
	if wire.Choice == nil {
		return nil, invalidArgument("choice must not be missing or null")
	}
	wire.ChoiceAnswer.Choice = *wire.Choice
	return wire.ChoiceAnswer, nil
}

func decodeScoreAnswer(data []byte) (Answer, error) {
	var wire struct {
		ScoreAnswer
		Score *float64 `json:"score"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return nil, err
	}
	if wire.Score == nil {
		return nil, invalidArgument("score must not be missing or null")
	}
	wire.ScoreAnswer.Score = *wire.Score
	return wire.ScoreAnswer, nil
}

func decodeRefusalAnswer(data []byte) (Answer, error) {
	var a RefusalAnswer
	err := json.Unmarshal(data, &a)
	return a, err
}

type decisionTextJSON struct{ Text }

type structuredTextJSON struct {
	JSON json.RawMessage `json:"json"`
}

func (t decisionTextJSON) MarshalJSON() ([]byte, error) {
	if nilOrNilPointer(t.Text) {
		return []byte("null"), nil
	}
	if structured, ok := t.Text.(StructuredText); ok {
		value, err := structured.DecisionValue()
		if err != nil {
			return nil, err
		}
		return json.Marshal(structuredTextJSON{value})
	}
	return RenderValue(t.Text)
}

func (t *decisionTextJSON) UnmarshalJSON(data []byte) error {
	if jsontext.Value(data).Kind() == '{' {
		var value structuredTextJSON
		if err := jsonv2.Unmarshal(data, &value, jsonv2.RejectUnknownMembers(true)); err != nil {
			return err
		}
		if value.JSON == nil {
			return errors.New("structured text must contain a json member")
		}
		t.Text = JSONText(value.JSON)
		return nil
	}
	var value *String
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	t.Text = nil
	if value != nil {
		t.Text = *value
	}
	return nil
}

type choiceOptionJSON struct {
	Name        string           `json:"name"`
	Description decisionTextJSON `json:"description"`
}

func (o ChoiceOption) MarshalJSON() ([]byte, error) {
	return json.Marshal(choiceOptionJSON{o.Name, decisionTextJSON{o.Description}})
}

func (o *ChoiceOption) UnmarshalJSON(data []byte) error {
	var wire choiceOptionJSON
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*o = ChoiceOption{Name: wire.Name, Description: wire.Description.Text}
	return nil
}

type choiceQuestionJSON struct {
	Instructions decisionTextJSON `json:"instructions"`
	Options      []ChoiceOption   `json:"options"`
}

func (q ChoiceQuestion) MarshalJSON() ([]byte, error) {
	return json.Marshal(choiceQuestionJSON{decisionTextJSON{q.Instructions}, q.Options})
}

func (q *ChoiceQuestion) UnmarshalJSON(data []byte) error {
	var wire choiceQuestionJSON
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*q = ChoiceQuestion{Instructions: wire.Instructions.Text, Options: wire.Options}
	return nil
}

type scoreLevelJSON struct {
	Label       string           `json:"label"`
	Description decisionTextJSON `json:"description"`
}

func (l ScoreLevel) MarshalJSON() ([]byte, error) {
	return json.Marshal(scoreLevelJSON{l.Label, decisionTextJSON{l.Description}})
}

func (l *ScoreLevel) UnmarshalJSON(data []byte) error {
	var wire scoreLevelJSON
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*l = ScoreLevel{Label: wire.Label, Description: wire.Description.Text}
	return nil
}

type scoreQuestionJSON struct {
	Instructions decisionTextJSON `json:"instructions"`
	Levels       []ScoreLevel     `json:"levels"`
}

func (q ScoreQuestion) MarshalJSON() ([]byte, error) {
	return json.Marshal(scoreQuestionJSON{decisionTextJSON{q.Instructions}, q.Levels})
}

func (q *ScoreQuestion) UnmarshalJSON(data []byte) error {
	var wire scoreQuestionJSON
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*q = ScoreQuestion{Instructions: wire.Instructions.Text, Levels: wire.Levels}
	return nil
}

type noulQuestionJSON struct {
	Instructions     decisionTextJSON `json:"instructions"`
	TrueDescription  decisionTextJSON `json:"true_description"`
	FalseDescription decisionTextJSON `json:"false_description"`
}

func (q NoulQuestion) MarshalJSON() ([]byte, error) {
	return json.Marshal(noulQuestionJSON{
		Instructions:     decisionTextJSON{q.Instructions},
		TrueDescription:  decisionTextJSON{q.TrueDescription},
		FalseDescription: decisionTextJSON{q.FalseDescription},
	})
}

func (q *NoulQuestion) UnmarshalJSON(data []byte) error {
	var wire noulQuestionJSON
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*q = NoulQuestion{
		Instructions:     wire.Instructions.Text,
		TrueDescription:  wire.TrueDescription.Text,
		FalseDescription: wire.FalseDescription.Text,
	}
	return nil
}

type decisionValueJSON[T any] struct {
	Type QuestionType `json:"type"`
	Data T            `json:"data"`
}

type rawDecisionValues map[string]decisionValueJSON[json.RawMessage]

func wrapDecisionValues[T interface{ GetType() QuestionType }](values map[string]T, kind string) (map[string]decisionValueJSON[T], error) {
	if values == nil {
		return nil, nil
	}
	wrapped := make(map[string]decisionValueJSON[T], len(values))
	for name, v := range values {
		if nilOrNilPointer(v) {
			return nil, invalidArgument("%s %q is nil", kind, name)
		}
		wrapped[name] = decisionValueJSON[T]{Type: v.GetType(), Data: v}
	}
	return wrapped, nil
}

func decodeDecisionValues[T any](raw rawDecisionValues, kind string, decode func(QuestionType, []byte) (T, error)) (map[string]T, error) {
	if raw == nil {
		return nil, nil
	}
	values := make(map[string]T, len(raw))
	for name, v := range raw {
		if len(v.Data) == 0 || string(v.Data) == "null" {
			return nil, fmt.Errorf("%s %q: data must not be missing or null", kind, name)
		}
		item, err := decode(v.Type, v.Data)
		if err != nil {
			return nil, fmt.Errorf("%s %q: %w", kind, name, err)
		}
		if nilOrNilPointer(item) {
			return nil, invalidArgument("%s %q: decoder for %q returned nil", kind, name, v.Type)
		}
		values[name] = item
	}
	return values, nil
}

func (c DecisionCall) MarshalJSON() ([]byte, error) {
	questions, err := wrapDecisionValues(c.Questions, "question")
	if err != nil {
		return nil, err
	}
	type plain DecisionCall
	return json.Marshal(struct {
		plain
		Questions map[string]decisionValueJSON[Question] `json:"questions"`
	}{plain(c), questions})
}

func (c *DecisionCall) UnmarshalJSON(data []byte) error {
	var wire struct {
		Input           rawMessageParts   `json:"input"`
		Questions       rawDecisionValues `json:"questions"`
		ProviderOptions ProviderOptions   `json:"provider_options"`
	}
	if err := jsonv2.Unmarshal(data, &wire, json.DefaultOptionsV1(), jsontext.AllowDuplicateNames(false)); err != nil {
		return err
	}
	input, err := wire.Input.decode()
	if err != nil {
		return err
	}
	questions, err := decodeDecisionValues(wire.Questions, "question", decodeQuestion)
	if err != nil {
		return err
	}
	c.Input = input
	c.Questions = questions
	c.ProviderOptions = wire.ProviderOptions
	return nil
}

func (r DecisionResponse) MarshalJSON() ([]byte, error) {
	answers, err := wrapDecisionValues(r.Answers, "answer")
	if err != nil {
		return nil, err
	}
	type plain DecisionResponse
	return json.Marshal(struct {
		plain
		Answers map[string]decisionValueJSON[Answer] `json:"answers"`
	}{plain(r), answers})
}

func (r *DecisionResponse) UnmarshalJSON(data []byte) error {
	var wire struct {
		Answers          rawDecisionValues `json:"answers"`
		Model            string            `json:"model"`
		Usage            Usage             `json:"usage"`
		Warnings         rawWarnings       `json:"warnings"`
		ProviderMetadata rawProviderData   `json:"provider_metadata"`
	}
	if err := jsonv2.Unmarshal(data, &wire, json.DefaultOptionsV1(), jsontext.AllowDuplicateNames(false)); err != nil {
		return err
	}
	answers, err := decodeDecisionValues(wire.Answers, "answer", decodeAnswer)
	if err != nil {
		return err
	}
	metadata, err := wire.ProviderMetadata.metadata()
	if err != nil {
		return err
	}
	warnings, err := wire.Warnings.decode()
	if err != nil {
		return err
	}
	*r = DecisionResponse{
		Model:            wire.Model,
		Answers:          answers,
		Usage:            wire.Usage,
		Warnings:         warnings,
		ProviderMetadata: metadata,
	}
	return nil
}
