package typesafe

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/internal/httpheaders"
)

const (
	decisionPath = "/v1/systemone"

	imagesHeader      = "TypeSafe-Danger-Zone-Images"
	longContextHeader = "TypeSafe-Danger-Zone-Long-Context"
	requestIDHeader   = "x-typesafe-request-id"

	maxChoiceOptions = 255
	maxScoreLevels   = 10

	// NOTE: TypeSafe documents approximate probabilities without specifying a rounding precision.
	probabilityTolerance = 0.01

	maxErrorBodyBytes    = 1 << 20
	maxResponseBodyBytes = 8 << 20
)

type decisionModel struct {
	provider string
	modelID  string
	options  options
}

// Model implements fantasy.DecisionModel.
func (m *decisionModel) Model() string {
	return m.modelID
}

// Provider implements fantasy.DecisionModel.
func (m *decisionModel) Provider() string {
	return m.provider
}

// Decide implements fantasy.DecisionModel. It sends one request, without
// retries, and returns BoxAnswer next to the answers of the core question types.
func (m *decisionModel) Decide(ctx context.Context, call fantasy.DecisionCall) (*fantasy.DecisionResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	options, err := decisionProviderOptions(call)
	if err != nil {
		return nil, err
	}
	if options.StructuredState != nil && *options.StructuredState {
		for _, part := range call.Input {
			switch part.(type) {
			case fantasy.FilePart, *fantasy.FilePart:
				return nil, invalidArgumentf("structured state cannot contain file parts; use Assets for images")
			}
		}
		if len(call.Input) != 1 {
			return nil, invalidArgumentf("structured state must be exactly one TextPart")
		}
	}
	if err := call.Validate(); err != nil {
		return nil, err
	}
	request, err := m.buildRequest(call, options)
	if err != nil {
		return nil, err
	}
	body, contentType, err := request.encode()
	if err != nil {
		return nil, err
	}
	hasImages := len(request.Assets) > 0

	httpRequest, err := m.newHTTPRequest(ctx, call, options, body, contentType, hasImages)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	httpResponse, err := m.options.client.Do(httpRequest)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, transportError(err)
	}
	defer httpResponse.Body.Close()

	if httpResponse.StatusCode < http.StatusOK || httpResponse.StatusCode >= http.StatusMultipleChoices {
		// NOTE: Even an incomplete error body must not hide the status or retry headers.
		responseBody, _ := io.ReadAll(io.LimitReader(httpResponse.Body, maxErrorBodyBytes))
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		providerErr := toProviderErr(httpResponse, responseBody, httpRequest.URL.Redacted())
		if !hasImages {
			providerErr.RequestBody = body
		}
		return nil, providerErr
	}
	responseBody, err := io.ReadAll(io.LimitReader(httpResponse.Body, maxResponseBodyBytes+1))
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(responseBody) > maxResponseBodyBytes {
		return nil, invalidResponsef("response body exceeds %d bytes", maxResponseBodyBytes)
	}
	if err != nil {
		return nil, transportError(err)
	}
	return toDecisionResponse(call.Questions, responseBody, m.modelID, httpResponse.Header.Get(requestIDHeader))
}

func decisionProviderOptions(call fantasy.DecisionCall) (*DecisionProviderOptions, error) {
	v := call.ProviderOptions[Name]
	if v == nil {
		return &DecisionProviderOptions{}, nil
	}
	options, ok := v.(*DecisionProviderOptions)
	if !ok {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "typesafe provider options should be *typesafe.DecisionProviderOptions"}
	}
	if options == nil {
		return &DecisionProviderOptions{}, nil
	}
	return options, nil
}

func (m *decisionModel) newHTTPRequest(ctx context.Context, call fantasy.DecisionCall, options *DecisionProviderOptions, body []byte, contentType string, hasImages bool) (*http.Request, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, m.options.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "create request: " + err.Error(), Cause: err}
	}

	if m.options.apiKey != "" {
		request.Header.Set("Authorization", "Bearer "+m.options.apiKey)
	}
	defaultUA := httpheaders.DefaultUserAgent(fantasy.Version)
	for key, value := range httpheaders.ResolveHeaders(m.options.headers, m.options.userAgent, defaultUA) {
		request.Header.Set(key, value)
	}
	if ua, ok := httpheaders.CallUserAgent(call.UserAgent); ok {
		request.Header.Set("User-Agent", ua)
	}
	if headers, ok := httpheaders.CallHeaders(call.Headers); ok {
		for _, key := range slices.Sorted(maps.Keys(headers)) {
			request.Header.Set(key, headers[key])
		}
	}

	request.Header.Set("Content-Type", contentType)
	// NOTE: A box question requires an image, so the images header is needed exactly when there are assets.
	if hasImages {
		request.Header.Set(imagesHeader, "true")
	}
	if options.LongContext != nil && *options.LongContext {
		request.Header.Set(longContextHeader, "true")
	}
	return request, nil
}

func transportError(err error) error {
	if errors.Is(err, context.Canceled) {
		return err
	}
	return fantasy.WrapTransportError(err)
}

type wireRequest struct {
	Model     string                  `json:"model"`
	State     json.RawMessage         `json:"state"`
	Questions map[string]wireQuestion `json:"questions"`
	Assets    map[string]wireAsset    `json:"assets,omitempty"`
	uploads   []fantasy.FilePart
}

type wireAsset struct {
	Type string `json:"type"`
	Part string `json:"part"`
}

type wireQuestion struct {
	Type         fantasy.QuestionType `json:"type"`
	Instructions json.RawMessage      `json:"instructions,omitempty"`
	Criteria     any                  `json:"criteria,omitempty"`
}

type noulCriteria struct {
	True  json.RawMessage `json:"true,omitempty"`
	False json.RawMessage `json:"false,omitempty"`
}

type choiceCriterion struct {
	name        string
	description json.RawMessage
}

// NOTE: TypeSafe evaluates options in the given order and leans toward the
// first one, so the criteria cannot be a Go map, whose order is random.
type choiceCriteria []choiceCriterion

func (c choiceCriteria) MarshalJSON() ([]byte, error) {
	var out bytes.Buffer
	out.WriteByte('{')
	for i, criterion := range c {
		if i > 0 {
			out.WriteByte(',')
		}
		key, err := json.Marshal(criterion.name)
		if err != nil {
			return nil, err
		}
		value, err := json.Marshal(criterion.description)
		if err != nil {
			return nil, err
		}
		out.Write(key)
		out.WriteByte(':')
		out.Write(value)
	}
	out.WriteByte('}')
	return out.Bytes(), nil
}

func (m *decisionModel) buildRequest(call fantasy.DecisionCall, options *DecisionProviderOptions) (wireRequest, error) {
	segments := make([]string, len(call.Input))
	var images []int
	for i, part := range call.Input {
		if _, ok := fantasy.AsMessagePart[fantasy.FileURLPart](part); ok {
			return wireRequest{}, invalidArgumentf("input part %d: TypeSafe needs image bytes; use a file part or the Assets option", i)
		}
		if text, ok := fantasy.AsMessagePart[fantasy.TextPart](part); ok {
			segments[i] = text.Text
		} else {
			images = append(images, i)
		}
	}
	request := wireRequest{Model: m.modelID, Questions: make(map[string]wireQuestion, len(call.Questions))}
	if options.StructuredState != nil && *options.StructuredState {
		request.State = json.RawMessage(segments[0])
		switch jsontext.Value(request.State).Kind() {
		case '{', '[':
			if err := scanValue(request.State, maxValueDepth, nil); err != nil {
				return wireRequest{}, invalidArgumentf("structured state: %v", err)
			}
		default:
			return wireRequest{}, invalidArgumentf("structured state must be a JSON object or array")
		}
	} else {
		request.State, _ = json.Marshal(strings.Join(segments, "\n\n"))
	}
	hasImages := len(images) > 0 || len(options.Assets) > 0
	for _, name := range slices.Sorted(maps.Keys(call.Questions)) {
		question, err := buildQuestion(name, call.Questions[name], hasImages)
		if err != nil {
			return wireRequest{}, err
		}
		request.Questions[name] = question
	}
	if hasImages {
		if err := request.addImages(call.Input, segments, images, options.Assets); err != nil {
			return wireRequest{}, err
		}
	}
	return request, nil
}

func buildQuestion(name string, question fantasy.Question, hasImages bool) (wireQuestion, error) {
	switch q := question.(type) {
	case fantasy.NoulQuestion:
		return noulQuestion(name, q)
	case fantasy.ChoiceQuestion:
		return choiceQuestion(name, q)
	case fantasy.ScoreQuestion:
		return scoreQuestion(name, q)
	case BoxQuestion:
		if !hasImages {
			return wireQuestion{}, invalidArgumentf("question %q: a box question needs at least one image in Input or Assets", name)
		}
		return boxQuestion(name, q)
	default:
		return wireQuestion{}, &fantasy.Error{Title: "unsupported", Message: fmt.Sprintf("question %q: %T is not supported by typesafe", name, question)}
	}
}

func noulQuestion(name string, q fantasy.NoulQuestion) (wireQuestion, error) {
	var r textRenderer
	question := wireQuestion{Type: fantasy.QuestionTypeNoul, Instructions: r.optional(q.Instructions, 0)}
	criteria := noulCriteria{True: r.optional(q.TrueDescription, 1), False: r.optional(q.FalseDescription, 1)}
	if r.err != nil {
		return wireQuestion{}, invalidQuestion(name, r.err)
	}
	if len(criteria.True) != 0 || len(criteria.False) != 0 {
		question.Criteria = criteria
	}
	return question, nil
}

func choiceQuestion(name string, q fantasy.ChoiceQuestion) (wireQuestion, error) {
	if len(q.Options) > maxChoiceOptions {
		return wireQuestion{}, invalidArgumentf("question %q: a choice question has at most %d options, got %d", name, maxChoiceOptions, len(q.Options))
	}
	var r textRenderer
	criteria := make(choiceCriteria, len(q.Options))
	for i, option := range q.Options {
		criteria[i] = choiceCriterion{name: option.Name, description: r.optional(option.Description, 1)}
	}
	question := wireQuestion{Type: fantasy.QuestionTypeChoice, Instructions: r.optional(q.Instructions, 0), Criteria: criteria}
	if r.err != nil {
		return wireQuestion{}, invalidQuestion(name, r.err)
	}
	return question, nil
}

func scoreQuestion(name string, q fantasy.ScoreQuestion) (wireQuestion, error) {
	if len(q.Levels) > maxScoreLevels {
		return wireQuestion{}, invalidArgumentf("question %q: a score question has at most %d levels, got %d", name, maxScoreLevels, len(q.Levels))
	}
	var r textRenderer
	criteria := make([]json.RawMessage, len(q.Levels))
	for i, level := range q.Levels {
		criteria[i] = r.level(level)
	}
	question := wireQuestion{Type: fantasy.QuestionTypeScore, Instructions: r.optional(q.Instructions, 0), Criteria: criteria}
	if r.err != nil {
		return wireQuestion{}, invalidQuestion(name, r.err)
	}
	return question, nil
}

func boxQuestion(name string, q BoxQuestion) (wireQuestion, error) {
	instructions, err := q.instructions()
	if err != nil {
		return wireQuestion{}, invalidQuestion(name, err)
	}
	return wireQuestion{Type: QuestionTypeBox, Instructions: instructions}, nil
}

// textRenderer renders texts and keeps the first error, so that a question
// can be built without checking every text.
type textRenderer struct {
	err error
}

const maxValueDepth = 64

func scanValue(raw json.RawMessage, maxDepth int, visitString func(value string, isKey bool)) error {
	d := jsontext.NewDecoder(bytes.NewReader(raw))
	for {
		token, err := d.ReadToken()
		if err != nil {
			return err
		}
		switch token.Kind() {
		case '0':
			if _, err := token.Float(); err != nil {
				return err
			}
		case '"':
			if visitString != nil {
				kind, n := d.StackIndex(d.StackDepth())
				visitString(token.String(), kind == '{' && n%2 == 1)
			}
		}
		if depth := d.StackDepth(); maxDepth > 0 && depth > maxDepth {
			return fmt.Errorf("nesting depth exceeds %d", maxValueDepth)
		} else if depth == 0 {
			if _, err := d.ReadToken(); err != io.EOF {
				return errors.New("expected exactly one JSON value")
			}
			return nil
		}
	}
}

func renderEntry(t fantasy.Text, enclosingDepth int) (json.RawMessage, error) {
	raw, err := fantasy.RenderValue(t)
	if err != nil || raw == nil {
		return raw, err
	}
	if _, structured := t.(fantasy.StructuredText); structured {
		switch jsontext.Value(raw).Kind() {
		case '"', '{', '[', 'n':
			if err := scanValue(raw, maxValueDepth-enclosingDepth, nil); err != nil {
				return nil, err
			}
		default:
			return nil, errors.New("expected a JSON string, object, array or null")
		}
	}
	return raw, nil
}

func (r *textRenderer) optional(t fantasy.Text, enclosingDepth int) json.RawMessage {
	if r.err != nil {
		return nil
	}
	var raw json.RawMessage
	raw, r.err = renderEntry(t, enclosingDepth)
	if bytes.Equal(bytes.TrimSpace(raw), []byte(`""`)) {
		return nil
	}
	return raw
}

func (r *textRenderer) level(level fantasy.ScoreLevel) json.RawMessage {
	if r.err != nil {
		return nil
	}
	if _, structured := level.Description.(fantasy.StructuredText); structured {
		var value json.RawMessage
		value, r.err = fantasy.RenderValue(level.Description)
		if r.err != nil {
			return nil
		}
		if value != nil {
			r.err = scanValue(value, maxValueDepth-2, nil)
			if r.err != nil {
				return nil
			}
			entry, err := json.Marshal(struct {
				Label       string          `json:"label"`
				Description json.RawMessage `json:"description"`
			}{level.Label, value})
			r.err = err
			return entry
		}
	}
	var label string
	label, r.err = fantasy.RenderScoreLevel(level)
	if r.err != nil {
		return nil
	}
	value, _ := json.Marshal(label)
	return value
}

func invalidArgumentf(format string, args ...any) error {
	return &fantasy.Error{Title: "invalid argument", Message: fmt.Sprintf(format, args...)}
}

func invalidQuestion(name string, err error) error {
	return &fantasy.Error{Title: "invalid argument", Message: fmt.Sprintf("question %q: %v", name, err), Cause: err}
}

type wireResponse struct {
	Model   string                     `json:"model"`
	Answers map[string]json.RawMessage `json:"answers"`
	Usage   *struct {
		InputTokens  *int64 `json:"input_tokens"`
		OutputTokens *int64 `json:"output_tokens"`
	} `json:"usage"`
}

type wireAnswer struct {
	Type          fantasy.QuestionType       `json:"type"`
	Choice        *string                    `json:"choice"`
	Score         *float64                   `json:"score"`
	Noul          *float64                   `json:"noul"`
	Box           *wireBox                   `json:"box"`
	Confidence    wireConfidence             `json:"confidence"`
	Probabilities wireProbabilities          `json:"probabilities"`
	Legend        map[string]json.RawMessage `json:"legend"`
}

type wireConfidence struct {
	value   *float64
	present bool
}

func (c *wireConfidence) UnmarshalJSON(data []byte) error {
	c.present = true
	return jsonv2.Unmarshal(data, &c.value)
}

type wireBox struct {
	Top    *float64 `json:"top"`
	Bottom *float64 `json:"bottom"`
	Left   *float64 `json:"left"`
	Right  *float64 `json:"right"`
}

func inRange(v *float64, max float64) bool {
	return v != nil && *v >= 0 && *v <= max
}

type wireProbabilities map[string]float64

func (p *wireProbabilities) UnmarshalJSON(data []byte) error {
	var raw map[string]*float64
	if err := jsonv2.Unmarshal(data, &raw); err != nil {
		return err
	}
	values := make(wireProbabilities, len(raw))
	for key, value := range raw {
		if !inRange(value, 1) {
			return fmt.Errorf("probability for %q must be a number in [0, 1]", key)
		}
		values[key] = *value
	}
	*p = values
	return nil
}

func toDecisionResponse(questions map[string]fantasy.Question, body []byte, modelID, requestID string) (*fantasy.DecisionResponse, error) {
	var wire wireResponse
	if err := jsonv2.Unmarshal(body, &wire); err != nil {
		return nil, &fantasy.Error{Title: "invalid response", Message: "decode response: " + err.Error(), Cause: err}
	}

	answers := make(map[string]fantasy.Answer, len(questions))
	for _, name := range slices.Sorted(maps.Keys(questions)) {
		raw, ok := wire.Answers[name]
		if !ok {
			return nil, invalidResponsef("no answer for question %q", name)
		}
		answer, err := toAnswer(name, questions[name], raw)
		if err != nil {
			return nil, err
		}
		answers[name] = answer
	}

	if wire.Usage == nil {
		return nil, invalidResponsef("response must have usage")
	}
	if wire.Usage.InputTokens == nil {
		return nil, invalidResponsef("usage must have input_tokens")
	}
	if wire.Usage.OutputTokens == nil {
		return nil, invalidResponsef("usage must have output_tokens")
	}
	input, output := *wire.Usage.InputTokens, *wire.Usage.OutputTokens
	if input < 0 || output < 0 || input > math.MaxInt64-output {
		return nil, invalidResponsef("usage token counts must be nonnegative and their total must fit in int64")
	}
	response := &fantasy.DecisionResponse{
		Model:   cmp.Or(wire.Model, modelID),
		Answers: answers,
		Usage: fantasy.Usage{
			InputTokens:  input,
			OutputTokens: output,
			TotalTokens:  input + output,
		},
	}
	if requestID != "" {
		response.ProviderMetadata = fantasy.ProviderMetadata{Name: &ProviderMetadata{RequestID: requestID}}
	}
	return response, nil
}

func toAnswer(name string, question fantasy.Question, raw json.RawMessage) (fantasy.Answer, error) {
	var wire wireAnswer
	if err := jsonv2.Unmarshal(raw, &wire); err != nil {
		return nil, &fantasy.Error{Title: "invalid response", Message: fmt.Sprintf("answer %q: %v", name, err), Cause: err}
	}
	if want := question.GetType(); wire.Type != want {
		return nil, invalidResponsef("answer %q has type %q, expected %q", name, wire.Type, want)
	}

	switch q := question.(type) {
	case fantasy.NoulQuestion:
		if wire.Noul == nil {
			return nil, invalidResponsef("answer %q has no noul value", name)
		}
		if !inRange(wire.Noul, 1) {
			return nil, invalidResponsef("answer %q has noul outside [0, 1]", name)
		}
		return fantasy.NoulAnswer{Probability: *wire.Noul}, nil
	case fantasy.ChoiceQuestion:
		if wire.Choice == nil {
			return nil, invalidResponsef("answer %q has no choice", name)
		}
		options := make(map[string]bool, len(q.Options))
		for _, opt := range q.Options {
			options[opt.Name] = true
		}
		if !options[*wire.Choice] {
			return nil, invalidResponsef("answer %q has unknown choice %q", name, *wire.Choice)
		}
		var total, highest float64
		for _, key := range slices.Sorted(maps.Keys(wire.Probabilities)) {
			probability := wire.Probabilities[key]
			if !options[key] {
				return nil, invalidResponsef("answer %q has probability for unknown choice %q", name, key)
			}
			total += probability
			highest = max(highest, probability)
		}
		if len(wire.Probabilities) != len(options) {
			return nil, invalidResponsef("answer %q must have a probability for every option", name)
		}
		if !inRange(wire.Confidence.value, 1) {
			return nil, invalidResponsef("answer %q must have confidence in [0, 1]", name)
		}
		if total < 1-probabilityTolerance || total > 1+probabilityTolerance {
			return nil, invalidResponsef("answer %q probabilities must sum to approximately 1", name)
		}
		if wire.Probabilities[*wire.Choice] < highest-probabilityTolerance {
			return nil, invalidResponsef("answer %q choice %q does not have the highest probability", name, *wire.Choice)
		}
		return fantasy.ChoiceAnswer{Choice: *wire.Choice, Probabilities: wire.Probabilities, Confidence: wire.Confidence.value}, nil
	case fantasy.ScoreQuestion:
		if wire.Score == nil {
			return nil, invalidResponsef("answer %q has no score", name)
		}
		if !inRange(wire.Score, float64(len(q.Levels)-1)) {
			return nil, invalidResponsef("answer %q has score outside the requested levels", name)
		}
		var total, weighted float64
		probabilities := make(map[int]float64, len(wire.Probabilities))
		for _, key := range slices.Sorted(maps.Keys(wire.Probabilities)) {
			probability := wire.Probabilities[key]
			level, err := strconv.Atoi(key)
			if err != nil || strconv.Itoa(level) != key || level < 0 || level >= len(q.Levels) {
				return nil, invalidResponsef("answer %q has invalid probability level %q", name, key)
			}
			probabilities[level] = probability
			total += probability
			weighted += float64(level) * probability
		}
		if len(probabilities) != len(q.Levels) {
			return nil, invalidResponsef("answer %q must have a probability for every level", name)
		}
		if !inRange(wire.Confidence.value, 1) {
			return nil, invalidResponsef("answer %q must have confidence in [0, 1]", name)
		}
		if total < 1-probabilityTolerance || total > 1+probabilityTolerance {
			return nil, invalidResponsef("answer %q probabilities must sum to approximately 1", name)
		}
		if math.Abs(*wire.Score-weighted) > probabilityTolerance*float64(len(q.Levels)-1) {
			return nil, invalidResponsef("answer %q score does not match the probability-weighted average", name)
		}
		if len(wire.Legend) != len(q.Levels) {
			return nil, invalidResponsef("answer %q must have a legend entry for every level", name)
		}
		legend := make(map[int]string, len(q.Levels))
		for i, level := range q.Levels {
			entry, ok := wire.Legend[strconv.Itoa(i)]
			if !ok {
				return nil, invalidResponsef("answer %q must have a legend entry for every level", name)
			}
			switch jsontext.Value(entry).Kind() {
			case '"', '{', '[':
			default:
				return nil, invalidResponsef("answer %q legend level %d must be a string, object, or array", name, i)
			}
			legend[i] = level.Label
		}
		return fantasy.ScoreAnswer{Score: *wire.Score, Probabilities: probabilities, Legend: legend, Confidence: wire.Confidence.value}, nil
	case BoxQuestion:
		if wire.Box == nil {
			return nil, invalidResponsef("answer %q has no box", name)
		}
		box := wire.Box
		if !inRange(box.Top, 1) || !inRange(box.Bottom, 1) || !inRange(box.Left, 1) || !inRange(box.Right, 1) {
			return nil, invalidResponsef("answer %q must have four box edges in [0, 1]", name)
		}
		if *box.Left >= *box.Right || *box.Top >= *box.Bottom {
			return nil, invalidResponsef("answer %q must have left < right and top < bottom", name)
		}
		if !wire.Confidence.present || (wire.Confidence.value != nil && !inRange(wire.Confidence.value, 1)) {
			return nil, invalidResponsef("answer %q must have null confidence or a number in [0, 1]", name)
		}
		return BoxAnswer{
			Top: *box.Top, Bottom: *box.Bottom, Left: *box.Left, Right: *box.Right,
			Confidence: wire.Confidence.value,
		}, nil
	default:
		return nil, &fantasy.Error{Title: "unsupported", Message: fmt.Sprintf("question %q: %T is not supported by typesafe", name, question)}
	}
}

func invalidResponsef(format string, args ...any) error {
	return &fantasy.Error{Title: "invalid response", Message: fmt.Sprintf(format, args...)}
}
