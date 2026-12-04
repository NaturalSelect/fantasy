package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

// storedReply scripts how the fake HTTP server answers one request.
type storedReply struct {
	// events make up the response, and the last one carries the final response object.
	events []string
	// refuse answers 400 with previous_response_not_found.
	refuse bool
	// status answers a plain error with this status code.
	status int
}

// fakeStoredResponsesServer answers each POST to the responses endpoint the way its reply func scripts it.
type fakeStoredResponsesServer struct {
	server *httptest.Server
	reply  func(index int, body map[string]any) storedReply

	mu     sync.Mutex
	bodies []map[string]any
}

func newFakeStoredResponsesServer(t *testing.T, reply func(index int, body map[string]any) storedReply) *fakeStoredResponsesServer {
	t.Helper()
	s := &fakeStoredResponsesServer{reply: reply}
	s.server = httptest.NewServer(http.HandlerFunc(s.serve))
	t.Cleanup(s.server.Close)
	return s
}

func (s *fakeStoredResponsesServer) serve(w http.ResponseWriter, r *http.Request) {
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	index := len(s.bodies)
	s.bodies = append(s.bodies, body)
	s.mu.Unlock()

	reply := s.reply(index, body)
	switch {
	case reply.refuse:
		writeStoredError(w, http.StatusBadRequest, previousResponseNotFoundCode)
	case reply.status != 0:
		writeStoredError(w, reply.status, "server_error")
	case body["stream"] == true:
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range reply.events {
			var typed struct {
				Type string `json:"type"`
			}
			_ = json.Unmarshal([]byte(event), &typed)
			_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", typed.Type, event)
		}
	default:
		var last struct {
			Response json.RawMessage `json:"response"`
		}
		_ = json.Unmarshal([]byte(reply.events[len(reply.events)-1]), &last)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(last.Response)
	}
}

func writeStoredError(w http.ResponseWriter, status int, code string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(jsonText(map[string]any{"error": map[string]any{
		"type":    "invalid_request_error",
		"code":    code,
		"message": "scripted " + code,
		"param":   "previous_response_id",
	}})))
}

func (s *fakeStoredResponsesServer) recordedBodies() []map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.bodies)
}

func newStoredResponsesProvider(t *testing.T, serverURL string, opts ...Option) fantasy.Provider {
	t.Helper()
	provider, err := New(append([]Option{
		WithAPIKey("test-api-key"),
		WithBaseURL(serverURL),
		WithUseResponsesAPI(),
		WithResponsesStoredContinuation(),
	}, opts...)...)
	require.NoError(t, err)
	return provider
}

func newStoredResponsesModel(t *testing.T, serverURL string, opts ...Option) fantasy.LanguageModel {
	t.Helper()
	model, err := newStoredResponsesProvider(t, serverURL, opts...).LanguageModel(context.Background(), storedTestModel)
	require.NoError(t, err)
	return model
}

func storedRepliesInOrder(replies ...storedReply) func(index int, body map[string]any) storedReply {
	return func(index int, _ map[string]any) storedReply {
		return replies[min(index, len(replies)-1)]
	}
}

// storedNumberedReply answers each request with a text response named resp_1, resp_2 and so on.
func storedNumberedReply(text string) func(index int, body map[string]any) storedReply {
	var count atomic.Int32
	return func(int, map[string]any) storedReply {
		return storedReply{events: socketTextResponse(fmt.Sprintf("resp_%d", count.Add(1)), text)}
	}
}

// storedRefusingReply refuses every continuation and answers the rest with numbered text responses.
func storedRefusingReply(text string) func(index int, body map[string]any) storedReply {
	numbered := storedNumberedReply(text)
	return func(index int, body map[string]any) storedReply {
		if _, continued := body["previous_response_id"]; continued {
			return storedReply{refuse: true}
		}
		return numbered(index, body)
	}
}

func storedInputItems(t *testing.T, body map[string]any) []map[string]any {
	t.Helper()
	return inputItems(t, socketFrame{body: body})
}

func generateText(t *testing.T, model fantasy.LanguageModel, prompt fantasy.Prompt) string {
	t.Helper()
	response, err := model.Generate(context.Background(), fantasy.Call{Prompt: prompt})
	require.NoError(t, err)
	return response.Content.Text()
}

func TestNewRejectsWebSocketWithStoredContinuation(t *testing.T) {
	t.Parallel()

	_, err := New(WithResponsesWebSocket(), WithResponsesStoredContinuation())
	require.Error(t, err)
}

func TestResponsesStoredContinuationContinuesToolCallWithItsOutputOnly(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedRepliesInOrder(
		storedReply{events: socketToolCallResponse("resp_1", "call_1", "weather", `{"city":"Paris"}`)},
		storedReply{events: socketTextResponse("resp_2", "Sunny")},
	))
	model := newStoredResponsesModel(t, server.server.URL)
	tools := []fantasy.Tool{weatherTool()}
	first := fantasy.Prompt{userMessage("Weather in Paris?")}
	second := append(slices.Clone(first), toolCallMessage("call_1", `{"city":"Paris"}`), toolResultMessage("call_1", "Sunny"))

	streamFinish(t, model, fantasy.Call{Prompt: first, Tools: tools})
	finish := streamFinish(t, model, fantasy.Call{Prompt: second, Tools: tools})

	require.Equal(t, fantasy.FinishReasonStop, finish.FinishReason)
	bodies := server.recordedBodies()
	require.Len(t, bodies, 2)
	require.Equal(t, true, bodies[0]["store"])
	require.NotContains(t, bodies[0], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[0]), 1)

	continuation := bodies[1]
	require.Equal(t, "resp_1", continuation["previous_response_id"])
	require.Equal(t, true, continuation["store"])
	require.Equal(t, true, continuation["stream"])
	require.NotEmpty(t, continuation["tools"])
	items := storedInputItems(t, continuation)
	require.Len(t, items, 1)
	require.Equal(t, "function_call_output", items[0]["type"])
	require.Equal(t, "call_1", items[0]["call_id"])
}

func TestResponsesStoredContinuationContinuesAcrossGenerateAndStream(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, func(index int, _ map[string]any) storedReply {
		return storedReply{events: socketTextResponse(fmt.Sprintf("resp_%d", index+1), "Hi")}
	})
	model := newStoredResponsesModel(t, server.server.URL)
	first := testPrompt
	second := continuedPrompt(first, "Hi", "more")
	third := continuedPrompt(second, "Hi", "again")

	require.Equal(t, "Hi", generateText(t, model, first))
	streamFinish(t, model, fantasy.Call{Prompt: second})
	require.Equal(t, "Hi", generateText(t, model, third))

	bodies := server.recordedBodies()
	require.Len(t, bodies, 3)
	require.NotContains(t, bodies[0], "stream")
	require.NotContains(t, bodies[0], "previous_response_id")
	require.Equal(t, true, bodies[0]["store"])
	require.Equal(t, "resp_1", bodies[1]["previous_response_id"])
	require.Equal(t, "resp_2", bodies[2]["previous_response_id"])
	for _, body := range bodies[1:] {
		items := storedInputItems(t, body)
		require.Len(t, items, 1)
		require.Equal(t, "user", items[0]["role"])
	}
}

func TestResponsesStoredContinuationSendsFullInputWhenHistoryChanged(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		second fantasy.Prompt
	}{
		{
			name:   "earlier message edited",
			second: fantasy.Prompt{userMessage("Hello!"), assistantMessage("Hi"), userMessage("more")},
		},
		{
			name:   "assistant reply edited",
			second: fantasy.Prompt{userMessage("Hello"), assistantMessage("Hey"), userMessage("more")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeStoredResponsesServer(t, storedNumberedReply("Hi"))
			model := newStoredResponsesModel(t, server.server.URL)

			generateText(t, model, testPrompt)
			generateText(t, model, tt.second)

			bodies := server.recordedBodies()
			require.Len(t, bodies, 2)
			require.NotContains(t, bodies[1], "previous_response_id")
			require.Len(t, storedInputItems(t, bodies[1]), 3)
		})
	}
}

func TestResponsesStoredContinuationModelChangeSendsFullInput(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedNumberedReply("Hi"))
	p := newStoredResponsesProvider(t, server.server.URL)
	for _, step := range []struct {
		modelID string
		prompt  fantasy.Prompt
	}{
		{"gpt-4.1", testPrompt},
		{"gpt-4.1-mini", continuedPrompt(testPrompt, "Hi", "more")},
	} {
		model, err := p.LanguageModel(context.Background(), step.modelID)
		require.NoError(t, err)
		generateText(t, model, step.prompt)
	}

	bodies := server.recordedBodies()
	require.Len(t, bodies, 2)
	require.Equal(t, "gpt-4.1-mini", bodies[1]["model"])
	require.NotContains(t, bodies[1], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[1]), 3)
}

func TestResponsesStoredContinuationLeavesCallerManagedChainAlone(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedNumberedReply("Hi"))
	model := newStoredResponsesModel(t, server.server.URL)
	managed := func(prompt fantasy.Prompt, previousResponseID string) fantasy.Call {
		return fantasy.Call{Prompt: prompt, ProviderOptions: NewResponsesProviderOptions(&ResponsesProviderOptions{
			PreviousResponseID: new(previousResponseID),
		})}
	}

	_, err := model.Generate(context.Background(), managed(testPrompt, "resp_prev"))
	require.NoError(t, err)
	generateText(t, model, continuedPrompt(testPrompt, "Hi", "more"))
	_, err = model.Generate(context.Background(), managed(fantasy.Prompt{userMessage("again")}, "resp_2"))
	require.NoError(t, err)

	bodies := server.recordedBodies()
	require.Len(t, bodies, 3)
	require.Equal(t, "resp_prev", bodies[0]["previous_response_id"])
	require.Len(t, storedInputItems(t, bodies[0]), 1)
	// A caller managed response is not a chain the provider may continue.
	require.NotContains(t, bodies[1], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[1]), 3)
	require.Equal(t, "resp_2", bodies[2]["previous_response_id"])
	require.Len(t, storedInputItems(t, bodies[2]), 1)
}

func TestResponsesStoredContinuationStoreOptOutSendsFullInput(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedNumberedReply("Hi"))
	model := newStoredResponsesModel(t, server.server.URL)
	optOut := func(prompt fantasy.Prompt) fantasy.Call {
		return fantasy.Call{Prompt: prompt, ProviderOptions: NewResponsesProviderOptions(&ResponsesProviderOptions{Store: new(false)})}
	}

	_, err := model.Generate(context.Background(), optOut(testPrompt))
	require.NoError(t, err)
	generateText(t, model, continuedPrompt(testPrompt, "Hi", "more"))

	bodies := server.recordedBodies()
	require.Len(t, bodies, 2)
	require.Equal(t, false, bodies[0]["store"])
	require.Equal(t, true, bodies[1]["store"])
	require.NotContains(t, bodies[1], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[1]), 3)
}

func TestResponsesStoredContinuationResendsInFullWhenRefused(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		call func(t *testing.T, model fantasy.LanguageModel, prompt fantasy.Prompt)
	}{
		{"generate", func(t *testing.T, model fantasy.LanguageModel, prompt fantasy.Prompt) {
			require.Equal(t, "Hi", generateText(t, model, prompt))
		}},
		{"stream", func(t *testing.T, model fantasy.LanguageModel, prompt fantasy.Prompt) {
			parts := drainStream(mustStream(t, model, prompt))
			requireStreamFinish(t, parts)
			require.Equal(t, "Hi", streamText(parts))
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeStoredResponsesServer(t, storedRefusingReply("Hi"))
			model := newStoredResponsesModel(t, server.server.URL)
			second := continuedPrompt(testPrompt, "Hi", "more")
			third := continuedPrompt(second, "Hi", "again")

			tt.call(t, model, testPrompt)
			tt.call(t, model, second)
			tt.call(t, model, third)

			bodies := server.recordedBodies()
			require.Len(t, bodies, 5)
			require.Equal(t, "resp_1", bodies[1]["previous_response_id"])
			require.Len(t, storedInputItems(t, bodies[1]), 1)
			require.NotContains(t, bodies[2], "previous_response_id")
			require.Len(t, storedInputItems(t, bodies[2]), 3)
			// One refusal does not stop the provider from continuing the resent conversation.
			require.Equal(t, "resp_2", bodies[3]["previous_response_id"])
			require.NotContains(t, bodies[4], "previous_response_id")
			require.Len(t, storedInputItems(t, bodies[4]), 5)
		})
	}
}

func TestResponsesStoredContinuationStopsAfterRepeatedRefusals(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedRefusingReply("Hi"))
	model := newStoredResponsesModel(t, server.server.URL)
	prompt := testPrompt
	// NOTE: The first call is sent in full, and each of the next ones is refused once.
	for range 1 + responsesStoredMaxRefusals {
		generateText(t, model, prompt)
		prompt = continuedPrompt(prompt, "Hi", "more")
	}
	sent := len(server.recordedBodies())

	generateText(t, model, prompt)

	bodies := server.recordedBodies()
	require.Len(t, bodies, sent+1)
	last := bodies[len(bodies)-1]
	require.NotContains(t, last, "previous_response_id")
	require.Len(t, storedInputItems(t, last), len(prompt))
}

func TestResponsesStoredContinuationSendsFullInputAfterIncompleteResponse(t *testing.T) {
	t.Parallel()

	incomplete := append(socketTextEvents("resp_1", "Hi"), jsonText(map[string]any{
		"type":     "response.incomplete",
		"response": socketResponseStatus("resp_1", "incomplete", []any{}),
	}))
	server := newFakeStoredResponsesServer(t, storedRepliesInOrder(
		storedReply{events: incomplete},
		storedReply{events: socketTextResponse("resp_2", "Hi")},
	))
	model := newStoredResponsesModel(t, server.server.URL)

	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	streamFinish(t, model, fantasy.Call{Prompt: continuedPrompt(testPrompt, "Hi", "more")})

	bodies := server.recordedBodies()
	require.Len(t, bodies, 2)
	require.NotContains(t, bodies[1], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[1]), 3)
}

func TestResponsesStoredContinuationServerErrorLosesTheChain(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, func(index int, body map[string]any) storedReply {
		if _, continued := body["previous_response_id"]; continued {
			return storedReply{status: http.StatusInternalServerError}
		}
		return storedReply{events: socketTextResponse(fmt.Sprintf("resp_%d", index+1), "Hi")}
	})
	model := newStoredResponsesModel(t, server.server.URL)
	second := continuedPrompt(testPrompt, "Hi", "more")

	generateText(t, model, testPrompt)
	_, err := model.Generate(context.Background(), fantasy.Call{Prompt: second})
	require.Error(t, err)
	generateText(t, model, second)

	bodies := server.recordedBodies()
	require.Len(t, bodies, 3)
	require.Equal(t, "resp_1", bodies[1]["previous_response_id"])
	require.NotContains(t, bodies[2], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[2]), 3)
}

func TestResponsesStoredContinuationConsumerStopsEarly(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedRepliesInOrder(
		storedReply{events: socketTextResponse("resp_1", "Hi")},
		storedReply{events: socketTextResponse("resp_2", "Hi")},
	))
	model := newStoredResponsesModel(t, server.server.URL)

	stream := mustStream(t, model, testPrompt)
	stream(func(part fantasy.StreamPart) bool { return part.Type != fantasy.StreamPartTypeTextDelta })
	streamFinish(t, model, fantasy.Call{Prompt: continuedPrompt(testPrompt, "Hi", "more")})

	bodies := server.recordedBodies()
	require.Len(t, bodies, 2)
	require.NotContains(t, bodies[1], "previous_response_id")
	require.Len(t, storedInputItems(t, bodies[1]), 3)
}

func TestResponsesStoredContinuationConcurrentCallsContinueOnce(t *testing.T) {
	t.Parallel()

	server := newFakeStoredResponsesServer(t, storedNumberedReply("Hi"))
	model := newStoredResponsesModel(t, server.server.URL)
	second := continuedPrompt(testPrompt, "Hi", "more")

	generateText(t, model, testPrompt)
	runConcurrently(4, func() { generateText(t, model, second) })

	bodies := server.recordedBodies()
	require.Len(t, bodies, 5)
	var continued int
	for _, body := range bodies[1:] {
		if _, ok := body["previous_response_id"]; ok {
			continued++
			require.Len(t, storedInputItems(t, body), 1)
		} else {
			require.Len(t, storedInputItems(t, body), 3)
		}
	}
	require.Equal(t, 1, continued)
}

func TestResponsesStoredContinuationObjects(t *testing.T) {
	t.Parallel()

	const answer = `{"answer":"hello"}`
	server := newFakeStoredResponsesServer(t, storedNumberedReply(answer))
	model := newStoredResponsesModel(t, server.server.URL)
	objectSchema := fantasy.Schema{
		Type:       "object",
		Properties: map[string]*fantasy.Schema{"answer": {Type: "string"}},
		Required:   []string{"answer"},
	}
	second := continuedPrompt(testPrompt, answer, "more")
	third := continuedPrompt(second, answer, "again")

	_, err := model.GenerateObject(context.Background(), fantasy.ObjectCall{Prompt: testPrompt, Schema: objectSchema})
	require.NoError(t, err)
	stream, err := model.StreamObject(context.Background(), fantasy.ObjectCall{Prompt: second, Schema: objectSchema})
	require.NoError(t, err)
	for part := range stream {
		require.NoError(t, part.Error)
	}
	_, err = model.GenerateObject(context.Background(), fantasy.ObjectCall{Prompt: third, Schema: objectSchema})
	require.NoError(t, err)

	bodies := server.recordedBodies()
	require.Len(t, bodies, 3)
	require.NotContains(t, bodies[0], "previous_response_id")
	require.Equal(t, "resp_1", bodies[1]["previous_response_id"])
	require.Equal(t, "resp_2", bodies[2]["previous_response_id"])
	for _, body := range bodies {
		require.Contains(t, body["text"], "format")
	}
}
