package openai

import (
	"context"
	"fmt"
	"slices"
	"sync/atomic"
	"testing"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go/packages/param"
	"github.com/charmbracelet/openai-go/responses"
	"github.com/stretchr/testify/require"
)

func replyInOrder(replies ...[]string) func(connection, index int, frame map[string]any) socketReply {
	var next atomic.Int32
	return func(_, _ int, _ map[string]any) socketReply {
		i := int(next.Add(1)) - 1
		return socketReply{events: replies[min(i, len(replies)-1)]}
	}
}

// numberedReply answers each frame with a text response named resp_1, resp_2 and so on.
func numberedReply(text string) func(connection, index int, frame map[string]any) socketReply {
	var count atomic.Int32
	return func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: socketTextResponse(fmt.Sprintf("resp_%d", count.Add(1)), text)}
	}
}

func inputItems(t *testing.T, frame socketFrame) []map[string]any {
	t.Helper()
	raw, ok := frame.body["input"].([]any)
	require.True(t, ok, "frame has no input list: %v", frame.body)
	items := make([]map[string]any, len(raw))
	for i, item := range raw {
		items[i], ok = item.(map[string]any)
		require.True(t, ok)
	}
	return items
}

func weatherTool() fantasy.Tool {
	return fantasy.FunctionTool{
		Name:        "weather",
		InputSchema: map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}},
	}
}

func toolCallMessage(callID, arguments string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{
		fantasy.ToolCallPart{ToolCallID: callID, ToolName: "weather", Input: arguments},
	}}
}

func toolResultMessage(callID, text string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleTool, Content: []fantasy.MessagePart{
		fantasy.ToolResultPart{ToolCallID: callID, Output: fantasy.ToolResultOutputContentText{Text: text}},
	}}
}

func TestResponsesChainContinuedBy(t *testing.T) {
	t.Parallel()

	user := func(text string) responses.ResponseInputItemUnionParam {
		return responses.ResponseInputItemParamOfMessage(text, responses.EasyInputMessageRoleUser)
	}
	assistant := func(text string) responses.ResponseInputItemUnionParam {
		return responses.ResponseInputItemParamOfMessage(text, responses.EasyInputMessageRoleAssistant)
	}
	call := func(arguments string) responses.ResponseInputItemUnionParam {
		return responses.ResponseInputItemParamOfFunctionCall(arguments, "call_1", "weather")
	}
	callOutput := responses.ResponseInputItemParamOfFunctionCallOutput("Sunny")
	callOutput.OfFunctionCallOutput.CallID = param.NewOpt("call_1")
	reasoning := responses.ResponseInputItemParamOfReasoning("rs_1", nil)

	known := responses.ResponseInputParam{user("Hello")}
	knownDigests, err := digestInput(known)
	require.NoError(t, err)
	chain := func(model string, output assistantTurn) responsesChain {
		return responsesChain{model: model, responseID: "resp_1", inputDigests: knownDigests, output: output}
	}
	textTurn := assistantTurn{text: "Hi"}
	callTurn := assistantTurn{calls: []assistantFunctionCall{{callID: "call_1", name: "weather", arguments: `{"city":"Paris"}`}}}

	tests := []struct {
		name  string
		chain responsesChain
		model string
		input responses.ResponseInputParam
		want  responses.ResponseInputParam
	}{
		{
			name:  "text reply and a follow up",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), assistant("Hi"), user("more")},
			want:  responses.ResponseInputParam{user("more")},
		},
		{
			name:  "tool call and its output",
			chain: chain("gpt-4.1", callTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), call(`{"city":"Paris"}`), callOutput},
			want:  responses.ResponseInputParam{callOutput},
		},
		{
			name:  "reasoning in the replayed turn is ignored",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), reasoning, assistant("Hi"), user("more")},
			want:  responses.ResponseInputParam{user("more")},
		},
		{
			name:  "no response to continue from",
			chain: responsesChain{inputDigests: knownDigests, output: textTurn, model: "gpt-4.1"},
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), assistant("Hi"), user("more")},
		},
		{
			name:  "another model",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1-mini",
			input: responses.ResponseInputParam{user("Hello"), assistant("Hi"), user("more")},
		},
		{
			name:  "earlier input changed",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello!"), assistant("Hi"), user("more")},
		},
		{
			name:  "assistant text changed",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), assistant("Hey"), user("more")},
		},
		{
			name:  "assistant reply dropped",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), user("more")},
		},
		{
			name:  "tool call arguments changed",
			chain: chain("gpt-4.1", callTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), call(`{"city":"Rome"}`), callOutput},
		},
		{
			name:  "nothing after the assistant reply",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello"), assistant("Hi")},
		},
		{
			name:  "same input again",
			chain: chain("gpt-4.1", textTurn),
			model: "gpt-4.1",
			input: responses.ResponseInputParam{user("Hello")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			digests, err := digestInput(tt.input)
			require.NoError(t, err)
			added, ok := tt.chain.continuedBy(tt.model, tt.input, digests)

			require.Equal(t, tt.want != nil, ok)
			wantDigests, err := digestInput(tt.want)
			require.NoError(t, err)
			addedDigests, err := digestInput(added)
			require.NoError(t, err)
			require.Equal(t, wantDigests, addedDigests)
		})
	}
}

func TestResponsesWebSocketContinuesToolCallWithItsOutputOnly(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyInOrder(
		socketToolCallResponse("resp_1", "call_1", "weather", `{"city":"Paris"}`),
		socketTextResponse("resp_2", "Sunny"),
	))
	model := newResponsesSocketModel(t, server.server.URL)
	tools := []fantasy.Tool{weatherTool()}
	first := fantasy.Prompt{userMessage("Weather in Paris?")}
	second := append(slices.Clone(first), toolCallMessage("call_1", `{"city":"Paris"}`), toolResultMessage("call_1", "Sunny"))

	streamFinish(t, model, fantasy.Call{Prompt: first, Tools: tools})
	finish := streamFinish(t, model, fantasy.Call{Prompt: second, Tools: tools})

	require.Equal(t, fantasy.FinishReasonStop, finish.FinishReason)
	require.Equal(t, 1, server.openedConnections())
	frames := server.recordedFrames()
	require.Len(t, frames, 2)
	require.NotContains(t, frames[0].body, "previous_response_id")
	require.Len(t, inputItems(t, frames[0]), 1)

	continuation := frames[1].body
	require.Equal(t, "resp_1", continuation["previous_response_id"])
	require.Equal(t, "response.create", continuation["type"])
	require.Equal(t, "gpt-4.1", continuation["model"])
	require.Equal(t, false, continuation["store"])
	require.NotEmpty(t, continuation["tools"])
	items := inputItems(t, frames[1])
	require.Len(t, items, 1)
	require.Equal(t, "function_call_output", items[0]["type"])
	require.Equal(t, "call_1", items[0]["call_id"])
}

func TestResponsesWebSocketContinuesTextConversationFromGenerateAndStream(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, numberedReply("Hi"))
	model := newResponsesSocketModel(t, server.server.URL)
	first := testPrompt
	second := continuedPrompt(first, "Hi", "more")
	third := continuedPrompt(second, "Hi", "again")

	_, err := model.Generate(context.Background(), fantasy.Call{Prompt: first})
	require.NoError(t, err)
	streamFinish(t, model, fantasy.Call{Prompt: second})
	_, err = model.Generate(context.Background(), fantasy.Call{Prompt: third})
	require.NoError(t, err)

	require.Equal(t, 1, server.openedConnections())
	frames := server.recordedFrames()
	require.Len(t, frames, 3)
	require.NotContains(t, frames[0].body, "previous_response_id")
	require.Equal(t, "resp_1", frames[1].body["previous_response_id"])
	require.Equal(t, "resp_2", frames[2].body["previous_response_id"])
	for _, frame := range frames[1:] {
		items := inputItems(t, frame)
		require.Len(t, items, 1)
		require.Equal(t, "user", items[0]["role"])
	}
}

func TestResponsesWebSocketSendsFullInputWhenHistoryChanged(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		second fantasy.Prompt
	}{
		{
			name: "earlier message edited",
			second: fantasy.Prompt{
				userMessage("Hello!"), assistantMessage("Hi"), userMessage("more"),
			},
		},
		{
			name: "assistant reply edited",
			second: fantasy.Prompt{
				userMessage("Hello"), assistantMessage("Hey"), userMessage("more"),
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeResponsesSocketServer(t, numberedReply("Hi"))
			model := newResponsesSocketModel(t, server.server.URL)

			streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
			streamFinish(t, model, fantasy.Call{Prompt: tt.second})

			frames := server.recordedFrames()
			require.Len(t, frames, 2)
			require.NotContains(t, frames[1].body, "previous_response_id")
			require.Len(t, inputItems(t, frames[1]), 3)
			// The first connection still holds the other conversation.
			require.Equal(t, 2, server.openedConnections())
		})
	}
}

func TestResponsesWebSocketLeavesCallerManagedChainAlone(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, numberedReply("Hi"))
	model := newResponsesSocketModel(t, server.server.URL)
	managed := func(prompt fantasy.Prompt, previousResponseID string) fantasy.Call {
		return fantasy.Call{Prompt: prompt, ProviderOptions: NewResponsesProviderOptions(&ResponsesProviderOptions{
			PreviousResponseID: new(previousResponseID),
			Store:              new(true),
		})}
	}
	second := continuedPrompt(testPrompt, "Hi", "more")

	streamFinish(t, model, managed(testPrompt, "resp_prev"))
	streamFinish(t, model, fantasy.Call{Prompt: second})
	streamFinish(t, model, managed(fantasy.Prompt{userMessage("again")}, "resp_2"))

	frames := server.recordedFrames()
	require.Len(t, frames, 3)
	require.Equal(t, "resp_prev", frames[0].body["previous_response_id"])
	require.Len(t, inputItems(t, frames[0]), 1)
	// A caller managed response is not a chain the pool may continue.
	require.Equal(t, 0, frames[1].connection)
	require.NotContains(t, frames[1].body, "previous_response_id")
	require.Len(t, inputItems(t, frames[1]), 3)
	require.Equal(t, "resp_2", frames[2].body["previous_response_id"])
	require.Len(t, inputItems(t, frames[2]), 1)
}

func TestResponsesWebSocketResendsInFullWhenContinuationIsRefused(t *testing.T) {
	t.Parallel()

	var count atomic.Int32
	server := newFakeResponsesSocketServer(t, func(_, _ int, frame map[string]any) socketReply {
		if _, continued := frame["previous_response_id"]; continued {
			return socketReply{events: []string{jsonText(map[string]any{
				"type":   "error",
				"status": 400,
				"error": map[string]any{
					"type":    "invalid_request_error",
					"code":    "previous_response_not_found",
					"message": "Previous response with id 'resp_1' not found.",
					"param":   "previous_response_id",
				},
			})}}
		}
		return socketReply{events: socketTextResponse(fmt.Sprintf("resp_%d", count.Add(1)), "Hi")}
	})
	model := newResponsesSocketModel(t, server.server.URL)
	second := continuedPrompt(testPrompt, "Hi", "more")
	third := continuedPrompt(second, "Hi", "again")

	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	parts := drainStream(mustStream(t, model, second))
	requireStreamFinish(t, parts)
	require.Equal(t, "Hi", streamText(parts))
	streamFinish(t, model, fantasy.Call{Prompt: third})

	require.Equal(t, 1, server.openedConnections())
	frames := server.recordedFrames()
	require.Len(t, frames, 4)
	require.Equal(t, "resp_1", frames[1].body["previous_response_id"])
	require.Len(t, inputItems(t, frames[1]), 1)
	require.NotContains(t, frames[2].body, "previous_response_id")
	require.Len(t, inputItems(t, frames[2]), 3)
	// A server that refused once is not asked to continue again.
	require.NotContains(t, frames[3].body, "previous_response_id")
	require.Len(t, inputItems(t, frames[3]), 5)
}

func TestResponsesWebSocketSendsFullInputAfterIncompleteResponse(t *testing.T) {
	t.Parallel()

	incomplete := append(socketTextEvents("resp_1", "Hi"), jsonText(map[string]any{
		"type":     "response.incomplete",
		"response": socketResponseStatus("resp_1", "incomplete", []any{}),
	}))
	server := newFakeResponsesSocketServer(t, replyInOrder(incomplete, socketTextResponse("resp_2", "Hi")))
	model := newResponsesSocketModel(t, server.server.URL)

	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	streamFinish(t, model, fantasy.Call{Prompt: continuedPrompt(testPrompt, "Hi", "more")})

	frames := server.recordedFrames()
	require.Len(t, frames, 2)
	require.NotContains(t, frames[1].body, "previous_response_id")
	require.Len(t, inputItems(t, frames[1]), 3)
	require.Equal(t, 1, server.openedConnections())
}

func TestResponsesWebSocketContinuesInterleavedConversationsOnTheirOwnConnection(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, numberedReply("Hi"))
	model := newResponsesSocketModel(t, server.server.URL)
	firstA := fantasy.Prompt{userMessage("question A")}
	firstB := fantasy.Prompt{userMessage("question B")}

	streamFinish(t, model, fantasy.Call{Prompt: firstA})
	streamFinish(t, model, fantasy.Call{Prompt: firstB})
	streamFinish(t, model, fantasy.Call{Prompt: continuedPrompt(firstA, "Hi", "more A")})
	streamFinish(t, model, fantasy.Call{Prompt: continuedPrompt(firstB, "Hi", "more B")})

	require.Equal(t, 2, server.openedConnections())
	frames := server.recordedFrames()
	require.Len(t, frames, 4)
	require.Equal(t, []int{0, 1, 0, 1}, []int{frames[0].connection, frames[1].connection, frames[2].connection, frames[3].connection})
	require.Equal(t, "resp_1", frames[2].body["previous_response_id"])
	require.Equal(t, "resp_2", frames[3].body["previous_response_id"])
	require.Len(t, inputItems(t, frames[2]), 1)
	require.Len(t, inputItems(t, frames[3]), 1)
}

func TestResponsesWebSocketModelChangeSendsFullInput(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, numberedReply("Hi"))
	p := newResponsesSocketProvider(t, server.server.URL)
	var finishes []fantasy.StreamPart
	for _, step := range []struct {
		modelID string
		prompt  fantasy.Prompt
	}{
		{"gpt-4.1", testPrompt},
		{"gpt-4.1-mini", continuedPrompt(testPrompt, "Hi", "more")},
	} {
		model, err := p.LanguageModel(context.Background(), step.modelID)
		require.NoError(t, err)
		finishes = append(finishes, streamFinish(t, model, fantasy.Call{Prompt: step.prompt}))
	}

	require.Len(t, finishes, 2)
	frames := server.recordedFrames()
	require.Len(t, frames, 2)
	require.Equal(t, "gpt-4.1-mini", frames[1].body["model"])
	require.NotContains(t, frames[1].body, "previous_response_id")
	require.Len(t, inputItems(t, frames[1]), 3)
}
