package anthropic

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const threadBetaHeader = "message-threads-2026-08-12"

// threadServerReply scripts how the fake server answers one request.
type threadServerReply struct {
	// message is the response of a request that succeeds.
	message map[string]any
	// errorCode answers the request with an error that carries this code.
	errorCode string
	// status is the status of that error, and defaults to 400.
	status int
}

type threadServerRequest struct {
	body  map[string]any
	betas string
	query string
}

// fakeThreadServer answers each POST to the messages endpoint the way its reply func scripts it.
type fakeThreadServer struct {
	server *httptest.Server
	reply  func(index int, body map[string]any) threadServerReply

	mu       sync.Mutex
	requests []threadServerRequest
}

func newFakeThreadServer(t *testing.T, reply func(index int, body map[string]any) threadServerReply) *fakeThreadServer {
	t.Helper()
	s := &fakeThreadServer{reply: reply}
	s.server = httptest.NewServer(http.HandlerFunc(s.serve))
	t.Cleanup(s.server.Close)
	return s
}

func (s *fakeThreadServer) serve(w http.ResponseWriter, r *http.Request) {
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	index := len(s.requests)
	s.requests = append(s.requests, threadServerRequest{body: body, betas: r.Header.Get("anthropic-beta"), query: r.URL.RawQuery})
	s.mu.Unlock()

	reply := s.reply(index, body)
	switch {
	case reply.errorCode != "":
		writeThreadError(w, cmp.Or(reply.status, http.StatusBadRequest), reply.errorCode)
	case body["stream"] == true:
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range threadStreamEvents(reply.message) {
			_, _ = io.WriteString(w, event)
		}
	default:
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(reply.message)
	}
}

func (s *fakeThreadServer) recorded() []threadServerRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.requests)
}

func writeThreadError(w http.ResponseWriter, status int, code string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"type": "error", "error": map[string]any{
		"type":    "invalid_request_error",
		"message": "scripted " + code,
		"details": map[string]any{"error_code": code},
	}})
}

func threadMessage(id, stopReason string, content ...map[string]any) map[string]any {
	message := mockAnthropicGenerateResponse()
	message["id"] = id
	message["content"] = content
	message["stop_reason"] = stopReason
	return message
}

func threadTextMessage(id, text string) map[string]any {
	return threadMessage(id, "end_turn", map[string]any{"type": "text", "text": text})
}

func threadToolUseMessage(id, toolUseID string) map[string]any {
	return threadMessage(id, "tool_use", map[string]any{
		"type": "tool_use", "id": toolUseID, "name": "weather", "input": map[string]any{"city": "Paris"},
	})
}

func threadSSE(event string, data map[string]any) string {
	encoded, _ := json.Marshal(data)
	return anthropicSSEEvent(event, string(encoded))
}

// threadStreamEvents streams a message the way the API does, one block at a time.
func threadStreamEvents(message map[string]any) []string {
	start := maps.Clone(message)
	start["content"] = []any{}
	start["stop_reason"] = nil
	events := []string{threadSSE("message_start", map[string]any{"type": "message_start", "message": start})}
	blocks, _ := message["content"].([]map[string]any)
	for index, block := range blocks {
		opening := maps.Clone(block)
		var delta map[string]any
		switch block["type"] {
		case "text":
			opening["text"] = ""
			delta = map[string]any{"type": "text_delta", "text": block["text"]}
		case "tool_use":
			input, _ := json.Marshal(block["input"])
			opening["input"] = map[string]any{}
			delta = map[string]any{"type": "input_json_delta", "partial_json": string(input)}
		}
		events = append(
			events,
			threadSSE("content_block_start", map[string]any{"type": "content_block_start", "index": index, "content_block": opening}),
			threadSSE("content_block_delta", map[string]any{"type": "content_block_delta", "index": index, "delta": delta}),
			threadSSE("content_block_stop", map[string]any{"type": "content_block_stop", "index": index}),
		)
	}
	return append(
		events,
		threadSSE("message_delta", map[string]any{
			"type":  "message_delta",
			"delta": map[string]any{"stop_reason": message["stop_reason"], "stop_sequence": nil},
			"usage": map[string]any{"output_tokens": 2},
		}),
		threadSSE("message_stop", map[string]any{"type": "message_stop"}),
	)
}

// numberedThreadReply answers each request with a text message named msg_1, msg_2 and so on.
func numberedThreadReply(text string) func(index int, body map[string]any) threadServerReply {
	var count atomic.Int32
	return func(int, map[string]any) threadServerReply {
		return threadServerReply{message: threadTextMessage(fmt.Sprintf("msg_%d", count.Add(1)), text)}
	}
}

// refusingContinuesReply refuses every continue request with code and answers the rest with numbered text.
func refusingContinuesReply(code, text string) func(index int, body map[string]any) threadServerReply {
	numbered := numberedThreadReply(text)
	return func(index int, body map[string]any) threadServerReply {
		if thread, _ := body["thread"].(map[string]any); thread["type"] == "continue" {
			return threadServerReply{errorCode: code}
		}
		return numbered(index, body)
	}
}

func newThreadTestModel(t *testing.T, serverURL string, opts ...Option) fantasy.LanguageModel {
	t.Helper()
	provider, err := New(append([]Option{WithAPIKey("test-api-key"), WithBaseURL(serverURL)}, opts...)...)
	require.NoError(t, err)
	model, err := provider.LanguageModel(context.Background(), threadTestModel)
	require.NoError(t, err)
	return model
}

func newThreadModel(t *testing.T, serverURL string, opts ...Option) fantasy.LanguageModel {
	t.Helper()
	return newThreadTestModel(t, serverURL, append([]Option{WithMessageThreads()}, opts...)...)
}

// threadCaller makes one call and reports the text it answered with.
type threadCaller struct {
	name string
	call func(model fantasy.LanguageModel, call fantasy.Call) (string, error)
}

var threadCallers = []threadCaller{
	{"generate", func(model fantasy.LanguageModel, call fantasy.Call) (string, error) {
		response, err := model.Generate(context.Background(), call)
		if err != nil {
			return "", err
		}
		return response.Content.Text(), nil
	}},
	{"stream", func(model fantasy.LanguageModel, call fantasy.Call) (string, error) {
		stream, err := model.Stream(context.Background(), call)
		if err != nil {
			return "", err
		}
		var text strings.Builder
		var finished bool
		for part := range stream {
			switch part.Type {
			case fantasy.StreamPartTypeError:
				return "", part.Error
			case fantasy.StreamPartTypeTextDelta:
				text.WriteString(part.Delta)
			case fantasy.StreamPartTypeFinish:
				finished = true
			}
		}
		if !finished {
			return "", fantasy.NewIncompleteStreamError()
		}
		return text.String(), nil
	}},
}

func (c threadCaller) mustCall(t *testing.T, model fantasy.LanguageModel, prompt fantasy.Prompt, tools ...fantasy.Tool) string {
	t.Helper()
	return c.mustCallWith(t, model, fantasy.Call{Prompt: prompt, Tools: tools})
}

func (c threadCaller) mustCallWith(t *testing.T, model fantasy.LanguageModel, call fantasy.Call) string {
	t.Helper()
	text, err := c.call(model, call)
	require.NoError(t, err)
	return text
}

func threadUserMessage(text string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: text}}}
}

func threadSystemMessage(text string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleSystem, Content: []fantasy.MessagePart{fantasy.TextPart{Text: text}}}
}

func threadAssistantMessage(text string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{fantasy.TextPart{Text: text}}}
}

func threadToolCallMessage(toolUseID string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{
		fantasy.ToolCallPart{ToolCallID: toolUseID, ToolName: "weather", Input: `{"city":"Paris"}`},
	}}
}

func threadToolResultMessage(toolUseID string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleTool, Content: []fantasy.MessagePart{
		fantasy.ToolResultPart{ToolCallID: toolUseID, Output: fantasy.ToolResultOutputContentText{Text: "sunny"}},
	}}
}

func threadCached(message fantasy.Message) fantasy.Message {
	message.ProviderOptions = NewProviderCacheControlOptions(&ProviderCacheControlOptions{CacheControl: CacheControl{Type: "ephemeral"}})
	return message
}

func threadWeatherTool() fantasy.Tool {
	return fantasy.FunctionTool{
		Name:        "weather",
		InputSchema: map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}},
	}
}

// threadPrompt is a system prompt and a first question.
func threadPrompt() fantasy.Prompt {
	return fantasy.Prompt{threadSystemMessage("Be brief."), threadUserMessage("Hello")}
}

// threadContinuedPrompt is prompt followed by the assistant reply and a user follow up.
func threadContinuedPrompt(prompt fantasy.Prompt, reply, followUp string) fantasy.Prompt {
	return append(slices.Clone(prompt), threadAssistantMessage(reply), threadUserMessage(followUp))
}

func requireThreadCreate(t *testing.T, request threadServerRequest) {
	t.Helper()
	require.Equal(t, map[string]any{"type": "create"}, request.body["thread"])
	require.Contains(t, request.betas, threadBetaHeader)
	require.Contains(t, request.query, "beta=true")
	require.Contains(t, request.body, "system")
}

func requireThreadContinue(t *testing.T, request threadServerRequest, previousID string) {
	t.Helper()
	require.Equal(t, map[string]any{"type": "continue", "previous_message_id": previousID}, request.body["thread"])
	require.Contains(t, request.betas, threadBetaHeader)
	require.Contains(t, request.query, "beta=true")
	require.NotContains(t, request.body, "system")
	require.NotContains(t, request.body, "tools")
}

func requireNoThread(t *testing.T, request threadServerRequest) {
	t.Helper()
	require.NotContains(t, request.body, "thread")
	require.NotContains(t, request.betas, threadBetaHeader)
	require.Contains(t, request.body, "system")
}

func threadSentMessages(t *testing.T, request threadServerRequest) []map[string]any {
	t.Helper()
	raw, ok := request.body["messages"].([]any)
	require.True(t, ok)
	messages := make([]map[string]any, len(raw))
	for i, message := range raw {
		messages[i], ok = message.(map[string]any)
		require.True(t, ok)
	}
	return messages
}

func threadSentBlocks(t *testing.T, message map[string]any) []map[string]any {
	t.Helper()
	raw, ok := message["content"].([]any)
	require.True(t, ok)
	blocks := make([]map[string]any, len(raw))
	for i, block := range raw {
		blocks[i], ok = block.(map[string]any)
		require.True(t, ok)
	}
	return blocks
}

func TestNewRejectsMessageThreadsOnPlatforms(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		platform Option
	}{
		{"bedrock", WithBedrock()},
		{"vertex", WithVertex("project", "location")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			_, err := New(WithMessageThreads(), tt.platform)
			require.Error(t, err)
		})
	}
}

func TestMessageThreadsContinueToolCallWithItsResultOnly(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, func(index int, _ map[string]any) threadServerReply {
				if index == 0 {
					return threadServerReply{message: threadToolUseMessage("msg_1", "toolu_1")}
				}
				return threadServerReply{message: threadTextMessage("msg_2", "Sunny")}
			})
			model := newThreadModel(t, server.server.URL)
			first := threadPrompt()
			second := append(slices.Clone(first), threadToolCallMessage("toolu_1"), threadToolResultMessage("toolu_1"))

			caller.mustCall(t, model, first, threadWeatherTool())
			require.Equal(t, "Sunny", caller.mustCall(t, model, second, threadWeatherTool()))

			requests := server.recorded()
			require.Len(t, requests, 2)
			requireThreadCreate(t, requests[0])
			require.Contains(t, requests[0].body, "tools")
			requireThreadContinue(t, requests[1], "msg_1")
			messages := threadSentMessages(t, requests[1])
			require.Len(t, messages, 1)
			blocks := threadSentBlocks(t, messages[0])
			require.Len(t, blocks, 1)
			require.Equal(t, "tool_result", blocks[0]["type"])
			require.Equal(t, "toolu_1", blocks[0]["tool_use_id"])
		})
	}
}

func TestMessageThreadsContinueAcrossGenerateAndStream(t *testing.T) {
	t.Parallel()

	server := newFakeThreadServer(t, numberedThreadReply("Hi"))
	model := newThreadModel(t, server.server.URL)
	generate, stream := threadCallers[0], threadCallers[1]
	first := threadPrompt()
	second := threadContinuedPrompt(first, "Hi", "more")
	third := threadContinuedPrompt(second, "Hi", "again")

	generate.mustCall(t, model, first)
	stream.mustCall(t, model, second)
	generate.mustCall(t, model, third)

	requests := server.recorded()
	require.Len(t, requests, 3)
	require.NotContains(t, requests[0].body, "stream")
	requireThreadCreate(t, requests[0])
	require.Equal(t, true, requests[1].body["stream"])
	requireThreadContinue(t, requests[1], "msg_1")
	requireThreadContinue(t, requests[2], "msg_2")
	for _, request := range requests[1:] {
		require.Len(t, threadSentMessages(t, request), 1)
	}
}

func TestMessageThreadsSendBreakpointsOfNewMessagesOnly(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, numberedThreadReply("Hi"))
			model := newThreadModel(t, server.server.URL)
			system := threadCached(threadSystemMessage("Be brief."))
			first := fantasy.Prompt{system, threadCached(threadUserMessage("Hello"))}
			// NOTE: A caller moves its breakpoint to the newest message each step.
			second := fantasy.Prompt{system, threadUserMessage("Hello"), threadAssistantMessage("Hi"), threadCached(threadUserMessage("more"))}

			caller.mustCall(t, model, first)
			caller.mustCall(t, model, second)

			requests := server.recorded()
			require.Len(t, requests, 2)
			requireThreadCreate(t, requests[0])
			requireThreadContinue(t, requests[1], "msg_1")
			messages := threadSentMessages(t, requests[1])
			require.Len(t, messages, 1)
			blocks := threadSentBlocks(t, messages[0])
			require.Equal(t, map[string]any{"type": "ephemeral"}, blocks[len(blocks)-1]["cache_control"])
		})
	}
}

func TestMessageThreadsSendInFullWhenSystemBreakpointIsDropped(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, numberedThreadReply("Hi"))
			model := newThreadModel(t, server.server.URL)
			first := fantasy.Prompt{threadCached(threadSystemMessage("Be brief.")), threadUserMessage("Hello")}
			// NOTE: The thread keeps the breakpoint it was created with, so a continue would still count it.
			second := fantasy.Prompt{threadSystemMessage("Be brief."), threadUserMessage("Hello"), threadAssistantMessage("Hi"), threadUserMessage("more")}

			caller.mustCall(t, model, first)
			caller.mustCall(t, model, second)

			requests := server.recorded()
			require.Len(t, requests, 2)
			requireThreadCreate(t, requests[0])
			requireThreadCreate(t, requests[1])
			require.Len(t, threadSentMessages(t, requests[1]), 3)
		})
	}
}

func TestMessageThreadsSendInFullWhenPinnedFieldsChange(t *testing.T) {
	t.Parallel()

	tools := []fantasy.Tool{threadWeatherTool()}
	required := fantasy.ToolChoiceRequired
	effort := func(effort Effort) fantasy.ProviderOptions {
		return NewProviderOptions(&ProviderOptions{Effort: &effort})
	}
	extraBody := func(body map[string]any) fantasy.ProviderOptions {
		return NewProviderOptions(&ProviderOptions{ExtraBody: body})
	}
	tests := []struct {
		name          string
		first, second fantasy.Call
	}{
		{"tool choice", fantasy.Call{Tools: tools}, fantasy.Call{Tools: tools, ToolChoice: &required}},
		{"effort", fantasy.Call{ProviderOptions: effort(EffortLow)}, fantasy.Call{ProviderOptions: effort(EffortHigh)}},
		{"top level cache control", fantasy.Call{}, fantasy.Call{ProviderOptions: extraBody(map[string]any{"cache_control": map[string]any{"type": "ephemeral"}})}},
		{"extra body field", fantasy.Call{ProviderOptions: extraBody(map[string]any{"metadata": map[string]any{"user_id": "a"}})}, fantasy.Call{ProviderOptions: extraBody(map[string]any{"metadata": map[string]any{"user_id": "b"}})}},
	}
	for _, caller := range threadCallers {
		for _, tt := range tests {
			t.Run(caller.name+"/"+tt.name, func(t *testing.T) {
				t.Parallel()

				server := newFakeThreadServer(t, numberedThreadReply("Hi"))
				model := newThreadModel(t, server.server.URL)
				tt.first.Prompt = threadPrompt()
				tt.second.Prompt = threadContinuedPrompt(tt.first.Prompt, "Hi", "more")

				caller.mustCallWith(t, model, tt.first)
				caller.mustCallWith(t, model, tt.second)

				// NOTE: The server would answer a changed fixed field with an error, so the second request must not be a continue.
				requests := server.recorded()
				require.Len(t, requests, 2)
				requireThreadCreate(t, requests[0])
				requireThreadCreate(t, requests[1])
				require.Len(t, threadSentMessages(t, requests[1]), 3)
			})
		}
	}
}

func TestMessageThreadsSendTopLevelCacheControlOnEveryRequest(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, numberedThreadReply("Hi"))
			model := newThreadModel(t, server.server.URL)
			options := NewProviderOptions(&ProviderOptions{ExtraBody: map[string]any{"cache_control": map[string]any{"type": "ephemeral"}}})
			first := threadPrompt()
			second := threadContinuedPrompt(first, "Hi", "more")

			caller.mustCallWith(t, model, fantasy.Call{Prompt: first, ProviderOptions: options})
			caller.mustCallWith(t, model, fantasy.Call{Prompt: second, ProviderOptions: options})

			requests := server.recorded()
			require.Len(t, requests, 2)
			requireThreadCreate(t, requests[0])
			requireThreadContinue(t, requests[1], "msg_1")
			// NOTE: The top-level breakpoint is a fixed field, so a continue has to repeat it.
			for _, request := range requests {
				require.Equal(t, map[string]any{"type": "ephemeral"}, request.body["cache_control"])
			}
		})
	}
}

func TestMessageThreadsResendInFullWhenServerTurnsThreadDown(t *testing.T) {
	t.Parallel()

	codes := []struct {
		code   string
		status int
	}{
		{"thread_not_found", http.StatusNotFound},
		{"thread_already_continued", http.StatusBadRequest},
		{"thread_continue_in_flight", http.StatusBadRequest},
		{"thread_fingerprint_mismatch", http.StatusBadRequest},
	}
	for _, caller := range threadCallers {
		for _, tt := range codes {
			t.Run(caller.name+"/"+tt.code, func(t *testing.T) {
				t.Parallel()

				numbered := numberedThreadReply("Hi")
				server := newFakeThreadServer(t, func(index int, body map[string]any) threadServerReply {
					if thread, _ := body["thread"].(map[string]any); thread["type"] == "continue" {
						return threadServerReply{errorCode: tt.code, status: tt.status}
					}
					return numbered(index, body)
				})
				model := newThreadModel(t, server.server.URL)
				first := threadPrompt()
				second := threadContinuedPrompt(first, "Hi", "more")
				third := threadContinuedPrompt(second, "Hi", "again")

				caller.mustCall(t, model, first, threadWeatherTool())
				require.Equal(t, "Hi", caller.mustCall(t, model, second, threadWeatherTool()))
				caller.mustCall(t, model, third, threadWeatherTool())

				requests := server.recorded()
				require.Len(t, requests, 5)
				requireThreadCreate(t, requests[0])
				requireThreadContinue(t, requests[1], "msg_1")
				// The same call resends everything, system prompt and tools included.
				requireThreadCreate(t, requests[2])
				require.Contains(t, requests[2].body, "tools")
				require.Len(t, threadSentMessages(t, requests[2]), 3)
				// One refusal does not stop the provider from continuing the resent conversation.
				requireThreadContinue(t, requests[3], "msg_2")
				requireThreadCreate(t, requests[4])
				require.Len(t, threadSentMessages(t, requests[4]), 5)
			})
		}
	}
}

func TestMessageThreadsFallBackToPlainRequestWhenUnsupported(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			numbered := numberedThreadReply("Hi")
			server := newFakeThreadServer(t, func(index int, body map[string]any) threadServerReply {
				if _, threaded := body["thread"]; threaded {
					return threadServerReply{errorCode: "thread_unsupported_request"}
				}
				return numbered(index, body)
			})
			model := newThreadModel(t, server.server.URL)
			first := threadPrompt()
			second := threadContinuedPrompt(first, "Hi", "more")

			require.Equal(t, "Hi", caller.mustCall(t, model, first))
			caller.mustCall(t, model, second)

			requests := server.recorded()
			require.Len(t, requests, 4)
			requireThreadCreate(t, requests[0])
			requireNoThread(t, requests[1])
			require.Len(t, threadSentMessages(t, requests[1]), 1)
			// NOTE: The plain reply is not held by the server, so the next call starts a thread again.
			requireThreadCreate(t, requests[2])
			requireNoThread(t, requests[3])
			require.Len(t, threadSentMessages(t, requests[3]), 3)
		})
	}
}

func TestMessageThreadsSendPlainRequestsOnceStopped(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, refusingContinuesReply("thread_not_found", "Hi"))
			model := newThreadModel(t, server.server.URL)
			prompt := threadPrompt()
			// NOTE: The first call is sent in full, and each of the next ones is refused once.
			for range 1 + messageThreadMaxRefusals {
				caller.mustCall(t, model, prompt)
				prompt = threadContinuedPrompt(prompt, "Hi", "more")
			}
			sent := len(server.recorded())

			caller.mustCall(t, model, prompt)

			requests := server.recorded()
			require.Len(t, requests, sent+1)
			last := requests[len(requests)-1]
			requireNoThread(t, last)
			require.Len(t, threadSentMessages(t, last), len(prompt)-1)
		})
	}
}

func TestMessageThreadsOtherErrorsLoseTheThread(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, refusingContinuesReply("tool_name_conflict", "Hi"))
			model := newThreadModel(t, server.server.URL)
			first := threadPrompt()
			second := threadContinuedPrompt(first, "Hi", "more")

			caller.mustCall(t, model, first)
			_, err := caller.call(model, fantasy.Call{Prompt: second})
			require.Error(t, err)
			caller.mustCall(t, model, second)

			requests := server.recorded()
			require.Len(t, requests, 3)
			requireThreadContinue(t, requests[1], "msg_1")
			requireThreadCreate(t, requests[2])
			require.Len(t, threadSentMessages(t, requests[2]), 3)
		})
	}
}

func TestMessageThreadsSendFullHistoryAfterReplyTheServerMayNotHold(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		for _, stopReason := range []string{"max_tokens", "refusal"} {
			t.Run(caller.name+"/"+stopReason, func(t *testing.T) {
				t.Parallel()

				server := newFakeThreadServer(t, func(index int, _ map[string]any) threadServerReply {
					return threadServerReply{message: threadMessage(
						fmt.Sprintf("msg_%d", index+1), stopReason, map[string]any{"type": "text", "text": "Hi"},
					)}
				})
				model := newThreadModel(t, server.server.URL)
				first := threadPrompt()

				caller.mustCall(t, model, first)
				caller.mustCall(t, model, threadContinuedPrompt(first, "Hi", "more"))

				requests := server.recorded()
				require.Len(t, requests, 2)
				requireThreadCreate(t, requests[1])
				require.Len(t, threadSentMessages(t, requests[1]), 3)
			})
		}
	}
}

func TestMessageThreadsConsumerStopsEarly(t *testing.T) {
	t.Parallel()

	server := newFakeThreadServer(t, numberedThreadReply("Hi"))
	model := newThreadModel(t, server.server.URL)
	first := threadPrompt()

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: first})
	require.NoError(t, err)
	stream(func(part fantasy.StreamPart) bool { return part.Type != fantasy.StreamPartTypeTextDelta })
	threadCallers[1].mustCall(t, model, threadContinuedPrompt(first, "Hi", "more"))

	requests := server.recorded()
	require.Len(t, requests, 2)
	requireThreadCreate(t, requests[1])
	require.Len(t, threadSentMessages(t, requests[1]), 3)
}

func TestMessageThreadsConcurrentCallsContinueOnce(t *testing.T) {
	t.Parallel()

	server := newFakeThreadServer(t, numberedThreadReply("Hi"))
	model := newThreadModel(t, server.server.URL)
	first := threadPrompt()
	second := threadContinuedPrompt(first, "Hi", "more")

	threadCallers[0].mustCall(t, model, first)
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			_, err := model.Generate(context.Background(), fantasy.Call{Prompt: second})
			assert.NoError(t, err)
		})
	}
	wg.Wait()

	requests := server.recorded()
	require.Len(t, requests, 5)
	var continued int
	for _, request := range requests[1:] {
		if request.body["thread"].(map[string]any)["type"] == "continue" {
			continued++
			requireThreadContinue(t, request, "msg_1")
			require.Len(t, threadSentMessages(t, request), 1)
		} else {
			requireThreadCreate(t, request)
			require.Len(t, threadSentMessages(t, request), 3)
		}
	}
	require.Equal(t, 1, continued)
}

func TestMessageThreadsOffSendsNoThread(t *testing.T) {
	t.Parallel()

	for _, caller := range threadCallers {
		t.Run(caller.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, numberedThreadReply("Hi"))
			model := newThreadTestModel(t, server.server.URL)
			first := threadPrompt()

			caller.mustCall(t, model, first, threadWeatherTool())
			caller.mustCall(t, model, threadContinuedPrompt(first, "Hi", "more"), threadWeatherTool())

			requests := server.recorded()
			require.Len(t, requests, 2)
			for _, request := range requests {
				requireNoThread(t, request)
				require.Contains(t, request.body, "tools")
			}
			require.Len(t, threadSentMessages(t, requests[1]), 3)
		})
	}
}

func TestMessageThreadsObjects(t *testing.T) {
	t.Parallel()

	const answer = `{"answer":"hello"}`
	objectSchema := fantasy.Schema{
		Type:       "object",
		Properties: map[string]*fantasy.Schema{"answer": {Type: "string"}},
		Required:   []string{"answer"},
	}
	generate := func(model fantasy.LanguageModel, prompt fantasy.Prompt) error {
		_, err := model.GenerateObject(context.Background(), fantasy.ObjectCall{Prompt: prompt, Schema: objectSchema})
		return err
	}
	stream := func(model fantasy.LanguageModel, prompt fantasy.Prompt) error {
		parts, err := model.StreamObject(context.Background(), fantasy.ObjectCall{Prompt: prompt, Schema: objectSchema})
		if err != nil {
			return err
		}
		for part := range parts {
			if part.Error != nil {
				return part.Error
			}
		}
		return nil
	}
	tests := []struct {
		name string
		call func(model fantasy.LanguageModel, prompt fantasy.Prompt) error
	}{
		{"generate", generate},
		{"stream", stream},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeThreadServer(t, numberedThreadReply(answer))
			model := newThreadModel(t, server.server.URL, WithObjectMode(fantasy.ObjectModeText))
			first := threadPrompt()
			second := threadContinuedPrompt(first, answer, "more")
			third := threadContinuedPrompt(second, answer, "again")

			require.NoError(t, tt.call(model, first))
			require.NoError(t, tt.call(model, second))
			require.NoError(t, tt.call(model, third))

			requests := server.recorded()
			require.Len(t, requests, 3)
			requireThreadCreate(t, requests[0])
			requireThreadContinue(t, requests[1], "msg_1")
			requireThreadContinue(t, requests[2], "msg_2")
		})
	}
}
