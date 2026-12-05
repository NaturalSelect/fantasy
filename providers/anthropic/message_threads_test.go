package anthropic

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/stretchr/testify/require"
)

const threadTestModel = "claude-sonnet-4-20250514"

func threadUser(text string) anthropic.BetaMessageParam {
	return anthropic.NewBetaUserMessage(anthropic.NewBetaTextBlock(text))
}

func threadToolResult(toolUseID string) anthropic.BetaMessageParam {
	return anthropic.NewBetaUserMessage(anthropic.NewBetaToolResultBlock(toolUseID, "sunny", false))
}

func threadAssistant(text string, toolUseIDs ...string) anthropic.BetaMessageParam {
	var content []anthropic.BetaContentBlockParamUnion
	if text != "" {
		content = append(content, anthropic.NewBetaTextBlock(text))
	}
	for _, id := range toolUseIDs {
		content = append(content, anthropic.NewBetaToolUseBlock(id, map[string]any{"city": "Paris"}, "weather"))
	}
	return anthropic.BetaMessageParam{OfAssistant: &anthropic.BetaAssistantMessageParam{Content: content}}
}

func threadRequest(system string, messages ...anthropic.BetaMessageParam) messagesRequest {
	return messagesRequest{
		params: anthropic.BetaMessageNewParams{
			Model:     threadTestModel,
			MaxTokens: 1024,
			System:    []anthropic.BetaTextBlockParam{{Text: system}},
			Messages:  messages,
		},
		rawTools: []json.RawMessage{json.RawMessage(`{"name":"weather","input_schema":{"type":"object"}}`)},
	}
}

func threadReply(id string, stopReason anthropic.BetaStopReason, text string, toolUseIDs ...string) anthropic.BetaMessage {
	reply := anthropic.BetaMessage{ID: id, StopReason: stopReason}
	if text != "" {
		reply.Content = append(reply.Content, anthropic.BetaContentBlockUnion{Type: "text", Text: text})
	}
	for _, toolUseID := range toolUseIDs {
		reply.Content = append(reply.Content, anthropic.BetaContentBlockUnion{Type: "tool_use", ID: toolUseID, Name: "weather"})
	}
	return reply
}

func toolUseReply(id, toolUseID string) anthropic.BetaMessage {
	return threadReply(id, anthropic.BetaStopReasonToolUse, "", toolUseID)
}

func threadAPIError(t *testing.T, status int, code string) error {
	t.Helper()

	apiErr := &anthropic.Error{}
	envelope := fmt.Sprintf(`{"type":"error","error":{"type":"invalid_request_error","message":"x","details":{"error_code":%q}}}`, code)
	require.NoError(t, apiErr.UnmarshalJSON([]byte(envelope)))
	apiErr.StatusCode = status
	return apiErr
}

func threadKind(request messagesRequest) string {
	switch {
	case request.params.Thread.OfCreate != nil:
		return "create"
	case request.params.Thread.OfContinue != nil:
		return "continue"
	}
	return "plain"
}

func threadKinds(requests []messagesRequest) []string {
	kinds := make([]string, len(requests))
	for i, request := range requests {
		kinds[i] = threadKind(request)
	}
	return kinds
}

func hasThreadBeta(request messagesRequest) bool {
	return slices.Contains(request.params.Betas, anthropic.AnthropicBetaMessageThreads2026_08_12)
}

type scriptedThreadSend struct {
	requests []messagesRequest
	errs     []error
}

func (s *scriptedThreadSend) send(request messagesRequest) error {
	i := len(s.requests)
	s.requests = append(s.requests, request)
	if i < len(s.errs) {
		return s.errs[i]
	}
	return nil
}

// callThread runs one call whose requests the server answers with errs in order, then with success.
func callThread(t *testing.T, threads *messageThreads, request messagesRequest, errs ...error) (*scriptedThreadSend, *messageThreadAttempt, error) {
	t.Helper()

	attempt, err := threads.beginAttempt(request)
	require.NoError(t, err)
	script := &scriptedThreadSend{errs: errs}
	return script, attempt, attempt.send(script.send)
}

// completeThreadCall runs one successful call and records its reply.
func completeThreadCall(t *testing.T, threads *messageThreads, request messagesRequest, reply anthropic.BetaMessage) []messagesRequest {
	t.Helper()

	script, attempt, err := callThread(t, threads, request)
	require.NoError(t, err)
	attempt.record(reply)
	return script.requests
}

// holdThread records a thread without a call, as if the server held request answered by replyID.
func holdThread(t *testing.T, threads *messageThreads, request messagesRequest, replyID string, reply assistantReply) {
	t.Helper()

	state, err := threadStateOf(request)
	require.NoError(t, err)
	threads.add(messageThread{state: state, replyID: replyID, reply: reply, storedAt: threads.now()}, false)
}

func requireSingleRequest(t *testing.T, requests []messagesRequest, kind string) messagesRequest {
	t.Helper()

	require.Equal(t, []string{kind}, threadKinds(requests))
	return requests[0]
}

func TestMessageThreadsContinueConversation(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()

	first := requireSingleRequest(t, completeThreadCall(
		t, threads,
		threadRequest("be brief", threadUser("weather?")),
		toolUseReply("msg_1", "toolu_1"),
	), "create")
	require.True(t, hasThreadBeta(first))
	require.Len(t, first.params.System, 1)
	require.Len(t, first.rawTools, 1)

	second := requireSingleRequest(t, completeThreadCall(
		t, threads,
		threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1")),
		threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny"),
	), "continue")
	require.True(t, hasThreadBeta(second))
	require.Equal(t, "msg_1", second.params.Thread.OfContinue.PreviousMessageID)
	require.Empty(t, second.params.System)
	require.Empty(t, second.rawTools)
	require.Equal(t, []anthropic.BetaMessageParam{threadToolResult("toolu_1")}, second.params.Messages)

	third := requireSingleRequest(t, completeThreadCall(
		t, threads,
		threadRequest(
			"be brief",
			threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"),
			threadAssistant("sunny"), threadUser("thanks"),
		),
		threadReply("msg_3", anthropic.BetaStopReasonEndTurn, "welcome"),
	), "continue")
	require.Equal(t, "msg_2", third.params.Thread.OfContinue.PreviousMessageID)
	require.Equal(t, []anthropic.BetaMessageParam{threadUser("thanks")}, third.params.Messages)
}

func TestMessageThreadsContinueAfterBreakpointsMove(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	mark := anthropic.NewBetaCacheControlEphemeralParam()

	marked := threadRequest("be brief", threadUser("weather?"))
	marked.params.System[0].CacheControl = mark
	marked.params.Messages[0].OfUser.Content[0].OfText.CacheControl = mark
	marked.rawTools = []json.RawMessage{json.RawMessage(`{"name":"weather","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}`)}
	requireSingleRequest(t, completeThreadCall(t, threads, marked, toolUseReply("msg_1", "toolu_1")), "create")

	moved := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))
	// NOTE: Only message breakpoints can move, because the thread keeps the ones on the system prompt and tools.
	moved.params.System[0].CacheControl = mark
	moved.rawTools = marked.rawTools
	moved.params.Messages[2].OfUser.Content[0].OfToolResult.CacheControl = mark
	second := requireSingleRequest(t, completeThreadCall(t, threads, moved, threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny")), "continue")

	require.Len(t, second.params.Messages, 1)
	sent, err := json.Marshal(second.params.Messages[0])
	require.NoError(t, err)
	require.Contains(t, string(sent), `"cache_control"`, "the breakpoint on the new message is still sent")
}

func TestMessageThreadsContinueWhenMessageTTLChanges(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	longLived := anthropic.NewBetaCacheControlEphemeralParam()
	longLived.TTL = anthropic.BetaCacheControlEphemeralTTLTTL1h
	first := threadRequest("be brief", threadUser("weather?"))
	first.params.Messages[0].OfUser.Content[0].OfText.CacheControl = longLived
	requireSingleRequest(t, completeThreadCall(t, threads, first, toolUseReply("msg_1", "toolu_1")), "create")

	// NOTE: The caller drops the old breakpoint and puts a one hour one on the newest message.
	next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))
	next.params.Messages[2].OfUser.Content[0].OfToolResult.CacheControl = longLived
	second := requireSingleRequest(t, completeThreadCall(t, threads, next, threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny")), "continue")

	sent, err := json.Marshal(second.params.Messages)
	require.NoError(t, err)
	require.Contains(t, string(sent), `"cache_control":{"ttl":"1h","type":"ephemeral"}`)
}

func TestMessageThreadsContinueWhenBetasAreReordered(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	first := threadRequest("be brief", threadUser("weather?"))
	first.params.Betas = []anthropic.AnthropicBeta{anthropic.AnthropicBetaComputerUse2025_01_24, anthropic.AnthropicBetaOutput128k2025_02_19}
	requireSingleRequest(t, completeThreadCall(t, threads, first, toolUseReply("msg_1", "toolu_1")), "create")

	next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))
	next.params.Betas = []anthropic.AnthropicBeta{anthropic.AnthropicBetaOutput128k2025_02_19, anthropic.AnthropicBetaComputerUse2025_01_24}

	requireSingleRequest(t, completeThreadCall(t, threads, next, threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny")), "continue")
}

func TestDigestWithoutCacheControl(t *testing.T) {
	t.Parallel()

	mark := anthropic.NewBetaCacheControlEphemeralParam()
	plain := threadToolResult("toolu_1")
	marked := threadToolResult("toolu_1")
	marked.OfUser.Content[0].OfToolResult.CacheControl = mark
	marked.OfUser.Content[0].OfToolResult.Content[0].OfText.CacheControl = mark

	plainDigest, err := digestWithoutCacheControl(plain)
	require.NoError(t, err)
	markedDigest, err := digestWithoutCacheControl(marked)
	require.NoError(t, err)
	require.Equal(t, plainDigest, markedDigest)

	otherDigest, err := digestWithoutCacheControl(threadToolResult("toolu_2"))
	require.NoError(t, err)
	require.NotEqual(t, plainDigest, otherDigest)

	withKey := func(value string) anthropic.BetaMessageParam {
		return anthropic.BetaMessageParam{OfAssistant: &anthropic.BetaAssistantMessageParam{Content: []anthropic.BetaContentBlockParamUnion{
			anthropic.NewBetaToolUseBlock("toolu_1", map[string]any{"cache_control": value}, "configure"),
		}}}
	}
	first, err := digestWithoutCacheControl(withKey("on"))
	require.NoError(t, err)
	second, err := digestWithoutCacheControl(withKey("off"))
	require.NoError(t, err)
	require.NotEqual(t, first, second, "a cache_control key in tool input is data, not a breakpoint")
}

func TestMessageThreadsSendInFullWhenHistoryChanged(t *testing.T) {
	t.Parallel()

	history := func() []anthropic.BetaMessageParam {
		return []anthropic.BetaMessageParam{threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1")}
	}
	mark := anthropic.NewBetaCacheControlEphemeralParam()
	markedTools := []json.RawMessage{json.RawMessage(`{"name":"weather","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}`)}
	tests := []struct {
		name string
		// NOTE: setup shapes both requests, so only change tells them apart.
		setup  func(request *messagesRequest)
		change func(request *messagesRequest)
	}{
		{name: "earlier message edited", change: func(r *messagesRequest) { r.params.Messages[0] = threadUser("another question") }},
		{name: "system prompt changed", change: func(r *messagesRequest) { r.params.System[0].Text = "be verbose" }},
		{name: "tools changed", change: func(r *messagesRequest) {
			r.rawTools = []json.RawMessage{json.RawMessage(`{"name":"time","input_schema":{"type":"object"}}`)}
		}},
		{name: "model changed", change: func(r *messagesRequest) { r.params.Model = "claude-haiku-4-5-20251001" }},
		{name: "replayed reply edited", change: func(r *messagesRequest) { r.params.Messages[1] = threadAssistant("let me check", "toolu_1") }},
		{name: "replayed tool use id changed", change: func(r *messagesRequest) { r.params.Messages[1] = threadAssistant("", "toolu_9") }},
		{name: "reply replaced by a user message", change: func(r *messagesRequest) { r.params.Messages[1] = threadUser("hello") }},
		{name: "no message after the reply", change: func(r *messagesRequest) { r.params.Messages = r.params.Messages[:2] }},
		{
			name:   "system breakpoint dropped",
			setup:  func(r *messagesRequest) { r.params.System[0].CacheControl = mark },
			change: func(r *messagesRequest) { r.params.System[0].CacheControl = anthropic.BetaCacheControlEphemeralParam{} },
		},
		{
			name:  "system breakpoint TTL changed",
			setup: func(r *messagesRequest) { r.params.System[0].CacheControl = mark },
			change: func(r *messagesRequest) {
				r.params.System[0].CacheControl.TTL = anthropic.BetaCacheControlEphemeralTTLTTL1h
			},
		},
		{
			name:   "tools breakpoint dropped",
			setup:  func(r *messagesRequest) { r.rawTools = markedTools },
			change: func(r *messagesRequest) { r.rawTools = threadRequest("").rawTools },
		},
		{name: "tool choice changed", change: func(r *messagesRequest) {
			r.params.ToolChoice = anthropic.BetaToolChoiceUnionParam{OfAny: &anthropic.BetaToolChoiceAnyParam{}}
		}},
		{name: "thinking changed", change: func(r *messagesRequest) {
			r.params.Thinking = anthropic.BetaThinkingConfigParamOfEnabled(2048)
		}},
		{
			name: "output config changed",
			setup: func(r *messagesRequest) {
				r.params.OutputConfig = anthropic.BetaOutputConfigParam{Effort: anthropic.BetaOutputConfigEffortLow}
			},
			change: func(r *messagesRequest) {
				r.params.OutputConfig = anthropic.BetaOutputConfigParam{Effort: anthropic.BetaOutputConfigEffortHigh}
			},
		},
		{name: "beta added", change: func(r *messagesRequest) {
			r.params.Betas = []anthropic.AnthropicBeta{anthropic.AnthropicBetaComputerUse2025_01_24}
		}},
		{name: "top level cache control added", change: func(r *messagesRequest) {
			r.extraBody = map[string]any{"cache_control": map[string]any{"type": "ephemeral"}}
		}},
		{
			name:   "extra body field changed",
			setup:  func(r *messagesRequest) { r.extraBody = map[string]any{"metadata": map[string]any{"user_id": "a"}} },
			change: func(r *messagesRequest) { r.extraBody = map[string]any{"metadata": map[string]any{"user_id": "b"}} },
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			threads := newMessageThreads()
			first := threadRequest("be brief", threadUser("weather?"))
			next := threadRequest("be brief", history()...)
			if tt.setup != nil {
				tt.setup(&first)
				tt.setup(&next)
			}
			requireSingleRequest(t, completeThreadCall(t, threads, first, toolUseReply("msg_1", "toolu_1")), "create")

			tt.change(&next)
			sent := requireSingleRequest(t, completeThreadCall(t, threads, next, toolUseReply("msg_2", "toolu_2")), "create")

			require.Len(t, sent.params.Messages, len(next.params.Messages))
			require.NotEmpty(t, sent.params.System)
			require.NotEmpty(t, sent.rawTools)
		})
	}
}

func TestMessageThreadsTakeEachThreadOnce(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))
	next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))

	_, first, err := callThread(t, threads, next)
	require.NoError(t, err)
	_, second, err := callThread(t, threads, next)
	require.NoError(t, err)

	require.Equal(t, "continue", threadKind(first.request))
	require.Equal(t, "create", threadKind(second.request), "the server lets a reply be continued only once")
}

func TestMessageThreadsPreferLongestThread(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	short := threadRequest("be brief", threadUser("first"))
	long := threadRequest("be brief", threadUser("first"), threadAssistant("one"), threadUser("second"))
	holdThread(t, threads, long, "msg_long", assistantReply{text: "two"})
	holdThread(t, threads, short, "msg_short", assistantReply{text: "one"})

	sent := requireSingleRequest(t, completeThreadCall(
		t, threads,
		threadRequest("be brief", threadUser("first"), threadAssistant("one"), threadUser("second"), threadAssistant("two"), threadUser("third")),
		threadReply("msg_next", anthropic.BetaStopReasonEndTurn, "three"),
	), "continue")

	require.Equal(t, "msg_long", sent.params.Thread.OfContinue.PreviousMessageID)
	require.Equal(t, []anthropic.BetaMessageParam{threadUser("third")}, sent.params.Messages)
	require.Len(t, threads.threads, 2, "the thread that was not used stays")
}

func TestMessageThreadsEvictOldest(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	conversation := func(i int) []anthropic.BetaMessageParam {
		return []anthropic.BetaMessageParam{threadUser(fmt.Sprintf("question %d", i))}
	}
	for i := range messageThreadLimit + 1 {
		holdThread(t, threads, threadRequest("be brief", conversation(i)...), fmt.Sprintf("msg_%d", i), assistantReply{text: "answer"})
	}
	require.Len(t, threads.threads, messageThreadLimit)

	followUp := func(i int) messagesRequest {
		return threadRequest("be brief", append(conversation(i), threadAssistant("answer"), threadUser("more"))...)
	}
	require.Equal(t, "create", threadKind(completeThreadCall(t, threads, followUp(0), threadReply("x", anthropic.BetaStopReasonEndTurn, "ok"))[0]))
	require.Equal(t, "continue", threadKind(completeThreadCall(t, threads, followUp(messageThreadLimit), threadReply("y", anthropic.BetaStopReasonEndTurn, "ok"))[0]))
}

func TestMessageThreadsExpire(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		age  time.Duration
		want string
	}{
		{name: "fresh thread", age: messageThreadLifetime - time.Second, want: "continue"},
		{name: "old thread", age: messageThreadLifetime + time.Second, want: "create"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			clock := time.Date(2026, 12, 5, 10, 0, 0, 0, time.UTC)
			threads := newMessageThreads()
			threads.now = func() time.Time { return clock }
			completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))

			clock = clock.Add(tt.age)
			sent := completeThreadCall(
				t, threads,
				threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1")),
				threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny"),
			)
			require.Equal(t, []string{tt.want}, threadKinds(sent))
		})
	}
}

func TestMessageThreadsSendInFullWhenTheServerLostTheThread(t *testing.T) {
	t.Parallel()

	for _, code := range []anthropic.ErrorCode{
		anthropic.ErrorCodeThreadNotFound,
		anthropic.ErrorCodeThreadAlreadyContinued,
		anthropic.ErrorCodeThreadContinueInFlight,
		anthropic.ErrorCodeThreadFingerprintMismatch,
	} {
		t.Run(string(code), func(t *testing.T) {
			t.Parallel()

			threads := newMessageThreads()
			completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))
			next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))

			script, attempt, err := callThread(t, threads, next, threadAPIError(t, 400, string(code)))
			require.NoError(t, err)

			require.Equal(t, []string{"continue", "create"}, threadKinds(script.requests))
			create := script.requests[1]
			require.Len(t, create.params.Messages, 3, "the whole conversation is sent again")
			require.NotEmpty(t, create.params.System)
			require.NotEmpty(t, create.rawTools)
			require.Equal(t, 1, threads.refusals)

			attempt.record(threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny"))
			require.Equal(t, 1, threads.refusals, "a refused continue is not a success")
			require.Len(t, threads.threads, 1, "the replacement thread is kept")
		})
	}
}

func TestMessageThreadsDoNotRetryACreate(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	script, _, err := callThread(t, threads, threadRequest("be brief", threadUser("weather?")), threadAPIError(t, 404, string(anthropic.ErrorCodeThreadNotFound)))

	require.Error(t, err)
	require.Equal(t, []string{"create"}, threadKinds(script.requests))
	require.Zero(t, threads.refusals)
}

func TestMessageThreadsSendPlainRequestWhenThreadsAreUnsupported(t *testing.T) {
	t.Parallel()

	unsupported := func(t *testing.T) error {
		return threadAPIError(t, 400, string(anthropic.ErrorCodeThreadUnsupportedRequest))
	}
	t.Run("on create", func(t *testing.T) {
		t.Parallel()

		threads := newMessageThreads()
		script, attempt, err := callThread(t, threads, threadRequest("be brief", threadUser("weather?")), unsupported(t))
		require.NoError(t, err)
		attempt.record(threadReply("msg_1", anthropic.BetaStopReasonEndTurn, "sunny"))

		require.Equal(t, []string{"create", "plain"}, threadKinds(script.requests))
		require.False(t, hasThreadBeta(script.requests[1]))
		require.NotEmpty(t, script.requests[1].params.System)
		require.NotEmpty(t, script.requests[1].rawTools)
		require.Empty(t, threads.threads, "a plain call leaves no thread to continue")
	})
	t.Run("on continue", func(t *testing.T) {
		t.Parallel()

		threads := newMessageThreads()
		completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))
		next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))

		script, _, err := callThread(t, threads, next, unsupported(t))
		require.NoError(t, err)
		require.Equal(t, []string{"continue", "plain"}, threadKinds(script.requests))
		require.Len(t, script.requests[1].params.Messages, 3)
		require.Equal(t, 1, threads.refusals)
	})
}

func TestMessageThreadsPassOtherErrorsThrough(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		err  func(t *testing.T) error
	}{
		{name: "plain error", err: func(*testing.T) error { return errors.New("connection reset") }},
		{name: "unrelated API error", err: func(t *testing.T) error { return threadAPIError(t, 429, "rate_limited") }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			threads := newMessageThreads()
			completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))
			next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))

			wantErr := tt.err(t)
			script, _, err := callThread(t, threads, next, wantErr)

			require.Equal(t, wantErr, err)
			require.Equal(t, []string{"continue"}, threadKinds(script.requests))
			require.Zero(t, threads.refusals)

			retry := requireSingleRequest(t, completeThreadCall(t, threads, next, threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny")), "create")
			require.Len(t, retry.params.Messages, 3, "the failed call used up the thread")
		})
	}
}

func TestMessageThreadsSendAtMostThreeRequests(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))
	next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))

	finalErr := threadAPIError(t, 400, string(anthropic.ErrorCodeThreadUnsupportedRequest))
	script, _, err := callThread(
		t, threads, next,
		threadAPIError(t, 404, string(anthropic.ErrorCodeThreadNotFound)),
		threadAPIError(t, 400, string(anthropic.ErrorCodeThreadUnsupportedRequest)),
		finalErr,
	)

	require.Equal(t, finalErr, err)
	require.Equal(t, []string{"continue", "create", "plain"}, threadKinds(script.requests))
}

func TestMessageThreadsStopAfterRepeatedRefusals(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	for range messageThreadMaxRefusals {
		require.False(t, threads.stopped())
		threads.refuse()
	}
	require.True(t, threads.stopped())

	sent := requireSingleRequest(t, completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")),
		threadReply("msg_1", anthropic.BetaStopReasonEndTurn, "sunny")), "plain")
	require.False(t, hasThreadBeta(sent))
	require.Empty(t, threads.threads)
}

func TestMessageThreadsResetRefusalsOnSuccessfulContinue(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), toolUseReply("msg_1", "toolu_1"))
	threads.refuse()
	threads.refuse()

	completeThreadCall(t, threads,
		threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1")),
		threadReply("msg_2", anthropic.BetaStopReasonEndTurn, "sunny"))

	require.Zero(t, threads.refusals)
}

func TestMessageThreadsRecordOnlyHeldReplies(t *testing.T) {
	t.Parallel()

	fallback := threadReply("msg_1", anthropic.BetaStopReasonEndTurn, "sunny")
	require.NoError(t, json.Unmarshal([]byte(`[{"type":"message","input_tokens":1,"output_tokens":1},{"type":"fallback_message","input_tokens":1,"output_tokens":1}]`), &fallback.Usage.Iterations))

	tests := []struct {
		name  string
		reply anthropic.BetaMessage
		held  bool
	}{
		{name: "end of turn", reply: threadReply("msg_1", anthropic.BetaStopReasonEndTurn, "sunny"), held: true},
		{name: "tool use", reply: toolUseReply("msg_1", "toolu_1"), held: true},
		{name: "stop sequence", reply: threadReply("msg_1", anthropic.BetaStopReasonStopSequence, "sunny"), held: true},
		{name: "max tokens", reply: threadReply("msg_1", anthropic.BetaStopReasonMaxTokens, "sun")},
		{name: "refusal", reply: threadReply("msg_1", anthropic.BetaStopReasonRefusal, "")},
		{name: "pause turn", reply: threadReply("msg_1", anthropic.BetaStopReasonPauseTurn, "sunny")},
		{name: "fallback model", reply: fallback},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			threads := newMessageThreads()
			completeThreadCall(t, threads, threadRequest("be brief", threadUser("weather?")), tt.reply)
			require.Equal(t, tt.held, len(threads.threads) == 1)
		})
	}
}

func TestMessageThreadsKeepTheCallersRequestIntact(t *testing.T) {
	t.Parallel()

	threads := newMessageThreads()
	computerUse := []anthropic.AnthropicBeta{anthropic.AnthropicBetaComputerUse2025_01_24}
	first := threadRequest("be brief", threadUser("weather?"))
	first.params.Betas = computerUse
	completeThreadCall(t, threads, first, toolUseReply("msg_1", "toolu_1"))
	next := threadRequest("be brief", threadUser("weather?"), threadAssistant("", "toolu_1"), threadToolResult("toolu_1"))
	next.params.Betas = computerUse

	script, _, err := callThread(t, threads, next, threadAPIError(t, 404, string(anthropic.ErrorCodeThreadNotFound)))
	require.NoError(t, err)

	require.Len(t, next.params.Messages, 3)
	require.NotEmpty(t, next.params.System)
	require.NotEmpty(t, next.rawTools)
	require.Equal(t, []anthropic.AnthropicBeta{anthropic.AnthropicBetaComputerUse2025_01_24}, next.params.Betas)
	for _, request := range script.requests {
		betas := make([]string, len(request.params.Betas))
		for i, beta := range request.params.Betas {
			betas[i] = string(beta)
		}
		require.Contains(t, strings.Join(betas, ","), "computer-use-2025-01-24", "other betas stay on every request")
		require.True(t, hasThreadBeta(request))
	}
}
