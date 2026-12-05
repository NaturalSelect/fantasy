package anthropic

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"slices"
	"sync"
	"time"

	"charm.land/fantasy"
	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/packages/ssestream"
)

const (
	messageThreadLimit       = 256
	messageThreadMaxRefusals = 3
	// NOTE: The API holds a thread for about five minutes, so an older one is taken as gone.
	messageThreadLifetime = 5 * time.Minute
)

type threadDigest = [sha256.Size]byte

// NOTE: Only blocks and the blocks nested under content are walked, because a cache_control key in free-form input is not a breakpoint.
func stripCacheControl(value any) {
	switch value := value.(type) {
	case []any:
		for _, item := range value {
			stripCacheControl(item)
		}
	case map[string]any:
		delete(value, "cache_control")
		stripCacheControl(value["content"])
	}
}

// NOTE: A round trip through a generic value sorts map keys, so the order of extra fields cannot change a digest.
func digestJSON(strip bool, values ...any) (threadDigest, error) {
	hash := sha256.New()
	for _, value := range values {
		data, err := json.Marshal(value)
		if err != nil {
			return threadDigest{}, err
		}
		var decoded any
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.UseNumber()
		if err := decoder.Decode(&decoded); err != nil {
			return threadDigest{}, err
		}
		if strip {
			stripCacheControl(decoded)
		}
		if data, err = json.Marshal(decoded); err != nil {
			return threadDigest{}, err
		}
		hash.Write(data)
	}
	var digest threadDigest
	hash.Sum(digest[:0])
	return digest, nil
}

func digestOf(values ...any) (threadDigest, error) {
	return digestJSON(false, values...)
}

// NOTE: A message breakpoint can move between calls, but the server cannot move or drop one it has seen.
func digestWithoutCacheControl(values ...any) (threadDigest, error) {
	return digestJSON(true, values...)
}

// NOTE: Text and tool use ids are what tell a replayed reply from the one the server stored.
type assistantReply struct {
	text       string
	toolUseIDs []string
}

func assistantReplyOfMessage(message anthropic.BetaMessage) assistantReply {
	var reply assistantReply
	for _, block := range message.Content {
		switch block.Type {
		case "text":
			reply.text += block.Text
		case "tool_use", "server_tool_use":
			reply.toolUseIDs = append(reply.toolUseIDs, block.ID)
		}
	}
	return reply
}

func replayedAssistantReply(message anthropic.BetaMessageParam) (assistantReply, bool) {
	if message.OfAssistant == nil {
		return assistantReply{}, false
	}
	var reply assistantReply
	for _, block := range message.OfAssistant.Content {
		switch {
		case block.OfText != nil:
			reply.text += block.OfText.Text
		case block.OfToolUse != nil:
			reply.toolUseIDs = append(reply.toolUseIDs, block.OfToolUse.ID)
		case block.OfServerToolUse != nil:
			reply.toolUseIDs = append(reply.toolUseIDs, block.OfServerToolUse.ID)
		}
	}
	return reply, true
}

func (r assistantReply) sameAs(other assistantReply) bool {
	return r.text == other.text && slices.Equal(r.toolUseIDs, other.toolUseIDs)
}

type threadState struct {
	// NOTE: The server keeps the system prompt, tools and their breakpoints, and a fingerprint of the other fixed fields, so all of them must match.
	pinnedFieldsDigest threadDigest
	messageDigests     []threadDigest
}

func threadStateOf(request messagesRequest) (threadState, error) {
	params := request.params
	pinnedFieldsDigest, err := digestOf(
		params.Model, params.System, request.rawTools, params.ToolChoice, params.Thinking, params.OutputConfig,
		slices.Sorted(slices.Values(params.Betas)), request.extraBody,
	)
	if err != nil {
		return threadState{}, err
	}
	messageDigests := make([]threadDigest, len(params.Messages))
	for i, message := range params.Messages {
		if messageDigests[i], err = digestWithoutCacheControl(message); err != nil {
			return threadState{}, err
		}
	}
	return threadState{pinnedFieldsDigest: pinnedFieldsDigest, messageDigests: messageDigests}, nil
}

type messageThread struct {
	state    threadState
	replyID  string
	reply    assistantReply
	storedAt time.Time
}

func (t messageThread) continuedBy(next threadState, messages []anthropic.BetaMessageParam, now time.Time) ([]anthropic.BetaMessageParam, bool) {
	known := len(t.state.messageDigests)
	switch {
	case now.Sub(t.storedAt) > messageThreadLifetime,
		t.state.pinnedFieldsDigest != next.pinnedFieldsDigest,
		len(messages) < known+2,
		!slices.Equal(next.messageDigests[:known], t.state.messageDigests):
		return nil, false
	}
	reply, ok := replayedAssistantReply(messages[known])
	if !ok || !reply.sameAs(t.reply) {
		return nil, false
	}
	return messages[known+1:], true
}

type messageThreads struct {
	mu sync.Mutex
	// NOTE: Oldest first, so eviction drops from the front.
	threads  []messageThread
	refusals int
	now      func() time.Time
}

func newMessageThreads() *messageThreads {
	return &messageThreads{now: time.Now}
}

func (m *messageThreads) stopped() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.refusals >= messageThreadMaxRefusals
}

func (m *messageThreads) take(next threadState, messages []anthropic.BetaMessageParam) (messageThread, []anthropic.BetaMessageParam, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()

	best := -1
	var added []anthropic.BetaMessageParam
	for i, thread := range m.threads {
		continued, ok := thread.continuedBy(next, messages, m.now())
		if ok && (best < 0 || len(thread.state.messageDigests) > len(m.threads[best].state.messageDigests)) {
			best, added = i, continued
		}
	}
	if best < 0 {
		return messageThread{}, nil, false
	}
	thread := m.threads[best]
	m.threads = slices.Delete(m.threads, best, best+1)
	return thread, added, true
}

func (m *messageThreads) add(thread messageThread, continued bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if continued {
		m.refusals = 0
	}
	m.threads = append(m.threads, thread)
	if excess := len(m.threads) - messageThreadLimit; excess > 0 {
		m.threads = slices.Delete(m.threads, 0, excess)
	}
}

func (m *messageThreads) refuse() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.refusals++
}

func (m *messageThreads) beginAttempt(request messagesRequest) (*messageThreadAttempt, error) {
	attempt := &messageThreadAttempt{threads: m, plain: request, request: request}
	if m.stopped() {
		return attempt, nil
	}
	state, err := threadStateOf(request)
	if err != nil {
		return nil, err
	}
	attempt.state = &state
	if thread, added, ok := m.take(state, request.params.Messages); ok {
		attempt.request = request.continuingThread(thread.replyID, added)
		attempt.continued = true
	} else {
		attempt.request = request.creatingThread()
	}
	return attempt, nil
}

type messageThreadAttempt struct {
	threads *messageThreads
	// NOTE: The plain request is what a call falls back to when the server turns its thread down.
	plain messagesRequest
	// NOTE: Nil when nothing of this call is recorded.
	state     *threadState
	request   messagesRequest
	continued bool
}

func (a *messageThreadAttempt) send(sendRequest func(messagesRequest) error) error {
	err := sendRequest(a.request)
	for range 2 {
		next, ok := a.fallbackFor(err)
		if !ok {
			return err
		}
		a.threads.refuse()
		a.request = next
		err = sendRequest(a.request)
	}
	return err
}

func (a *messageThreadAttempt) fallbackFor(err error) (messagesRequest, bool) {
	apiErr, ok := errors.AsType[*anthropic.Error](err)
	if !ok {
		return messagesRequest{}, false
	}
	thread := a.request.params.Thread
	switch apiErr.ErrorCode() {
	case anthropic.ErrorCodeThreadNotFound,
		anthropic.ErrorCodeThreadAlreadyContinued,
		anthropic.ErrorCodeThreadContinueInFlight,
		anthropic.ErrorCodeThreadFingerprintMismatch:
		if thread.OfContinue != nil {
			a.continued = false
			return a.plain.creatingThread(), true
		}
	case anthropic.ErrorCodeThreadUnsupportedRequest:
		if thread.OfContinue != nil || thread.OfCreate != nil {
			a.state = nil
			return a.plain, true
		}
	}
	return messagesRequest{}, false
}

func (a *messageThreadAttempt) record(reply anthropic.BetaMessage) {
	if a.state == nil || !heldByServer(reply) {
		return
	}
	a.threads.add(messageThread{
		state:    *a.state,
		replyID:  reply.ID,
		reply:    assistantReplyOfMessage(reply),
		storedAt: a.threads.now(),
	}, a.continued)
}

// NOTE: A refusal or a cut-off reply may be held in a form no continue request can extend, and a fallback model's reply is not stored.
func heldByServer(reply anthropic.BetaMessage) bool {
	switch reply.StopReason {
	case anthropic.BetaStopReasonEndTurn, anthropic.BetaStopReasonToolUse, anthropic.BetaStopReasonStopSequence:
	default:
		return false
	}
	return !slices.ContainsFunc(reply.Usage.Iterations, func(iteration anthropic.BetaIterationsUsageItemUnion) bool {
		return iteration.Type == "fallback_message"
	})
}

func (a languageModel) createMessage(ctx context.Context, call fantasy.Call, request messagesRequest) (*anthropic.BetaMessage, error) {
	if a.threads == nil {
		return a.client.Beta.Messages.New(ctx, request.params, request.options(call)...)
	}
	attempt, err := a.threads.beginAttempt(request)
	if err != nil {
		return nil, err
	}
	var response *anthropic.BetaMessage
	err = attempt.send(func(request messagesRequest) (err error) {
		response, err = a.client.Beta.Messages.New(ctx, request.params, request.options(call)...)
		return err
	})
	if err != nil {
		return nil, err
	}
	if response != nil {
		attempt.record(*response)
	}
	return response, nil
}

// NOTE: The returned func records the finished message, so the caller runs it once the stream has ended.
func (a languageModel) openMessageStream(ctx context.Context, call fantasy.Call, request messagesRequest) (*ssestream.Stream[anthropic.BetaRawMessageStreamEventUnion], func(anthropic.BetaMessage)) {
	if a.threads == nil {
		return a.client.Beta.Messages.NewStreaming(ctx, request.params, request.streamOptions(call)...), func(anthropic.BetaMessage) {}
	}
	attempt, err := a.threads.beginAttempt(request)
	if err != nil {
		return ssestream.NewStream[anthropic.BetaRawMessageStreamEventUnion](nil, err), func(anthropic.BetaMessage) {}
	}
	var stream *ssestream.Stream[anthropic.BetaRawMessageStreamEventUnion]
	// NOTE: The stream carries the error, so a refusal before the first event is seen here.
	_ = attempt.send(func(request messagesRequest) error {
		if stream != nil {
			_ = stream.Close()
		}
		stream = a.client.Beta.Messages.NewStreaming(ctx, request.params, request.streamOptions(call)...)
		return stream.Err()
	})
	return stream, attempt.record
}
