package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"sync"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func socketPool(t *testing.T, p fantasy.Provider) *responsesSocketPool {
	t.Helper()
	typed, ok := p.(*provider)
	require.True(t, ok)
	require.NotNil(t, typed.responsesSockets)
	return typed.responsesSockets
}

func streamFinish(t *testing.T, model fantasy.LanguageModel, call fantasy.Call) fantasy.StreamPart {
	t.Helper()
	stream, err := model.Stream(context.Background(), call)
	require.NoError(t, err)
	return requireStreamFinish(t, drainStream(stream))
}

// NOTE: Holds every reply until count frames arrived, so they came from different connections.
func replyAfterAll(count int) func(connection, index int, frame map[string]any) socketReply {
	var arrived sync.WaitGroup
	arrived.Add(count)
	return func(connection, _ int, _ map[string]any) socketReply {
		arrived.Done()
		arrived.Wait()
		return socketReply{events: socketTextResponse(fmt.Sprintf("resp_%d", connection), "Hi")}
	}
}

func runConcurrently(count int, fn func()) {
	var wg sync.WaitGroup
	for range count {
		wg.Go(fn)
	}
	wg.Wait()
}

func userMessage(text string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: text}}}
}

func assistantMessage(text string) fantasy.Message {
	return fantasy.Message{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{fantasy.TextPart{Text: text}}}
}

// continuedPrompt is prompt followed by the assistant reply and a user follow up.
func continuedPrompt(prompt fantasy.Prompt, reply, followUp string) fantasy.Prompt {
	return append(slices.Clone(prompt), assistantMessage(reply), userMessage(followUp))
}

func TestResponsesWebSocketReusesConnection(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	model := newResponsesSocketModel(t, server.server.URL)

	first := testPrompt
	second := continuedPrompt(first, "Hi", "more")
	third := continuedPrompt(second, "Hi", "again")
	streamFinish(t, model, fantasy.Call{Prompt: first})
	streamFinish(t, model, fantasy.Call{Prompt: second})
	response, err := model.Generate(context.Background(), fantasy.Call{Prompt: third})
	require.NoError(t, err)
	require.Equal(t, "Hi", response.Content.Text())

	require.Equal(t, 1, server.openedConnections())
	require.Len(t, server.recordedRequests(), 1)
	frames := server.recordedFrames()
	require.Len(t, frames, 3)
	for _, frame := range frames {
		require.Equal(t, 0, frame.connection)
	}
}

func TestResponsesWebSocketReusesConnectionAcrossModels(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	p := newResponsesSocketProvider(t, server.server.URL)
	prompts := []fantasy.Prompt{testPrompt, continuedPrompt(testPrompt, "Hi", "more")}
	for _, prompt := range prompts {
		model, err := p.LanguageModel(context.Background(), "gpt-4.1")
		require.NoError(t, err)
		streamFinish(t, model, fantasy.Call{Prompt: prompt})
	}

	require.Equal(t, 1, server.openedConnections())
}

func TestResponsesWebSocketKeepsConnectionsPerHandshakeHeaders(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	model := newResponsesSocketModel(t, server.server.URL)
	callA := fantasy.Call{Prompt: testPrompt, Headers: map[string]string{"X-Call": "a"}}
	callB := fantasy.Call{Prompt: testPrompt, Headers: map[string]string{"X-Call": "b"}}
	callA2 := fantasy.Call{Prompt: continuedPrompt(testPrompt, "Hi", "more"), Headers: callA.Headers}

	streamFinish(t, model, callA)
	streamFinish(t, model, callB)
	streamFinish(t, model, callA2)

	require.Equal(t, 2, server.openedConnections())
	requests := server.recordedRequests()
	require.Len(t, requests, 2)
	require.Equal(t, "a", requests[0].header.Get("X-Call"))
	require.Equal(t, "b", requests[1].header.Get("X-Call"))
	frames := server.recordedFrames()
	require.Equal(t, []int{0, 1, 0}, []int{frames[0].connection, frames[1].connection, frames[2].connection})
}

func TestResponsesWebSocketConcurrentCallsUseSeparateConnections(t *testing.T) {
	t.Parallel()

	const calls = 3
	server := newFakeResponsesSocketServer(t, replyAfterAll(calls))
	model := newResponsesSocketModel(t, server.server.URL)

	runConcurrently(calls, func() {
		streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	})

	require.Equal(t, calls, server.openedConnections())
}

func TestResponsesWebSocketReconnectsWhenIdleConnectionDied(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(connection, _ int, _ map[string]any) socketReply {
		if connection == 0 {
			return socketReply{events: socketTextResponse("resp_1", "first"), drop: true}
		}
		return socketReply{events: socketTextResponse("resp_2", "second")}
	})
	p := newResponsesSocketProvider(t, server.server.URL)
	model, err := p.LanguageModel(context.Background(), "gpt-4.1")
	require.NoError(t, err)

	first := drainStream(mustStream(t, model, testPrompt))
	requireStreamFinish(t, first)
	require.Equal(t, "first", streamText(first))
	server.requireClosedConnections(1)
	awaitIdleConnectionDead(t, socketPool(t, p))

	second := drainStream(mustStream(t, model, continuedPrompt(testPrompt, "first", "again")))
	requireStreamFinish(t, second)
	require.Equal(t, "second", streamText(second))
	require.Equal(t, 2, server.openedConnections())

	// NOTE: The replacement connection never saw the conversation, so it gets the full input.
	frames := server.recordedFrames()
	require.Len(t, frames, 2)
	require.Equal(t, 1, frames[1].connection)
	require.NotContains(t, frames[1].body, "previous_response_id")
	require.Len(t, frames[1].body["input"], 3)
}

// awaitIdleConnectionDead blocks until the client noticed the server closed the idle connection.
func awaitIdleConnectionDead(t *testing.T, pool *responsesSocketPool) {
	t.Helper()
	pool.mu.Lock()
	require.Len(t, pool.idle, 1)
	socket := pool.idle[0]
	pool.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err := socket.connection.Recv(ctx)
	require.Error(t, err)
	require.NoError(t, ctx.Err(), "the client never noticed the closed connection")
}

func mustStream(t *testing.T, model fantasy.LanguageModel, prompt fantasy.Prompt) fantasy.StreamResponse {
	t.Helper()
	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: prompt})
	require.NoError(t, err)
	return stream
}

func TestResponsesWebSocketClosesIdleConnectionAfterTimeout(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	p := newResponsesSocketProvider(t, server.server.URL)
	socketPool(t, p).idleTimeout = 50 * time.Millisecond
	model, err := p.LanguageModel(context.Background(), "gpt-4.1")
	require.NoError(t, err)

	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})

	server.requireClosedConnections(1)
}

func TestResponsesWebSocketRetiresConnectionPastMaxAge(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	p := newResponsesSocketProvider(t, server.server.URL)
	socketPool(t, p).maxAge = 100 * time.Millisecond
	model, err := p.LanguageModel(context.Background(), "gpt-4.1")
	require.NoError(t, err)

	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	time.Sleep(150 * time.Millisecond)
	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})

	require.Equal(t, 2, server.openedConnections())
	server.requireClosedConnections(1)
}

func TestResponsesWebSocketLimitsIdleConnections(t *testing.T) {
	t.Parallel()

	const calls = 2
	server := newFakeResponsesSocketServer(t, replyAfterAll(calls))
	p := newResponsesSocketProvider(t, server.server.URL)
	socketPool(t, p).maxIdle = 1
	model, err := p.LanguageModel(context.Background(), "gpt-4.1")
	require.NoError(t, err)

	runConcurrently(calls, func() {
		streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	})
	server.requireClosedConnections(1)

	require.Equal(t, calls, server.openedConnections())
}

func TestResponsesWebSocketResponseHeaderHookOnlyFiresOnHandshake(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	server.upgradeHeader = http.Header{"X-Request-Id": []string{"req_123"}}
	model := newResponsesSocketModel(t, server.server.URL, WithLanguageModelOptions(
		WithLanguageModelHeaderFunc(func(header http.Header, metadata *ProviderMetadata) {
			metadata.ExtraFields = map[string]json.RawMessage{"request_id": json.RawMessage(jsonText(header.Get("X-Request-Id")))}
		}),
	))

	first := streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	second := streamFinish(t, model, fantasy.Call{Prompt: continuedPrompt(testPrompt, "Hi", "more")})

	firstMetadata, ok := first.ProviderMetadata[Name].(*ResponsesProviderMetadata)
	require.True(t, ok)
	require.Contains(t, firstMetadata.ExtraFields, "request_id")
	secondMetadata, ok := second.ProviderMetadata[Name].(*ResponsesProviderMetadata)
	require.True(t, ok)
	require.Empty(t, secondMetadata.ExtraFields)
	require.Equal(t, 1, server.openedConnections())
}

func TestResponsesWebSocketConnectionLimitErrorIsRetryable(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: []string{jsonText(map[string]any{
			"type":   "error",
			"status": 400,
			"error":  map[string]any{"type": "invalid_request_error", "code": "websocket_connection_limit_reached", "message": "connection too old"},
		})}}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	err := requireStreamError(t, drainStream(mustStream(t, model, testPrompt)))

	var providerErr *fantasy.ProviderError
	require.ErrorAs(t, err, &providerErr)
	require.True(t, providerErr.IsRetryable())
}
