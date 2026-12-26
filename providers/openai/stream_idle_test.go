package openai

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go/option"
	"github.com/coder/websocket"
	"github.com/stretchr/testify/require"
)

const (
	sseIdleTimeout  = 200 * time.Millisecond
	sseCommentGap   = 40 * time.Millisecond
	sseCommentCount = 8
	idleObjectJSON  = `{"answer":"hi"}`
)

func idleObjectCall() fantasy.ObjectCall {
	return fantasy.ObjectCall{
		Prompt: testPrompt,
		Schema: fantasy.Schema{
			Type:       "object",
			Properties: map[string]*fantasy.Schema{"answer": {Type: "string"}},
			Required:   []string{"answer"},
		},
	}
}

type idleSSEAPI struct {
	name  string
	model func(t *testing.T, url string) fantasy.LanguageModel
	start string
	end   string
}

func idleSSEAPIs() []idleSSEAPI {
	responsesStart := responsesSSEEvent("response.created", `{"type":"response.created","response":{"id":"resp_01","status":"in_progress","output":[]}}`) +
		responsesSSEEvent("response.output_item.added", `{"type":"response.output_item.added","output_index":0,"item":{"id":"msg_01","type":"message","role":"assistant","status":"in_progress","content":[]}}`) +
		responsesSSEEvent("response.content_part.added", `{"type":"response.content_part.added","output_index":0,"content_index":0,"item_id":"msg_01","part":{"type":"output_text","text":""}}`) +
		responsesSSEEvent("response.output_text.delta", `{"type":"response.output_text.delta","output_index":0,"content_index":0,"item_id":"msg_01","delta":"{\"answer\":\"hi\"}"}`)
	responsesEnd := responsesSSEEvent("response.completed", `{"type":"response.completed","response":{"id":"resp_01","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}`)
	return []idleSSEAPI{
		{
			name: "chat completions",
			model: func(t *testing.T, url string) fantasy.LanguageModel {
				t.Helper()
				provider, err := New(WithBaseURL(url), WithAPIKey("fixture"))
				require.NoError(t, err)
				model, err := provider.LanguageModel(t.Context(), "fixture-model")
				require.NoError(t, err)
				return model
			},
			start: `data: {"id":"chat_1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"{\"answer\":\"hi\"}"},"finish_reason":null}]}` + "\n\n",
			end: `data: {"id":"chat_1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
				"data: [DONE]\n\n",
		},
		{name: "responses", model: newResponsesProvider, start: responsesStart, end: responsesEnd},
		{
			name: "responses stored continuation",
			model: func(t *testing.T, url string) fantasy.LanguageModel {
				t.Helper()
				return newStoredResponsesModel(t, url)
			},
			start: responsesStart,
			end:   responsesEnd,
		},
	}
}

func serveIdleSSE(t *testing.T, script func(r *http.Request, send func(chunk string))) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		script(r, func(chunk string) {
			_, _ = io.WriteString(w, chunk)
			w.(http.Flusher).Flush()
		})
	}))
	t.Cleanup(server.Close)
	return server
}

func TestStreamIdleTimeout_SSECommentLinesKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	for _, api := range idleSSEAPIs() {
		t.Run(api.name, func(t *testing.T) {
			t.Parallel()

			server := serveIdleSSE(t, func(_ *http.Request, send func(string)) {
				for range sseCommentCount {
					send(": keepalive\n\n")
					time.Sleep(sseCommentGap)
				}
				send(api.start)
				send(api.end)
			})

			stream, err := fantasy.StreamWithIdleTimeout(t.Context(), api.model(t, server.URL), fantasy.Call{Prompt: testPrompt}, sseIdleTimeout)
			require.NoError(t, err)

			parts := drainStream(stream)
			require.NotEmpty(t, parts)
			for _, part := range parts {
				require.NotEqual(t, fantasy.StreamPartTypeError, part.Type, "unexpected error: %v", part.Error)
			}
			require.Equal(t, fantasy.StreamPartTypeFinish, parts[len(parts)-1].Type)
		})
	}
}

func TestStreamIdleTimeout_ResponseHeadersRestartTheClock(t *testing.T) {
	t.Parallel()

	const timeout = 500 * time.Millisecond
	api := idleSSEAPIs()[0]
	server := serveIdleSSE(t, func(_ *http.Request, send func(string)) {
		time.Sleep(3 * timeout / 5)
		send("")
		time.Sleep(3 * timeout / 5)
		send(api.start + api.end)
	})

	stream, err := fantasy.StreamWithIdleTimeout(t.Context(), api.model(t, server.URL), fantasy.Call{Prompt: testPrompt}, timeout)
	require.NoError(t, err)
	requireStreamFinish(t, drainStream(stream))
}

func TestStreamIdleTimeout_TerminalEventDoesNotRequireEOF(t *testing.T) {
	t.Parallel()

	for _, api := range idleSSEAPIs() {
		t.Run(api.name, func(t *testing.T) {
			t.Parallel()

			server := serveIdleSSE(t, func(r *http.Request, send func(string)) {
				send(api.start + api.end)
				<-r.Context().Done()
			})
			model := api.model(t, server.URL)
			stream, err := fantasy.StreamWithIdleTimeout(t.Context(), model, fantasy.Call{Prompt: testPrompt}, sseIdleTimeout)
			require.NoError(t, err)
			requireStreamFinish(t, drainStream(stream))
			requireObjectFinished(t, collectIdleObject(t, model))
		})
	}
}

func TestStreamIdleTimeout_ASilentSSEStreamIsCutOff(t *testing.T) {
	t.Parallel()

	for _, api := range idleSSEAPIs() {
		t.Run(api.name, func(t *testing.T) {
			t.Parallel()

			requestEnded := make(chan struct{})
			server := serveIdleSSE(t, func(r *http.Request, send func(string)) {
				defer close(requestEnded)
				send(api.start)
				<-r.Context().Done()
			})

			stream, err := fantasy.StreamWithIdleTimeout(t.Context(), api.model(t, server.URL), fantasy.Call{Prompt: testPrompt}, sseIdleTimeout)
			require.NoError(t, err)

			parts := drainStream(stream)
			require.NotEmpty(t, parts)
			var sawText bool
			for _, part := range parts {
				sawText = sawText || part.Type == fantasy.StreamPartTypeTextDelta
			}
			require.True(t, sawText, "the text before the silence should still be delivered")

			last := parts[len(parts)-1]
			require.Equal(t, fantasy.StreamPartTypeError, last.Type)
			require.ErrorIs(t, last.Error, fantasy.ErrStreamIdleTimeout)
			require.NotErrorIs(t, last.Error, context.Canceled)
			var providerErr *fantasy.ProviderError
			require.ErrorAs(t, last.Error, &providerErr)
			require.True(t, providerErr.IsRetryable())

			select {
			case <-requestEnded:
			case <-time.After(5 * time.Second):
				t.Fatal("the server never saw the request end")
			}
		})
	}
}

func TestResponsesStream_ContentlessEventsSurfaceAsKeepalives(t *testing.T) {
	t.Parallel()

	chunks := []string{
		responsesSSEEvent("response.created", `{"type":"response.created","response":{"id":"resp_01","status":"in_progress","output":[]}}`),
		responsesSSEEvent("response.output_item.added", `{"type":"response.output_item.added","output_index":0,"item":{"id":"msg_01","type":"message","role":"assistant","status":"in_progress","content":[]}}`),
		responsesSSEEvent("response.content_part.added", `{"type":"response.content_part.added","output_index":0,"content_index":0,"item_id":"msg_01","part":{"type":"output_text","text":""}}`),
		responsesSSEEvent("response.in_progress", `{"type":"response.in_progress","response":{"id":"resp_01","status":"in_progress","output":[]}}`),
		responsesSSEEvent("response.output_text.delta", `{"type":"response.output_text.delta","output_index":0,"content_index":0,"item_id":"msg_01","delta":"hi"}`),
		responsesSSEEvent("response.output_item.done", `{"type":"response.output_item.done","output_index":0,"item":{"id":"msg_01","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi"}]}}`),
		responsesSSEEvent("response.completed", `{"type":"response.completed","response":{"id":"resp_01","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}`),
	}
	sms := newStreamingMockServer()
	defer sms.close()
	sms.chunks = chunks

	stream, err := newResponsesProvider(t, sms.server.URL).Stream(t.Context(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)

	var types []fantasy.StreamPartType
	for part := range stream {
		types = append(types, part.Type)
	}
	require.Equal(t, []fantasy.StreamPartType{
		fantasy.StreamPartTypeKeepalive,
		fantasy.StreamPartTypeTextStart,
		fantasy.StreamPartTypeKeepalive,
		fantasy.StreamPartTypeKeepalive,
		fantasy.StreamPartTypeTextDelta,
		fantasy.StreamPartTypeTextEnd,
		fantasy.StreamPartTypeKeepalive,
		fantasy.StreamPartTypeFinish,
	}, types)
}

func TestResponsesWebSocketStream_IdleTimeoutClosesASilentSocket(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name   string
		events []string
	}{
		{name: "after the first event", events: []string{socketCreatedEvent("resp_1")}},
		{name: "before any event"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
				return socketReply{events: tc.events}
			})
			provider := newResponsesSocketProvider(t, server.server.URL)
			model, err := provider.LanguageModel(t.Context(), "gpt-4.1")
			require.NoError(t, err)

			stream, err := fantasy.StreamWithIdleTimeout(t.Context(), model, fantasy.Call{Prompt: testPrompt}, sseIdleTimeout)
			require.NoError(t, err)

			streamErr := requireStreamError(t, drainStream(stream))
			require.ErrorIs(t, streamErr, fantasy.ErrStreamIdleTimeout)
			require.NotErrorIs(t, streamErr, context.Canceled)
			var providerErr *fantasy.ProviderError
			require.ErrorAs(t, streamErr, &providerErr)
			require.True(t, providerErr.IsRetryable())

			server.requireClosedConnections(1)
			pool := socketPool(t, provider)
			pool.mu.Lock()
			defer pool.mu.Unlock()
			require.Empty(t, pool.idle)
		})
	}
}

func TestResponsesWebSocketStream_IdleTimeoutRestartsAtUpgrade(t *testing.T) {
	t.Parallel()

	const timeout = 500 * time.Millisecond
	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		time.Sleep(3 * timeout / 5)
		return socketReply{events: socketTextResponse("resp_1", "hi")}
	})
	delayUpgrade := option.WithMiddleware(func(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
		time.Sleep(3 * timeout / 5)
		return next(req)
	})
	model := newResponsesSocketModel(t, server.server.URL, WithSDKOptions(delayUpgrade))

	stream, err := fantasy.StreamWithIdleTimeout(t.Context(), model, fantasy.Call{Prompt: testPrompt}, timeout)
	require.NoError(t, err)
	requireStreamFinish(t, drainStream(stream))
}

func sendSocketPings(ctx context.Context, conn *websocket.Conn) error {
	for range sseCommentCount {
		time.Sleep(sseCommentGap)
		if err := conn.Ping(ctx); err != nil {
			return err
		}
	}
	return nil
}

func TestResponsesWebSocketStream_PingsKeepReusedSocketAlive(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		defer cancel()
		for _, id := range []string{"resp_1", "resp_2"} {
			if _, _, err := conn.Read(ctx); err != nil {
				return
			}
			if id == "resp_2" {
				// NOTE: Ping waits for a pong, so the server must keep reading control frames.
				conn.CloseRead(ctx)
				if err := sendSocketPings(ctx, conn); err != nil {
					return
				}
			}
			for _, event := range socketTextResponse(id, id) {
				if err := conn.Write(ctx, websocket.MessageText, []byte(event)); err != nil {
					return
				}
			}
		}
	}))
	t.Cleanup(server.Close)

	model := newResponsesSocketModel(t, server.URL)
	streamFinish(t, model, fantasy.Call{Prompt: testPrompt})
	prompt := continuedPrompt(testPrompt, "resp_1", "again")
	stream, err := fantasy.StreamWithIdleTimeout(t.Context(), model, fantasy.Call{Prompt: prompt}, sseIdleTimeout)
	require.NoError(t, err)
	parts := drainStream(stream)
	requireStreamFinish(t, parts)
	require.Equal(t, "resp_2", streamText(parts))
}

func TestResponsesWebSocketStreamObject_IdleTimeoutAfterPingsStop(t *testing.T) {
	t.Parallel()

	var pingsDone atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		defer cancel()
		if _, _, err := conn.Read(ctx); err != nil {
			return
		}
		if err := conn.Write(ctx, websocket.MessageText, []byte(socketCreatedEvent("resp_1"))); err != nil {
			return
		}
		closed := conn.CloseRead(ctx)
		if err := sendSocketPings(ctx, conn); err != nil {
			return
		}
		pingsDone.Store(true)
		<-closed.Done()
	}))
	t.Cleanup(server.Close)

	parts := collectIdleObject(t, newResponsesSocketModel(t, server.URL))
	require.True(t, pingsDone.Load(), "the request must stay alive until the last ping")
	requireObjectIdleTimeout(t, parts)
}

func TestResponsesWebSocketHeartbeatsAcrossReads(t *testing.T) {
	t.Parallel()

	var body responsesSocketBody
	require.False(t, body.sawHeartbeat([]byte{0x89}))
	require.False(t, body.sawHeartbeat([]byte{2, 'a'}))
	require.True(t, body.sawHeartbeat([]byte{'b', 0x81, 0}))
	require.True(t, body.sawHeartbeat([]byte{0x81, 1, 'x', 0x8a, 0}))
	require.False(t, body.sawHeartbeat([]byte{0x88, 0}))

	// NOTE: Bytes resembling control frames inside a payload must not count as heartbeats.
	for _, frame := range []struct {
		header []byte
		size   int
	}{
		{[]byte{0x82, 2}, 2},
		{[]byte{0x82, 126, 0, 126}, 126},
		{[]byte{0x82, 127, 0, 0, 0, 0, 0, 1, 0, 0}, 65536},
	} {
		for _, b := range frame.header {
			require.False(t, body.sawHeartbeat([]byte{b}))
		}
		require.False(t, body.sawHeartbeat(make([]byte, frame.size-2)))
		require.False(t, body.sawHeartbeat([]byte{0x89, 0}))
		require.True(t, body.sawHeartbeat([]byte{0x8a, 1, 'x'}))
	}
}

func TestResponsesWebSocketStreamObject_IdleTimeoutIgnoresIncompleteMessages(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		ctx := r.Context()
		if _, _, err := conn.Read(ctx); err != nil {
			return
		}
		writer, err := conn.Writer(ctx, websocket.MessageText)
		if err != nil {
			return
		}
		// NOTE: Exceed the write buffer so bytes reach the client before the final frame.
		fragment := strings.Repeat(" ", 8192)
		for range sseCommentCount {
			if _, err := io.WriteString(writer, fragment); err != nil {
				return
			}
			time.Sleep(sseCommentGap)
		}
		_, _ = io.WriteString(writer, socketCreatedEvent("resp_1"))
		_ = writer.Close()
	}))
	t.Cleanup(server.Close)

	model := newResponsesSocketModel(t, server.URL)
	requireObjectIdleTimeout(t, collectIdleObject(t, model))
}

func TestResponsesWebSocketStream_IdleTimeoutKeepsAFinishedSocketPooled(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("hi"))
	provider := newResponsesSocketProvider(t, server.server.URL)
	model, err := provider.LanguageModel(t.Context(), "gpt-4.1")
	require.NoError(t, err)

	for _, prompt := range []fantasy.Prompt{testPrompt, continuedPrompt(testPrompt, "hi", "again")} {
		stream, err := fantasy.StreamWithIdleTimeout(t.Context(), model, fantasy.Call{Prompt: prompt}, time.Minute)
		require.NoError(t, err)
		requireStreamFinish(t, drainStream(stream))
	}

	require.Equal(t, 1, server.openedConnections())
	frames := server.recordedFrames()
	require.Len(t, frames, 2)
	require.Contains(t, frames[1].body, "previous_response_id")
	pool := socketPool(t, provider)
	pool.mu.Lock()
	defer pool.mu.Unlock()
	require.Len(t, pool.idle, 1)
}

// slowSocketServer answers one request with the created event, then contentless events spread over more than the idle timeout, then the rest of the response.
func slowSocketServer(t *testing.T, text string) *httptest.Server {
	t.Helper()
	inProgress := jsonText(map[string]any{"type": "response.in_progress", "response": map[string]any{"id": "resp_1", "status": "in_progress", "output": []any{}}})
	events := socketTextResponse("resp_1", text)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		conn.SetReadLimit(-1)
		if _, _, err := conn.Read(r.Context()); err != nil {
			return
		}
		write := func(event string) bool {
			return conn.Write(r.Context(), websocket.MessageText, []byte(event)) == nil
		}
		if !write(events[0]) {
			return
		}
		for range sseCommentCount {
			time.Sleep(sseCommentGap)
			if !write(inProgress) {
				return
			}
		}
		for _, event := range events[1:] {
			if !write(event) {
				return
			}
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func TestResponsesWebSocketStream_ContentlessEventsKeepASocketAlive(t *testing.T) {
	t.Parallel()

	server := slowSocketServer(t, "hi")

	stream, err := fantasy.StreamWithIdleTimeout(t.Context(), newResponsesSocketModel(t, server.URL), fantasy.Call{Prompt: testPrompt}, sseIdleTimeout)
	require.NoError(t, err)

	parts := drainStream(stream)
	requireStreamFinish(t, parts)
	require.Equal(t, "hi", streamText(parts))
}

// collectIdleObject drains an object stream and reports whether it finished and the last error part.
func collectIdleObject(t *testing.T, model fantasy.LanguageModel) (parts []fantasy.ObjectStreamPart) {
	t.Helper()
	stream, err := fantasy.StreamObjectWithIdleTimeout(t.Context(), model, idleObjectCall(), sseIdleTimeout)
	require.NoError(t, err)
	for part := range stream {
		parts = append(parts, part)
	}
	require.NotEmpty(t, parts)
	return parts
}

func requireObjectFinished(t *testing.T, parts []fantasy.ObjectStreamPart) {
	t.Helper()
	for _, part := range parts {
		require.NotEqual(t, fantasy.ObjectStreamPartTypeError, part.Type, "unexpected error: %v", part.Error)
	}
	require.Equal(t, fantasy.ObjectStreamPartTypeFinish, parts[len(parts)-1].Type)
}

func requireObjectIdleTimeout(t *testing.T, parts []fantasy.ObjectStreamPart) {
	t.Helper()
	last := parts[len(parts)-1]
	require.Equal(t, fantasy.ObjectStreamPartTypeError, last.Type)
	require.ErrorIs(t, last.Error, fantasy.ErrStreamIdleTimeout)
	require.NotErrorIs(t, last.Error, context.Canceled)
	var providerErr *fantasy.ProviderError
	require.ErrorAs(t, last.Error, &providerErr)
	require.True(t, providerErr.IsRetryable())
}

func TestStreamObjectIdleTimeout_SSECommentLinesKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	for _, api := range idleSSEAPIs() {
		t.Run(api.name, func(t *testing.T) {
			t.Parallel()

			server := serveIdleSSE(t, func(_ *http.Request, send func(string)) {
				for range sseCommentCount {
					send(": keepalive\n\n")
					time.Sleep(sseCommentGap)
				}
				send(api.start)
				send(api.end)
			})

			requireObjectFinished(t, collectIdleObject(t, api.model(t, server.URL)))
		})
	}
}

func TestStreamObjectIdleTimeout_ASilentSSEStreamIsCutOff(t *testing.T) {
	t.Parallel()

	for _, api := range idleSSEAPIs() {
		t.Run(api.name, func(t *testing.T) {
			t.Parallel()

			requestEnded := make(chan struct{})
			server := serveIdleSSE(t, func(r *http.Request, send func(string)) {
				defer close(requestEnded)
				send(api.start)
				<-r.Context().Done()
			})

			parts := collectIdleObject(t, api.model(t, server.URL))

			var sawObject bool
			for _, part := range parts {
				sawObject = sawObject || part.Type == fantasy.ObjectStreamPartTypeObject
			}
			require.True(t, sawObject, "the object before the silence should still be delivered")
			requireObjectIdleTimeout(t, parts)

			select {
			case <-requestEnded:
			case <-time.After(5 * time.Second):
				t.Fatal("the server never saw the request end")
			}
		})
	}
}

func TestResponsesWebSocketStreamObject_ContentlessEventsKeepASocketAlive(t *testing.T) {
	t.Parallel()

	server := slowSocketServer(t, idleObjectJSON)

	requireObjectFinished(t, collectIdleObject(t, newResponsesSocketModel(t, server.URL)))
}

func TestResponsesWebSocketStreamObject_IdleTimeoutClosesASilentSocket(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: []string{socketCreatedEvent("resp_1")}}
	})
	provider := newResponsesSocketProvider(t, server.server.URL)
	model, err := provider.LanguageModel(t.Context(), "gpt-4.1")
	require.NoError(t, err)

	requireObjectIdleTimeout(t, collectIdleObject(t, model))

	server.requireClosedConnections(1)
	pool := socketPool(t, provider)
	pool.mu.Lock()
	defer pool.mu.Unlock()
	require.Empty(t, pool.idle)
}
