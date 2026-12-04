package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/coder/websocket"
	"github.com/stretchr/testify/require"
)

// socketReply scripts what the fake server does after one request frame.
type socketReply struct {
	events []string
	// drop closes the connection abruptly after the events are sent.
	drop bool
}

type socketRequest struct {
	method string
	path   string
	header http.Header
}

type socketFrame struct {
	connection int
	body       map[string]any
}

// fakeResponsesSocketServer answers each request frame the way its reply func scripts it.
type fakeResponsesSocketServer struct {
	t      *testing.T
	server *httptest.Server
	reply  func(connection, index int, frame map[string]any) socketReply
	// reject, when set, answers every upgrade instead of accepting it.
	reject func(w http.ResponseWriter)
	// upgradeHeader is sent with the 101 response.
	upgradeHeader http.Header

	mu          sync.Mutex
	requests    []socketRequest
	frames      []socketFrame
	connections int
	conns       []*websocket.Conn
	closed      atomic.Int32
}

func newFakeResponsesSocketServer(t *testing.T, reply func(connection, index int, frame map[string]any) socketReply) *fakeResponsesSocketServer {
	t.Helper()
	s := &fakeResponsesSocketServer{t: t, reply: reply}
	s.server = httptest.NewServer(http.HandlerFunc(s.serve))
	t.Cleanup(func() {
		s.server.Close()
		s.mu.Lock()
		defer s.mu.Unlock()
		for _, conn := range s.conns {
			_ = conn.CloseNow()
		}
	})
	return s
}

func (s *fakeResponsesSocketServer) serve(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	s.requests = append(s.requests, socketRequest{method: r.Method, path: r.URL.Path, header: r.Header.Clone()})
	s.mu.Unlock()

	if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		http.Error(w, "websocket only", http.StatusBadRequest)
		return
	}
	if s.reject != nil {
		s.reject(w)
		return
	}
	for name, values := range s.upgradeHeader {
		w.Header()[name] = values
	}
	conn, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	conn.SetReadLimit(-1)

	s.mu.Lock()
	connection := s.connections
	s.connections++
	s.conns = append(s.conns, conn)
	s.mu.Unlock()
	defer func() {
		_ = conn.CloseNow()
		s.closed.Add(1)
	}()

	for index := 0; ; index++ {
		_, data, err := conn.Read(r.Context())
		if err != nil {
			return
		}
		var frame map[string]any
		if err := json.Unmarshal(data, &frame); err != nil {
			s.t.Errorf("fake server received an invalid frame: %v", err)
			return
		}
		s.mu.Lock()
		s.frames = append(s.frames, socketFrame{connection: connection, body: frame})
		s.mu.Unlock()

		reply := s.reply(connection, index, frame)
		for _, event := range reply.events {
			if err := conn.Write(r.Context(), websocket.MessageText, []byte(event)); err != nil {
				return
			}
		}
		if reply.drop {
			return
		}
	}
}

func (s *fakeResponsesSocketServer) recordedFrames() []socketFrame {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]socketFrame(nil), s.frames...)
}

func (s *fakeResponsesSocketServer) recordedRequests() []socketRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]socketRequest(nil), s.requests...)
}

func (s *fakeResponsesSocketServer) openedConnections() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.connections
}

func (s *fakeResponsesSocketServer) requireClosedConnections(want int32) {
	s.t.Helper()
	require.Eventually(s.t, func() bool { return s.closed.Load() >= want }, 5*time.Second, 5*time.Millisecond)
}

func jsonText(value any) string {
	data, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	return string(data)
}

func socketResponseStatus(responseID, status string, output []any) map[string]any {
	return map[string]any{
		"id":     responseID,
		"status": status,
		"output": output,
		"usage":  map[string]any{"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
	}
}

func socketCreatedEvent(responseID string) string {
	return jsonText(map[string]any{"type": "response.created", "response": map[string]any{"id": responseID, "status": "in_progress", "output": []any{}}})
}

func socketTextEvents(responseID, text string) []string {
	itemID := "msg_" + responseID
	message := map[string]any{
		"type": "message", "id": itemID, "role": "assistant", "status": "completed",
		"content": []any{map[string]any{"type": "output_text", "text": text, "annotations": []any{}}},
	}
	return []string{
		socketCreatedEvent(responseID),
		jsonText(map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"type": "message", "id": itemID, "role": "assistant", "status": "in_progress", "content": []any{}}}),
		jsonText(map[string]any{"type": "response.output_text.delta", "item_id": itemID, "output_index": 0, "content_index": 0, "delta": text}),
		jsonText(map[string]any{"type": "response.output_item.done", "output_index": 0, "item": message}),
	}
}

// socketTextResponse is a complete streamed text response.
func socketTextResponse(responseID, text string) []string {
	itemID := "msg_" + responseID
	message := map[string]any{
		"type": "message", "id": itemID, "role": "assistant", "status": "completed",
		"content": []any{map[string]any{"type": "output_text", "text": text, "annotations": []any{}}},
	}
	return append(socketTextEvents(responseID, text),
		jsonText(map[string]any{"type": "response.completed", "response": socketResponseStatus(responseID, "completed", []any{message})}))
}

// socketToolCallResponse is a complete streamed response that calls one tool.
func socketToolCallResponse(responseID, callID, name, arguments string) []string {
	item := map[string]any{"type": "function_call", "id": "fc_" + callID, "call_id": callID, "name": name, "status": "completed", "arguments": arguments}
	return []string{
		socketCreatedEvent(responseID),
		jsonText(map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"type": "function_call", "id": "fc_" + callID, "call_id": callID, "name": name, "status": "in_progress", "arguments": ""}}),
		jsonText(map[string]any{"type": "response.function_call_arguments.delta", "output_index": 0, "delta": arguments}),
		jsonText(map[string]any{"type": "response.output_item.done", "output_index": 0, "item": item}),
		jsonText(map[string]any{"type": "response.completed", "response": socketResponseStatus(responseID, "completed", []any{item})}),
	}
}

func newResponsesSocketProvider(t *testing.T, serverURL string, opts ...Option) fantasy.Provider {
	t.Helper()
	provider, err := New(append([]Option{
		WithAPIKey("test-api-key"),
		WithBaseURL(serverURL),
		WithUseResponsesAPI(),
		WithResponsesWebSocket(),
	}, opts...)...)
	require.NoError(t, err)
	return provider
}

func newResponsesSocketModel(t *testing.T, serverURL string, opts ...Option) fantasy.LanguageModel {
	t.Helper()
	model, err := newResponsesSocketProvider(t, serverURL, opts...).LanguageModel(context.Background(), "gpt-4.1")
	require.NoError(t, err)
	return model
}

func drainStream(stream fantasy.StreamResponse) []fantasy.StreamPart {
	var parts []fantasy.StreamPart
	for part := range stream {
		parts = append(parts, part)
	}
	return parts
}

func streamText(parts []fantasy.StreamPart) string {
	var text strings.Builder
	for _, part := range parts {
		if part.Type == fantasy.StreamPartTypeTextDelta {
			text.WriteString(part.Delta)
		}
	}
	return text.String()
}

func requireStreamFinish(t *testing.T, parts []fantasy.StreamPart) fantasy.StreamPart {
	t.Helper()
	var finish *fantasy.StreamPart
	for i, part := range parts {
		require.NotEqual(t, fantasy.StreamPartTypeError, part.Type, "unexpected stream error: %v", part.Error)
		if part.Type == fantasy.StreamPartTypeFinish {
			finish = &parts[i]
		}
	}
	require.NotNil(t, finish, "stream ended without a finish part")
	return *finish
}

func requireStreamError(t *testing.T, parts []fantasy.StreamPart) error {
	t.Helper()
	for _, part := range parts {
		require.NotEqual(t, fantasy.StreamPartTypeFinish, part.Type)
		if part.Type == fantasy.StreamPartTypeError {
			return part.Error
		}
	}
	require.Fail(t, "stream ended without an error part")
	return nil
}

func replyWithText(text string) func(connection, index int, frame map[string]any) socketReply {
	return func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: socketTextResponse("resp_1", text)}
	}
}

func TestResponsesWebSocketStream_Text(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hello there"))
	model := newResponsesSocketModel(t, server.server.URL)

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)
	parts := drainStream(stream)

	finish := requireStreamFinish(t, parts)
	require.Equal(t, "Hello there", streamText(parts))
	require.Equal(t, fantasy.FinishReasonStop, finish.FinishReason)
	require.Equal(t, int64(5), finish.Usage.TotalTokens)

	frames := server.recordedFrames()
	require.Len(t, frames, 1)
	frame := frames[0].body
	require.Equal(t, "response.create", frame["type"])
	require.Equal(t, "gpt-4.1", frame["model"])
	require.NotEmpty(t, frame["input"])
	require.Equal(t, false, frame["store"])
	require.NotContains(t, frame, "stream")

	requests := server.recordedRequests()
	require.Len(t, requests, 1)
	require.Equal(t, http.MethodGet, requests[0].method)
	require.Equal(t, "/responses", requests[0].path)
	require.Equal(t, "Bearer test-api-key", requests[0].header.Get("Authorization"))
}

func TestResponsesWebSocketStream_ToolCall(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: socketToolCallResponse("resp_1", "call_1", "weather", `{"city":"Paris"}`)}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	stream, err := model.Stream(context.Background(), fantasy.Call{
		Prompt: testPrompt,
		Tools: []fantasy.Tool{fantasy.FunctionTool{
			Name:        "weather",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}},
		}},
	})
	require.NoError(t, err)
	parts := drainStream(stream)

	finish := requireStreamFinish(t, parts)
	require.Equal(t, fantasy.FinishReasonToolCalls, finish.FinishReason)
	var toolCalls []fantasy.StreamPart
	for _, part := range parts {
		if part.Type == fantasy.StreamPartTypeToolCall {
			toolCalls = append(toolCalls, part)
		}
	}
	require.Len(t, toolCalls, 1)
	require.Equal(t, "call_1", toolCalls[0].ID)
	require.Equal(t, "weather", toolCalls[0].ToolCallName)
	require.JSONEq(t, `{"city":"Paris"}`, toolCalls[0].ToolCallInput)

	frame := server.recordedFrames()[0].body
	tools, ok := frame["tools"].([]any)
	require.True(t, ok)
	require.Len(t, tools, 1)
}

func TestResponsesWebSocketGenerate_Text(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hello there"))
	model := newResponsesSocketModel(t, server.server.URL)

	response, err := model.Generate(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)
	require.Equal(t, "Hello there", response.Content.Text())
	require.Equal(t, fantasy.FinishReasonStop, response.FinishReason)
	require.Equal(t, int64(5), response.Usage.TotalTokens)

	frame := server.recordedFrames()[0].body
	require.Equal(t, "response.create", frame["type"])
	require.NotContains(t, frame, "stream")
}

func TestResponsesWebSocketGenerate_FailedResponse(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		failed := socketResponseStatus("resp_1", "failed", []any{})
		failed["error"] = map[string]any{"code": "server_error", "message": "boom"}
		return socketReply{events: []string{jsonText(map[string]any{"type": "response.failed", "response": failed})}}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	_, err := model.Generate(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.ErrorContains(t, err, "boom")
}

func TestResponsesWebSocketStream_ErrorFrame(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: []string{jsonText(map[string]any{
			"type":   "error",
			"status": 429,
			"error":  map[string]any{"type": "rate_limit_error", "code": "rate_limit_exceeded", "message": "slow down"},
		})}}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)

	var providerErr *fantasy.ProviderError
	require.ErrorAs(t, requireStreamError(t, drainStream(stream)), &providerErr)
	require.Equal(t, http.StatusTooManyRequests, providerErr.StatusCode)
	require.Contains(t, providerErr.Message, "slow down")
	require.True(t, providerErr.IsRetryable())
	server.requireClosedConnections(1)
}

func TestResponsesWebSocketStream_ConnectionDroppedMidResponse(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: socketTextEvents("resp_1", "Hel"), drop: true}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)

	requireRetryableUnexpectedEOF(t, requireStreamError(t, drainStream(stream)))
}

func TestResponsesWebSocketHandshakeRejected(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("unused"))
	server.reject = func(w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}`)
	}
	model := newResponsesSocketModel(t, server.server.URL)

	check := func(t *testing.T, err error) {
		t.Helper()
		var providerErr *fantasy.ProviderError
		require.ErrorAs(t, err, &providerErr)
		require.Equal(t, http.StatusUnauthorized, providerErr.StatusCode)
		require.Equal(t, "Incorrect API key provided", providerErr.Message)
		require.Equal(t, "invalid_request_error", providerErr.ErrorType)
		require.False(t, providerErr.IsRetryable())
	}

	t.Run("generate", func(t *testing.T) {
		_, err := model.Generate(context.Background(), fantasy.Call{Prompt: testPrompt})
		check(t, err)
	})
	t.Run("stream", func(t *testing.T) {
		stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
		require.NoError(t, err)
		check(t, requireStreamError(t, drainStream(stream)))
	})

	for _, request := range server.recordedRequests() {
		require.Equal(t, http.MethodGet, request.method, "a rejected upgrade must not fall back to HTTP POST")
	}
}

func TestResponsesWebSocketHandshakeUnreachable(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("unused"))
	url := server.server.URL
	server.server.Close()
	model := newResponsesSocketModel(t, url)

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)
	require.Error(t, requireStreamError(t, drainStream(stream)))
}

func TestResponsesWebSocketHandshakeHeaders(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	model := newResponsesSocketModel(t, server.server.URL, WithHeaders(map[string]string{"X-Provider": "provider-value"}))

	stream, err := model.Stream(context.Background(), fantasy.Call{
		Prompt:    testPrompt,
		UserAgent: "agent/1",
		Headers:   map[string]string{"X-Call": "call-value"},
	})
	require.NoError(t, err)
	requireStreamFinish(t, drainStream(stream))

	header := server.recordedRequests()[0].header
	require.Equal(t, "provider-value", header.Get("X-Provider"))
	require.Equal(t, "call-value", header.Get("X-Call"))
	require.Equal(t, "agent/1", header.Get("User-Agent"))
}

func TestResponsesWebSocketResponseHeaderHook(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	server.upgradeHeader = http.Header{"X-Request-Id": []string{"req_123"}}
	model := newResponsesSocketModel(t, server.server.URL, WithLanguageModelOptions(
		WithLanguageModelHeaderFunc(func(header http.Header, metadata *ProviderMetadata) {
			metadata.ExtraFields = map[string]json.RawMessage{"request_id": json.RawMessage(jsonText(header.Get("X-Request-Id")))}
		}),
	))

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)
	finish := requireStreamFinish(t, drainStream(stream))

	metadata, ok := finish.ProviderMetadata[Name].(*ResponsesProviderMetadata)
	require.True(t, ok)
	require.JSONEq(t, `"req_123"`, string(metadata.ExtraFields["request_id"]))
}

func TestResponsesWebSocketStream_ConsumerStopsEarly(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: socketTextEvents("resp_1", "Hel")}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)
	stream(func(part fantasy.StreamPart) bool { return part.Type != fantasy.StreamPartTypeTextDelta })

	server.requireClosedConnections(1)
}

func TestResponsesWebSocketStream_ContextCanceled(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, func(_, _ int, _ map[string]any) socketReply {
		return socketReply{events: []string{socketCreatedEvent("resp_1")}}
	})
	model := newResponsesSocketModel(t, server.server.URL)

	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	stream, err := model.Stream(ctx, fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)

	require.ErrorIs(t, requireStreamError(t, drainStream(stream)), context.DeadlineExceeded)
	server.requireClosedConnections(1)
}

func TestResponsesWebSocketWithRequestCompression(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText("Hi"))
	model := newResponsesSocketModel(t, server.server.URL, WithRequestCompression())

	stream, err := model.Stream(context.Background(), fantasy.Call{Prompt: testPrompt})
	require.NoError(t, err)
	requireStreamFinish(t, drainStream(stream))
	require.Equal(t, http.MethodGet, server.recordedRequests()[0].method)
}

func TestResponsesWebSocketStreamObject(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText(`{"answer":"hello"}`))
	model := newResponsesSocketModel(t, server.server.URL)
	objectSchema := fantasy.Schema{
		Type:       "object",
		Properties: map[string]*fantasy.Schema{"answer": {Type: "string"}},
		Required:   []string{"answer"},
	}

	stream, err := model.StreamObject(context.Background(), fantasy.ObjectCall{Prompt: testPrompt, Schema: objectSchema})
	require.NoError(t, err)

	var last map[string]any
	var finished bool
	for part := range stream {
		require.NoError(t, part.Error)
		switch part.Type {
		case fantasy.ObjectStreamPartTypeObject:
			last, _ = part.Object.(map[string]any)
		case fantasy.ObjectStreamPartTypeFinish:
			finished = true
		}
	}
	require.True(t, finished)
	require.Equal(t, map[string]any{"answer": "hello"}, last)

	frame := server.recordedFrames()[0].body
	require.Equal(t, "response.create", frame["type"])
	require.NotContains(t, frame, "stream")
	text, ok := frame["text"].(map[string]any)
	require.True(t, ok)
	require.Contains(t, text, "format")
}

func TestResponsesWebSocketGenerateObject(t *testing.T) {
	t.Parallel()

	server := newFakeResponsesSocketServer(t, replyWithText(`{"answer":"hello"}`))
	model := newResponsesSocketModel(t, server.server.URL)
	objectSchema := fantasy.Schema{
		Type:       "object",
		Properties: map[string]*fantasy.Schema{"answer": {Type: "string"}},
		Required:   []string{"answer"},
	}

	response, err := model.GenerateObject(context.Background(), fantasy.ObjectCall{Prompt: testPrompt, Schema: objectSchema})
	require.NoError(t, err)
	require.Equal(t, map[string]any{"answer": "hello"}, response.Object)
}
