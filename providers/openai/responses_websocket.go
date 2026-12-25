package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"sync/atomic"
	"time"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/option"
	"github.com/charmbracelet/openai-go/packages/ssestream"
	"github.com/charmbracelet/openai-go/packages/websocket"
	"github.com/charmbracelet/openai-go/responses"
)

const responsesConnectionLimitCode = "websocket_connection_limit_reached"

// NOTE: response is nil when the server never answered the upgrade.
type responsesHandshakeError struct {
	cause    error
	response *http.Response
}

func (e *responsesHandshakeError) Error() string { return e.cause.Error() }

func (e *responsesHandshakeError) Unwrap() error { return e.cause }

// NOTE: The SDK reads control frames in the background, even when a pooled socket has no request.
type responsesSocketBody struct {
	io.ReadWriteCloser
	waiting atomic.Pointer[responsesSocketDecoder]
}

func (b *responsesSocketBody) wrapUpgrade(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	res, err := next(req)
	if err != nil || res == nil || res.StatusCode != http.StatusSwitchingProtocols {
		return res, err
	}
	if body, ok := res.Body.(io.ReadWriteCloser); ok {
		b.ReadWriteCloser = body
		res.Body = b
	}
	return res, nil
}

func (b *responsesSocketBody) Read(p []byte) (int, error) {
	n, err := b.ReadWriteCloser.Read(p)
	if d := b.waiting.Load(); n > 0 && d != nil {
		fantasy.NoteStreamActivity(d.ctx)
	}
	return n, err
}

func dialResponsesSocket(ctx context.Context, client openai.Client, handshakeKey string, callOptions []option.RequestOption) (*responsesSocket, error) {
	socket := &responsesSocket{handshakeKey: handshakeKey}
	callOptions = append(callOptions, option.WithResponseInto(&socket.handshake), option.WithMiddleware(socket.body.wrapUpgrade))
	connection, err := client.Responses.Connect(ctx, responses.ResponseConnectionOptions{}, callOptions...)
	if err != nil {
		return nil, &responsesHandshakeError{cause: err, response: socket.handshake}
	}
	fantasy.NoteStreamActivity(ctx)
	socket.connection = connection
	socket.openedAt = time.Now()
	return socket, nil
}

func (o responsesLanguageModel) streamResponseOverSocket(ctx context.Context, params *responses.ResponseNewParams, capture *responseCapture, handshakeKey string, callOptions []option.RequestOption) (*ssestream.Stream[responses.ResponseStreamEventUnion], func()) {
	decoder, err := o.startResponseOnSocket(ctx, params, capture, handshakeKey, callOptions)
	if err != nil {
		return failedResponseStream(err), func() {}
	}
	stream := ssestream.NewStream[responses.ResponseStreamEventUnion](decoder, nil)
	return stream, func() { _ = stream.Close() }
}

// NOTE: An idle connection may have died unnoticed, so a failed send retries on a new one.
func (o responsesLanguageModel) startResponseOnSocket(ctx context.Context, params *responses.ResponseNewParams, capture *responseCapture, handshakeKey string, callOptions []option.RequestOption) (*responsesSocketDecoder, error) {
	fullEvent, err := responseCreateEvent(params, nil)
	if err != nil {
		return nil, err
	}
	decoder := &responsesSocketDecoder{ctx: ctx, pool: o.sockets}

	input := params.Input.OfInputItemList
	var digests []inputItemDigest
	// NOTE: A caller that sets previous_response_id manages the chain itself.
	if !params.PreviousResponseID.Valid() {
		if digests, err = digestInput(input); err != nil {
			return nil, err
		}
		decoder.chain = &responsesChain{model: o.modelID, inputDigests: digests}
	}

	if socket, added := o.sockets.take(handshakeKey, o.modelID, input, digests); socket != nil {
		event := fullEvent
		if added != nil {
			event, err = responseCreateEvent(params, map[string]any{"input": added, "previous_response_id": socket.chain.responseID})
			if err != nil {
				socket.connection.Abort()
				return nil, err
			}
			decoder.resend = &fullEvent
		}
		err := socket.connection.Create(ctx, event)
		if err == nil {
			decoder.socket = socket
			return decoder, nil
		}
		socket.connection.Abort()
		decoder.resend = nil
		if !failedBeforeWrite(ctx, err) {
			return nil, err
		}
	}

	socket, err := dialResponsesSocket(ctx, o.client, handshakeKey, callOptions)
	if err != nil {
		return nil, err
	}
	capture.response = socket.handshake
	if err := socket.connection.Create(ctx, fullEvent); err != nil {
		socket.connection.Abort()
		return nil, err
	}
	decoder.socket = socket
	return decoder, nil
}

// NOTE: Repeating a send that never reached the wire cannot duplicate it.
func failedBeforeWrite(ctx context.Context, err error) bool {
	deliveryErr, ok := errors.AsType[*websocket.DeliveryError](err)
	return ok && !deliveryErr.MayHaveBeenSent && ctx.Err() == nil
}

func failedResponseStream(err error) *ssestream.Stream[responses.ResponseStreamEventUnion] {
	return ssestream.NewStream[responses.ResponseStreamEventUnion](nil, err)
}

// NOTE: Built from the POST body so new request fields reach the frame automatically.
func responseCreateEvent(params *responses.ResponseNewParams, overrides map[string]any) (responses.ResponsesClientEventResponseCreateParam, error) {
	var event responses.ResponsesClientEventResponseCreateParam
	body, err := json.Marshal(params)
	if err != nil {
		return event, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		return event, err
	}
	extraFields := make(map[string]any, len(fields)+len(overrides))
	for name, value := range fields {
		extraFields[name] = value
	}
	maps.Copy(extraFields, overrides)
	event.SetExtraFields(extraFields)
	return event, nil
}

func finalResponse(stream *ssestream.Stream[responses.ResponseStreamEventUnion]) (*responses.Response, error) {
	for stream.Next() {
		event := stream.Current()
		switch event.Type {
		case "response.completed":
			response := event.AsResponseCompleted().Response
			return &response, nil
		case "response.incomplete":
			response := event.AsResponseIncomplete().Response
			return &response, nil
		case "response.failed":
			response := event.AsResponseFailed().Response
			return &response, nil
		case "error":
			errorEvent := event.AsError()
			return nil, responsesErrorStreamError(errorEvent.Message, errorEvent.Code)
		}
	}
	if err := stream.Err(); err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	return nil, fantasy.NewIncompleteStreamError()
}

func isTerminalResponseEvent(eventType string) bool {
	switch eventType {
	case "response.completed", "response.incomplete", "response.failed":
		return true
	default:
		return false
	}
}

// NOTE: The socket returns to the pool at the terminal event and is aborted on any other exit.
type responsesSocketDecoder struct {
	ctx    context.Context
	pool   *responsesSocketPool
	socket *responsesSocket
	// NOTE: Nil when the caller manages previous_response_id itself.
	chain *responsesChain
	// NOTE: Repeats the request in full when the server refuses a continuation.
	resend   *responses.ResponsesClientEventResponseCreateParam
	received bool
	event    ssestream.Event
	err      error
	done     bool
}

func (d *responsesSocketDecoder) Next() bool {
	for !d.done {
		d.socket.body.waiting.Store(d)
		event, err := d.socket.connection.Recv(d.ctx)
		d.socket.body.waiting.Store(nil)
		if err != nil {
			d.abort(err)
			return false
		}
		if d.refusedContinuation(event) {
			fantasy.NoteStreamActivity(d.ctx)
			if err := d.resendInFull(); err != nil {
				d.abort(err)
				return false
			}
			continue
		}
		d.received = true
		d.event = ssestream.Event{Type: event.Type, Data: []byte(event.RawJSON())}
		if isTerminalResponseEvent(event.Type) {
			d.finish(event)
		}
		return true
	}
	return false
}

func (d *responsesSocketDecoder) refusedContinuation(event responses.ResponsesServerEventUnion) bool {
	if d.resend == nil || d.received || event.Type != "error" {
		return false
	}
	var envelope streamErrorEnvelope
	return json.Unmarshal([]byte(event.RawJSON()), &envelope) == nil && envelope.Error.Code == previousResponseNotFoundCode
}

func (d *responsesSocketDecoder) resendInFull() error {
	resend := *d.resend
	d.resend = nil
	d.socket.continuationRefused = true
	return d.socket.connection.Create(d.ctx, resend)
}

// NOTE: Only a completed response leaves the socket a chain to continue from.
func (d *responsesSocketDecoder) finish(event responses.ResponsesServerEventUnion) {
	d.done = true
	d.socket.chain = responsesChain{}
	if d.chain != nil && event.Type == "response.completed" && !d.socket.continuationRefused {
		completed := event.OfResponsesServerEventResponseWsCompleted.Response
		d.chain.responseID = completed.ID
		d.chain.output = assistantTurnOfOutput(completed.Output)
		d.socket.chain = *d.chain
	}
	d.pool.put(d.socket)
}

func (d *responsesSocketDecoder) abort(err error) {
	d.done = true
	d.socket.connection.Abort()
	if ctxErr := d.ctx.Err(); ctxErr != nil {
		d.err = ctxErr
		return
	}
	d.err = fmt.Errorf("%w: responses websocket: %v", io.ErrUnexpectedEOF, err)
}

func (d *responsesSocketDecoder) Event() ssestream.Event { return d.event }

func (d *responsesSocketDecoder) Err() error { return d.err }

func (d *responsesSocketDecoder) Close() error {
	if !d.done {
		d.done = true
		d.socket.connection.Abort()
	}
	return nil
}
