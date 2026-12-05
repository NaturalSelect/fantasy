package fantasy

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"sync"
	"time"
)

// StreamWithIdleTimeout ends a stream with a retryable error after timeout without a part or reported data, and leaves it unchanged when timeout is not positive.
func StreamWithIdleTimeout(ctx context.Context, model LanguageModel, call Call, timeout time.Duration) (StreamResponse, error) {
	return withIdleTimeout(ctx, timeout, func(ctx context.Context) (StreamResponse, error) {
		return model.Stream(ctx, call)
	}, streamPartKinds)
}

// StreamObjectWithIdleTimeout ends an object stream with a retryable error after timeout without a part or reported data, and leaves it unchanged when timeout is not positive.
func StreamObjectWithIdleTimeout(ctx context.Context, model LanguageModel, call ObjectCall, timeout time.Duration) (ObjectStreamResponse, error) {
	return withIdleTimeout(ctx, timeout, func(ctx context.Context) (ObjectStreamResponse, error) {
		return model.StreamObject(ctx, call)
	}, objectPartKinds)
}

func withIdleTimeout[P any](ctx context.Context, timeout time.Duration, open func(context.Context) (iter.Seq[P], error), kinds partKinds[P]) (iter.Seq[P], error) {
	if timeout <= 0 {
		return open(ctx)
	}

	watch := newStreamIdleWatch(ctx, timeout)
	stream, err := open(watch.ctx)
	if err != nil {
		expired := watch.expired()
		watch.stop()
		if expired {
			return nil, watch.timeoutError()
		}
		return nil, err
	}
	return watchParts(watch, stream, kinds), nil
}

// partKinds tells the watchdog how to read and build the parts of one kind of stream.
type partKinds[P any] struct {
	isFinish  func(P) bool
	isError   func(P) bool
	withError func(P, error) P
	errorPart func(error) P
}

var streamPartKinds = partKinds[StreamPart]{
	isFinish:  func(part StreamPart) bool { return part.Type == StreamPartTypeFinish },
	isError:   func(part StreamPart) bool { return part.Type == StreamPartTypeError },
	withError: func(part StreamPart, err error) StreamPart { part.Error = err; return part },
	errorPart: func(err error) StreamPart { return StreamPart{Type: StreamPartTypeError, Error: err} },
}

var objectPartKinds = partKinds[ObjectStreamPart]{
	isFinish:  func(part ObjectStreamPart) bool { return part.Type == ObjectStreamPartTypeFinish },
	isError:   func(part ObjectStreamPart) bool { return part.Type == ObjectStreamPartTypeError },
	withError: func(part ObjectStreamPart, err error) ObjectStreamPart { part.Error = err; return part },
	errorPart: func(err error) ObjectStreamPart { return ObjectStreamPart{Type: ObjectStreamPartTypeError, Error: err} },
}

type streamIdleWatchKey struct{}

// NoteStreamActivity restarts the idle clock of the stream whose request context is ctx, and does nothing when no clock watches it.
func NoteStreamActivity(ctx context.Context) {
	if w, ok := ctx.Value(streamIdleWatchKey{}).(*streamIdleWatch); ok {
		w.touch()
	}
}

type streamIdleWatch struct {
	parent  context.Context
	ctx     context.Context
	cancel  context.CancelCauseFunc
	timeout time.Duration

	mu    sync.Mutex
	timer *time.Timer
	// NOTE: The clock is off while the consumer handles a part and after the stream ends.
	paused bool
}

func newStreamIdleWatch(parent context.Context, timeout time.Duration) *streamIdleWatch {
	ctx, cancel := context.WithCancelCause(parent)
	w := &streamIdleWatch{parent: parent, cancel: cancel, timeout: timeout}
	w.ctx = context.WithValue(ctx, streamIdleWatchKey{}, w)
	w.timer = time.AfterFunc(timeout, func() { cancel(ErrStreamIdleTimeout) })
	return w
}

// NOTE: A canceled parent wins, so the caller's own cancellation is never reported as an idle timeout.
func (w *streamIdleWatch) expired() bool {
	return w.parent.Err() == nil && errors.Is(context.Cause(w.ctx), ErrStreamIdleTimeout)
}

func (w *streamIdleWatch) timeoutError() *ProviderError {
	return &ProviderError{
		Title:          "stream idle timeout",
		Message:        fmt.Sprintf("no data received for %s", w.timeout),
		Cause:          ErrStreamIdleTimeout,
		TransientError: true,
	}
}

func (w *streamIdleWatch) touch() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if !w.paused {
		w.timer.Reset(w.timeout)
	}
}

func (w *streamIdleWatch) pause() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.paused = true
	w.timer.Stop()
}

func (w *streamIdleWatch) resume() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.paused = false
	w.timer.Reset(w.timeout)
}

func (w *streamIdleWatch) stop() {
	w.pause()
	w.cancel(nil)
}

func watchParts[P any](w *streamIdleWatch, stream iter.Seq[P], kinds partKinds[P]) iter.Seq[P] {
	return func(yield func(P) bool) {
		defer w.stop()
		// NOTE: A stream that delivered its finish or an error part has nothing left to report.
		ended := false
		for part := range stream {
			if kinds.isFinish(part) {
				ended = true
			}
			if kinds.isError(part) {
				ended = true
				// NOTE: The provider reports our own cancellation as a context error, which must not hide the timeout.
				if w.expired() {
					part = kinds.withError(part, w.timeoutError())
				}
			}
			w.pause()
			if !yield(part) {
				return
			}
			w.resume()
		}
		if !ended && w.expired() {
			yield(kinds.errorPart(w.timeoutError()))
		}
	}
}
