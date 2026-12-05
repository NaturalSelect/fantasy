package fantasy

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// StreamWithIdleTimeout ends a stream with a retryable error after timeout without a part or reported data, and leaves it unchanged when timeout is not positive.
func StreamWithIdleTimeout(ctx context.Context, model LanguageModel, call Call, timeout time.Duration) (StreamResponse, error) {
	if timeout <= 0 {
		return model.Stream(ctx, call)
	}

	watch := newStreamIdleWatch(ctx, timeout)
	stream, err := model.Stream(watch.ctx, call)
	if err != nil {
		expired := watch.expired()
		watch.stop()
		if expired {
			return nil, watch.timeoutError()
		}
		return nil, err
	}
	return watch.wrap(stream), nil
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

func (w *streamIdleWatch) wrap(stream StreamResponse) StreamResponse {
	return func(yield func(StreamPart) bool) {
		defer w.stop()
		// NOTE: A stream that delivered its finish or an error part has nothing left to report.
		ended := false
		for part := range stream {
			if part.Type == StreamPartTypeFinish {
				ended = true
			}
			if part.Type == StreamPartTypeError {
				ended = true
				// NOTE: The provider reports our own cancellation as a context error, which must not hide the timeout.
				if w.expired() {
					part.Error = w.timeoutError()
				}
			}
			w.pause()
			if !yield(part) {
				return
			}
			w.resume()
		}
		if !ended && w.expired() {
			yield(StreamPart{Type: StreamPartTypeError, Error: w.timeoutError()})
		}
	}
}
