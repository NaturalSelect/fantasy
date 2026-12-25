package fantasy

import (
	"context"
	"errors"
	"iter"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

const idleTestTimeout = 100 * time.Millisecond

func idleModel(stream func(ctx context.Context, yield func(StreamPart) bool)) *mockLanguageModel {
	return &mockLanguageModel{
		streamFunc: func(ctx context.Context, _ Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) { stream(ctx, yield) }, nil
		},
	}
}

func collectIdleParts(t *testing.T, model LanguageModel, timeout time.Duration) []StreamPart {
	t.Helper()

	stream, err := StreamWithIdleTimeout(t.Context(), model, Call{}, timeout)
	require.NoError(t, err)
	var parts []StreamPart
	for part := range stream {
		parts = append(parts, part)
	}
	return parts
}

func requireIdleTimeout(t *testing.T, err error) {
	t.Helper()

	require.ErrorIs(t, err, ErrStreamIdleTimeout)
	require.NotErrorIs(t, err, context.Canceled, "a retry must not mistake the timeout for the caller's cancellation")
	providerErr, ok := errors.AsType[*ProviderError](err)
	require.True(t, ok)
	require.True(t, providerErr.IsRetryable())
}

func TestStreamWithIdleTimeout_EndsASilentStream(t *testing.T) {
	t.Parallel()

	var cause error
	model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
		if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "t1"}) {
			return
		}
		<-ctx.Done()
		cause = context.Cause(ctx)
		yield(StreamPart{Type: StreamPartTypeError, Error: ctx.Err()})
	})

	parts := collectIdleParts(t, model, idleTestTimeout)

	require.Len(t, parts, 2)
	require.Equal(t, StreamPartTypeTextStart, parts[0].Type)
	require.Equal(t, StreamPartTypeError, parts[1].Type)
	requireIdleTimeout(t, parts[1].Error)
	require.ErrorIs(t, cause, ErrStreamIdleTimeout, "the provider must be told why its request was canceled")
}

func TestStreamWithIdleTimeout_ReportsTheTimeoutWhenTheProviderSaysNothing(t *testing.T) {
	t.Parallel()

	model := idleModel(func(ctx context.Context, _ func(StreamPart) bool) {
		<-ctx.Done()
	})

	parts := collectIdleParts(t, model, idleTestTimeout)

	require.Len(t, parts, 1, "silence before the first part counts, and the stream ends with one error")
	require.Equal(t, StreamPartTypeError, parts[0].Type)
	requireIdleTimeout(t, parts[0].Error)
}

func TestStreamWithIdleTimeout_EndsAStreamCallThatNeverReturns(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{
		streamFunc: func(ctx context.Context, _ Call) (StreamResponse, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}

	stream, err := StreamWithIdleTimeout(t.Context(), model, Call{}, idleTestTimeout)

	require.Nil(t, stream)
	requireIdleTimeout(t, err)
}

func TestStreamWithIdleTimeout_KeepalivesKeepTheStreamAlive(t *testing.T) {
	t.Parallel()

	const keepalives = 20
	model := idleModel(func(_ context.Context, yield func(StreamPart) bool) {
		for range keepalives {
			time.Sleep(20 * time.Millisecond)
			if !yield(StreamPart{Type: StreamPartTypeKeepalive}) {
				return
			}
		}
		yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
	})

	// NOTE: The stream lasts longer than the timeout, and no gap in it does.
	parts := collectIdleParts(t, model, 250*time.Millisecond)

	require.Len(t, parts, keepalives+1)
	require.Equal(t, StreamPartTypeFinish, parts[keepalives].Type)
}

func TestStreamWithIdleTimeout_DoesNotCountTheConsumersTime(t *testing.T) {
	t.Parallel()

	var canceled error
	model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
		for range 2 {
			if !yield(StreamPart{Type: StreamPartTypeTextDelta, Delta: "x"}) {
				return
			}
			if canceled = ctx.Err(); canceled != nil {
				return
			}
		}
		yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
	})

	stream, err := StreamWithIdleTimeout(t.Context(), model, Call{}, idleTestTimeout)
	require.NoError(t, err)
	var parts []StreamPart
	for part := range stream {
		time.Sleep(2*idleTestTimeout + idleTestTimeout/2)
		parts = append(parts, part)
	}

	require.NoError(t, canceled)
	require.Len(t, parts, 3)
	require.Equal(t, StreamPartTypeFinish, parts[2].Type)
}

func TestStreamWithIdleTimeout_AFinishedStreamIsNotReportedAsIdle(t *testing.T) {
	t.Parallel()

	model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
		if !yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop}) {
			return
		}
		// NOTE: Some providers report cancellation while waiting for the connection to close.
		<-ctx.Done()
		yield(StreamPart{Type: StreamPartTypeError, Error: ctx.Err()})
	})

	parts := collectIdleParts(t, model, idleTestTimeout)

	require.Len(t, parts, 1)
	require.Equal(t, StreamPartTypeFinish, parts[0].Type)
}

func TestStreamWithIdleTimeout_StoppingEarlyReleasesTheRequest(t *testing.T) {
	t.Parallel()

	var requestCtx context.Context
	model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
		requestCtx = ctx
		for yield(StreamPart{Type: StreamPartTypeTextDelta, Delta: "x"}) {
		}
	})

	stream, err := StreamWithIdleTimeout(t.Context(), model, Call{}, time.Minute)
	require.NoError(t, err)
	next, stop := iter.Pull(stream)
	_, ok := next()
	require.True(t, ok)
	stop()

	require.ErrorIs(t, requestCtx.Err(), context.Canceled)
	require.NotErrorIs(t, context.Cause(requestCtx), ErrStreamIdleTimeout)
}

func TestStreamWithIdleTimeout_PassesTheCallersCancellationThrough(t *testing.T) {
	t.Parallel()

	t.Run("while streaming", func(t *testing.T) {
		t.Parallel()

		ctx, cancel := context.WithCancel(t.Context())
		model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
			cancel()
			<-ctx.Done()
			yield(StreamPart{Type: StreamPartTypeError, Error: ctx.Err()})
		})

		stream, err := StreamWithIdleTimeout(ctx, model, Call{}, time.Minute)
		require.NoError(t, err)
		var parts []StreamPart
		for part := range stream {
			parts = append(parts, part)
		}

		require.Len(t, parts, 1)
		require.ErrorIs(t, parts[0].Error, context.Canceled)
		require.NotErrorIs(t, parts[0].Error, ErrStreamIdleTimeout)
	})

	t.Run("from the stream call", func(t *testing.T) {
		t.Parallel()

		ctx, cancel := context.WithCancel(t.Context())
		model := &mockLanguageModel{
			streamFunc: func(ctx context.Context, _ Call) (StreamResponse, error) {
				cancel()
				<-ctx.Done()
				return nil, ctx.Err()
			},
		}

		_, err := StreamWithIdleTimeout(ctx, model, Call{}, time.Minute)

		require.ErrorIs(t, err, context.Canceled)
		require.NotErrorIs(t, err, ErrStreamIdleTimeout)
	})
}

func TestStreamWithIdleTimeout_KeepsAProvidersOwnError(t *testing.T) {
	t.Parallel()

	boom := errors.New("boom")

	t.Run("in a part", func(t *testing.T) {
		t.Parallel()

		model := idleModel(func(_ context.Context, yield func(StreamPart) bool) {
			yield(StreamPart{Type: StreamPartTypeError, Error: boom})
		})

		parts := collectIdleParts(t, model, time.Minute)

		require.Len(t, parts, 1)
		require.ErrorIs(t, parts[0].Error, boom)
		require.NotErrorIs(t, parts[0].Error, ErrStreamIdleTimeout)
	})

	t.Run("from the stream call", func(t *testing.T) {
		t.Parallel()

		model := &mockLanguageModel{
			streamFunc: func(context.Context, Call) (StreamResponse, error) { return nil, boom },
		}

		_, err := StreamWithIdleTimeout(t.Context(), model, Call{}, time.Minute)

		require.ErrorIs(t, err, boom)
		require.NotErrorIs(t, err, ErrStreamIdleTimeout)
	})
}

func TestStreamWithIdleTimeout_TheCallersCancellationWinsARace(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(t.Context())
	model := idleModel(func(requestCtx context.Context, yield func(StreamPart) bool) {
		<-requestCtx.Done()
		require.ErrorIs(t, context.Cause(requestCtx), ErrStreamIdleTimeout, "the clock must run out first")
		cancel()
		yield(StreamPart{Type: StreamPartTypeError, Error: requestCtx.Err()})
	})

	stream, err := StreamWithIdleTimeout(ctx, model, Call{}, idleTestTimeout)
	require.NoError(t, err)
	var parts []StreamPart
	for part := range stream {
		parts = append(parts, part)
	}

	require.Len(t, parts, 1)
	require.ErrorIs(t, parts[0].Error, context.Canceled, "a canceled caller must not be retried as if the stream had gone idle")
	require.NotErrorIs(t, parts[0].Error, ErrStreamIdleTimeout)
}

func TestNoteStreamActivity_KeepsASilentStreamAlive(t *testing.T) {
	t.Parallel()

	model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
		// NOTE: Nothing but comment lines arrive for longer than the timeout, and no gap between them does.
		for range 20 {
			time.Sleep(20 * time.Millisecond)
			NoteStreamActivity(ctx)
			if ctx.Err() != nil {
				return
			}
		}
		yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
	})

	parts := collectIdleParts(t, model, 250*time.Millisecond)

	require.Len(t, parts, 1)
	require.Equal(t, StreamPartTypeFinish, parts[0].Type)
}

func TestNoteStreamActivity_DoesNotRestartTheClockWhileTheConsumerWorks(t *testing.T) {
	t.Parallel()

	var requestCtx context.Context
	var canceled error
	model := idleModel(func(ctx context.Context, yield func(StreamPart) bool) {
		requestCtx = ctx
		if !yield(StreamPart{Type: StreamPartTypeTextDelta, Delta: "x"}) {
			return
		}
		canceled = ctx.Err()
		yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
	})

	stream, err := StreamWithIdleTimeout(t.Context(), model, Call{}, idleTestTimeout)
	require.NoError(t, err)
	for part := range stream {
		if part.Type == StreamPartTypeTextDelta {
			// NOTE: A late report from the provider's connection while the consumer is busy must not arm the clock.
			NoteStreamActivity(requestCtx)
			time.Sleep(3 * idleTestTimeout)
		}
	}

	require.NoError(t, canceled)
}

func TestNoteStreamActivity_IsHarmlessWithoutAWatchdog(t *testing.T) {
	t.Parallel()

	require.NotPanics(t, func() { NoteStreamActivity(t.Context()) })
}

func TestStreamWithIdleTimeout_LeavesTheStreamAloneWithoutATimeout(t *testing.T) {
	t.Parallel()

	for _, timeout := range []time.Duration{0, -time.Second} {
		parent := t.Context()
		var seen context.Context
		model := &mockLanguageModel{
			streamFunc: func(ctx context.Context, _ Call) (StreamResponse, error) {
				seen = ctx
				return func(yield func(StreamPart) bool) {
					yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
				}, nil
			},
		}

		stream, err := StreamWithIdleTimeout(parent, model, Call{}, timeout)
		require.NoError(t, err)
		for range stream {
		}

		require.True(t, seen == parent, "timeout %s must hand the provider the caller's own context", timeout)
	}
}
