package fantasy

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type idleObjectModel struct {
	*mockLanguageModel
	streamObject func(ctx context.Context) (ObjectStreamResponse, error)
}

func (m idleObjectModel) StreamObject(ctx context.Context, _ ObjectCall) (ObjectStreamResponse, error) {
	return m.streamObject(ctx)
}

func idleObjectStream(stream func(ctx context.Context, yield func(ObjectStreamPart) bool)) idleObjectModel {
	return idleObjectModel{
		mockLanguageModel: &mockLanguageModel{},
		streamObject: func(ctx context.Context) (ObjectStreamResponse, error) {
			return func(yield func(ObjectStreamPart) bool) { stream(ctx, yield) }, nil
		},
	}
}

func collectIdleObjectParts(t *testing.T, model LanguageModel, timeout time.Duration) []ObjectStreamPart {
	t.Helper()

	stream, err := StreamObjectWithIdleTimeout(t.Context(), model, ObjectCall{}, timeout)
	require.NoError(t, err)
	var parts []ObjectStreamPart
	for part := range stream {
		parts = append(parts, part)
	}
	return parts
}

func TestStreamObjectWithIdleTimeout_EndsASilentStream(t *testing.T) {
	t.Parallel()

	var cause error
	model := idleObjectStream(func(ctx context.Context, yield func(ObjectStreamPart) bool) {
		if !yield(ObjectStreamPart{Type: ObjectStreamPartTypeObject, Object: map[string]any{"a": 1}}) {
			return
		}
		<-ctx.Done()
		cause = context.Cause(ctx)
		yield(ObjectStreamPart{Type: ObjectStreamPartTypeError, Error: ctx.Err()})
	})

	parts := collectIdleObjectParts(t, model, idleTestTimeout)

	require.Len(t, parts, 2)
	require.Equal(t, ObjectStreamPartTypeObject, parts[0].Type)
	require.Equal(t, ObjectStreamPartTypeError, parts[1].Type)
	requireIdleTimeout(t, parts[1].Error)
	require.ErrorIs(t, cause, ErrStreamIdleTimeout, "the provider must be told why its request was canceled")
}

func TestStreamObjectWithIdleTimeout_ReportsTheTimeoutWhenTheProviderSaysNothing(t *testing.T) {
	t.Parallel()

	model := idleObjectStream(func(ctx context.Context, _ func(ObjectStreamPart) bool) {
		<-ctx.Done()
	})

	parts := collectIdleObjectParts(t, model, idleTestTimeout)

	require.Len(t, parts, 1, "silence before the first part counts, and the stream ends with one error")
	require.Equal(t, ObjectStreamPartTypeError, parts[0].Type)
	requireIdleTimeout(t, parts[0].Error)
}

func TestStreamObjectWithIdleTimeout_EndsACallThatNeverReturns(t *testing.T) {
	t.Parallel()

	model := idleObjectModel{
		mockLanguageModel: &mockLanguageModel{},
		streamObject: func(ctx context.Context) (ObjectStreamResponse, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}

	stream, err := StreamObjectWithIdleTimeout(t.Context(), model, ObjectCall{}, idleTestTimeout)

	require.Nil(t, stream)
	requireIdleTimeout(t, err)
}

func TestStreamObjectWithIdleTimeout_ReportedActivityKeepsTheStreamAlive(t *testing.T) {
	t.Parallel()

	const beats = 20
	model := idleObjectStream(func(ctx context.Context, yield func(ObjectStreamPart) bool) {
		for range beats {
			time.Sleep(20 * time.Millisecond)
			NoteStreamActivity(ctx)
		}
		if ctx.Err() != nil {
			yield(ObjectStreamPart{Type: ObjectStreamPartTypeError, Error: ctx.Err()})
			return
		}
		yield(ObjectStreamPart{Type: ObjectStreamPartTypeFinish, FinishReason: FinishReasonStop})
	})

	// NOTE: The stream lasts longer than the timeout, and no gap in it does.
	parts := collectIdleObjectParts(t, model, 250*time.Millisecond)

	require.Len(t, parts, 1)
	require.Equal(t, ObjectStreamPartTypeFinish, parts[0].Type)
}

func TestStreamObjectWithIdleTimeout_AFinishedStreamIsNotReportedAsIdle(t *testing.T) {
	t.Parallel()

	model := idleObjectStream(func(ctx context.Context, yield func(ObjectStreamPart) bool) {
		if !yield(ObjectStreamPart{Type: ObjectStreamPartTypeFinish, FinishReason: FinishReasonStop}) {
			return
		}
		<-ctx.Done()
	})

	parts := collectIdleObjectParts(t, model, idleTestTimeout)

	require.Len(t, parts, 1)
	require.Equal(t, ObjectStreamPartTypeFinish, parts[0].Type)
}

func TestStreamObjectWithIdleTimeout_KeepsAProvidersOwnError(t *testing.T) {
	t.Parallel()

	model := idleObjectStream(func(_ context.Context, yield func(ObjectStreamPart) bool) {
		yield(ObjectStreamPart{Type: ObjectStreamPartTypeError, Error: &Error{Title: "boom"}})
	})

	parts := collectIdleObjectParts(t, model, time.Minute)

	require.Len(t, parts, 1)
	require.NotErrorIs(t, parts[0].Error, ErrStreamIdleTimeout)
	require.Equal(t, "boom", parts[0].Error.(*Error).Title)
}

func TestStreamObjectWithIdleTimeout_LeavesTheStreamAloneWithoutATimeout(t *testing.T) {
	t.Parallel()

	for _, timeout := range []time.Duration{0, -time.Second} {
		parent := t.Context()
		var seen context.Context
		model := idleObjectModel{
			mockLanguageModel: &mockLanguageModel{},
			streamObject: func(ctx context.Context) (ObjectStreamResponse, error) {
				seen = ctx
				return func(yield func(ObjectStreamPart) bool) {
					yield(ObjectStreamPart{Type: ObjectStreamPartTypeFinish})
				}, nil
			},
		}

		stream, err := StreamObjectWithIdleTimeout(parent, model, ObjectCall{}, timeout)
		require.NoError(t, err)
		for range stream {
		}

		require.True(t, seen == parent, "timeout %s must hand the provider the caller's own context", timeout)
	}
}
