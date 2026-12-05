package fantasy

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func silentAfterTextStart(calls *atomic.Int32) *mockLanguageModel {
	return &mockLanguageModel{
		streamFunc: func(ctx context.Context, _ Call) (StreamResponse, error) {
			calls.Add(1)
			return func(yield func(StreamPart) bool) {
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "t1"}) {
					return
				}
				<-ctx.Done()
				yield(StreamPart{Type: StreamPartTypeError, Error: ctx.Err()})
			}, nil
		},
	}
}

func TestStreamingAgent_RetriesAStepWhoseStreamWentIdle(t *testing.T) {
	t.Parallel()

	var streamCalls atomic.Int32
	agent := NewAgent(silentAfterTextStart(&streamCalls), WithStreamIdleTimeout(idleTestTimeout))

	ctx, cancel := context.WithCancel(t.Context())
	var retried []*ProviderError
	_, err := agent.Stream(ctx, AgentStreamCall{
		Prompt: "hi",
		OnRetry: func(err *ProviderError, _ time.Duration) {
			retried = append(retried, err)
			// NOTE: Ends the run before the default backoff would start the next attempt.
			cancel()
		},
	})

	require.Len(t, retried, 1, "the idle step must reach the retry layer")
	requireIdleTimeout(t, retried[0])
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, int32(1), streamCalls.Load())
}

func TestStreamingAgent_ReportsAnIdleStreamWhenRetriesAreOff(t *testing.T) {
	t.Parallel()

	var streamCalls atomic.Int32
	agent := NewAgent(silentAfterTextStart(&streamCalls), WithStreamIdleTimeout(idleTestTimeout))

	_, err := agent.Stream(t.Context(), AgentStreamCall{Prompt: "hi", MaxRetries: new(0)})

	requireIdleTimeout(t, err)
	require.Equal(t, int32(1), streamCalls.Load())
}

func TestStreamingAgent_WaitsForASlowStreamWithoutAnIdleTimeout(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{
		streamFunc: func(_ context.Context, _ Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				time.Sleep(3 * idleTestTimeout)
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "t1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "t1", Delta: "late"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "t1"}) {
					return
				}
				yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
			}, nil
		},
	}

	result, err := NewAgent(model).Stream(t.Context(), AgentStreamCall{Prompt: "hi"})

	require.NoError(t, err)
	require.Equal(t, FinishReasonStop, result.Response.FinishReason)
}

func TestStreamingAgent_ASlowStreamEndsWithAnIdleTimeoutThatNeverFires(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{
		streamFunc: func(_ context.Context, _ Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				for range 10 {
					time.Sleep(idleTestTimeout / 4)
					if !yield(StreamPart{Type: StreamPartTypeKeepalive}) {
						return
					}
				}
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "t1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "t1"}) {
					return
				}
				yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
			}, nil
		},
	}

	result, err := NewAgent(model, WithStreamIdleTimeout(idleTestTimeout)).Stream(t.Context(), AgentStreamCall{Prompt: "hi"})

	require.NoError(t, err)
	require.Equal(t, FinishReasonStop, result.Response.FinishReason)
}
