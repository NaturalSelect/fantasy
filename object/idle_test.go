package object

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

const (
	idleTimeout   = 100 * time.Millisecond
	idleBeatGap   = 20 * time.Millisecond
	idleBeatCount = 15
)

// idleObjectModel streams objects through one of the helpers, on top of a model stream the test scripts.
type idleObjectModel struct {
	stream func(ctx context.Context, yield func(fantasy.StreamPart) bool)
	helper func(ctx context.Context, model fantasy.LanguageModel, call fantasy.ObjectCall) (fantasy.ObjectStreamResponse, error)
}

func (m idleObjectModel) Generate(context.Context, fantasy.Call) (*fantasy.Response, error) {
	return nil, fmt.Errorf("not implemented")
}

func (m idleObjectModel) Stream(ctx context.Context, _ fantasy.Call) (fantasy.StreamResponse, error) {
	return func(yield func(fantasy.StreamPart) bool) { m.stream(ctx, yield) }, nil
}

func (m idleObjectModel) GenerateObject(context.Context, fantasy.ObjectCall) (*fantasy.ObjectResponse, error) {
	return nil, fmt.Errorf("not implemented")
}

func (m idleObjectModel) StreamObject(ctx context.Context, call fantasy.ObjectCall) (fantasy.ObjectStreamResponse, error) {
	return m.helper(ctx, m, call)
}

func (m idleObjectModel) Provider() string { return "mock" }
func (m idleObjectModel) Model() string    { return "mock" }

var idleHelpers = map[string]func(ctx context.Context, model fantasy.LanguageModel, call fantasy.ObjectCall) (fantasy.ObjectStreamResponse, error){
	"tool": StreamWithTool,
	"text": StreamWithText,
}

func TestStreamWithIdleTimeout_ABusyModelThatMakesNoObjectPartsStaysAlive(t *testing.T) {
	t.Parallel()

	for name, helper := range idleHelpers {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			model := idleObjectModel{
				helper: helper,
				stream: func(ctx context.Context, yield func(fantasy.StreamPart) bool) {
					// NOTE: Warnings and reasoning make no object part, so only the helper can pass them on.
					for range idleBeatCount {
						time.Sleep(idleBeatGap)
						if !yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeReasoningDelta, Delta: "thinking"}) {
							return
						}
					}
					if ctx.Err() != nil {
						yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeError, Error: ctx.Err()})
						return
					}
					yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeTextDelta, Delta: `{"name":"lasagna"}`})
					yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeFinish, FinishReason: fantasy.FinishReasonStop})
				},
			}

			result, err := StreamWithIdleTimeout[testRecipe](t.Context(), model, fantasy.ObjectCall{Prompt: fantasy.Prompt{fantasy.NewUserMessage("generate")}}, idleTimeout)
			require.NoError(t, err)

			object, err := result.Object()
			require.NoError(t, err)
			require.Equal(t, "lasagna", object.Object.Name)
		})
	}
}

func TestStreamWithIdleTimeout_ASilentModelEndsWithARetryableError(t *testing.T) {
	t.Parallel()

	for name, helper := range idleHelpers {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			model := idleObjectModel{
				helper: helper,
				stream: func(ctx context.Context, yield func(fantasy.StreamPart) bool) {
					<-ctx.Done()
					yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeError, Error: ctx.Err()})
				},
			}

			result, err := StreamWithIdleTimeout[testRecipe](t.Context(), model, fantasy.ObjectCall{Prompt: fantasy.Prompt{fantasy.NewUserMessage("generate")}}, idleTimeout)
			require.NoError(t, err)

			_, err = result.Object()
			require.ErrorIs(t, err, fantasy.ErrStreamIdleTimeout)
			require.NotErrorIs(t, err, context.Canceled)
			providerErr, ok := errors.AsType[*fantasy.ProviderError](err)
			require.True(t, ok)
			require.True(t, providerErr.IsRetryable())
		})
	}
}

func TestStreamWithIdleTimeout_WithoutATimeoutAnIdleModelIsLeftAlone(t *testing.T) {
	t.Parallel()

	model := idleObjectModel{
		helper: StreamWithTool,
		stream: func(_ context.Context, yield func(fantasy.StreamPart) bool) {
			time.Sleep(3 * idleTimeout)
			yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeTextDelta, Delta: `{"name":"lasagna"}`})
			yield(fantasy.StreamPart{Type: fantasy.StreamPartTypeFinish, FinishReason: fantasy.FinishReasonStop})
		},
	}

	result, err := Stream[testRecipe](t.Context(), model, fantasy.ObjectCall{Prompt: fantasy.Prompt{fantasy.NewUserMessage("generate")}})
	require.NoError(t, err)

	object, err := result.Object()
	require.NoError(t, err)
	require.Equal(t, "lasagna", object.Object.Name)
}
