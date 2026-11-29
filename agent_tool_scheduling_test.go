package fantasy

import (
	"context"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type schedulingInput struct{}

// eventLog records tool events in the order they happen.
type eventLog struct {
	mu     sync.Mutex
	events []string
}

func (l *eventLog) add(event string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.events = append(l.events, event)
}

func (l *eventLog) snapshot() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.events)
}

func (l *eventLog) indexOf(t *testing.T, event string) int {
	t.Helper()
	index := slices.Index(l.snapshot(), event)
	require.NotEqual(t, -1, index, "event %q was never logged", event)
	return index
}

// newLoggedTool returns a tool that logs when it starts and ends and sleeps
// for delay in between.
func newLoggedTool(name string, parallel bool, delay time.Duration, log *eventLog) AgentTool {
	fn := func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
		log.add("start:" + name)
		time.Sleep(delay)
		log.add("end:" + name)
		return NewTextResponse(name), nil
	}
	if parallel {
		return NewParallelAgentTool(name, "test tool", fn)
	}
	return NewAgentTool(name, "test tool", fn)
}

func newToolCall(id, name string) ToolCallContent {
	return ToolCallContent{ToolCallID: id, ToolName: name, Input: `{}`}
}

func hasToolMessage(call Call) bool {
	return slices.ContainsFunc(call.Prompt, func(msg Message) bool {
		return msg.Role == MessageRoleTool
	})
}

// newToolCallModel returns a model that requests calls on its first turn and
// answers with text once tool results are in the prompt. The counter holds
// how many times the model was asked.
func newToolCallModel(calls []ToolCallContent) (*mockLanguageModel, *atomic.Int32) {
	var modelCalls atomic.Int32
	return &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			modelCalls.Add(1)
			if hasToolMessage(call) {
				return &Response{
					Content:      []Content{TextContent{Text: "done"}},
					Usage:        Usage{TotalTokens: 5},
					FinishReason: FinishReasonStop,
				}, nil
			}
			content := make([]Content, 0, len(calls))
			for _, c := range calls {
				content = append(content, c)
			}
			return &Response{
				Content:      content,
				Usage:        Usage{TotalTokens: 10},
				FinishReason: FinishReasonToolCalls,
			}, nil
		},
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			modelCalls.Add(1)
			if hasToolMessage(call) {
				return func(yield func(StreamPart) bool) {
					yield(StreamPart{Type: StreamPartTypeTextStart, ID: "t"})
					yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "t", Delta: "done"})
					yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "t"})
					yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop, Usage: Usage{TotalTokens: 5}})
				}, nil
			}
			return func(yield func(StreamPart) bool) {
				for _, c := range calls {
					if !yield(StreamPart{Type: StreamPartTypeToolCall, ID: c.ToolCallID, ToolCallName: c.ToolName, ToolCallInput: c.Input}) {
						return
					}
				}
				yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonToolCalls, Usage: Usage{TotalTokens: 10}})
			}, nil
		},
	}, &modelCalls
}

// agentRunners run an agent through each execution path that shares the tool
// scheduler.
var agentRunners = map[string]func(ctx context.Context, agent Agent) (*AgentResult, error){
	"Generate": func(ctx context.Context, agent Agent) (*AgentResult, error) {
		return agent.Generate(ctx, AgentCall{Prompt: "run tools"})
	},
	"Stream": func(ctx context.Context, agent Agent) (*AgentResult, error) {
		return agent.Stream(ctx, AgentStreamCall{Prompt: "run tools"})
	},
}

func toolResultsOf(step StepResult) []ToolResultContent {
	var results []ToolResultContent
	for _, c := range step.Content {
		if tr, ok := AsContentType[ToolResultContent](c); ok {
			results = append(results, tr)
		}
	}
	return results
}

func eachAgentRunner(t *testing.T, test func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error))) {
	t.Helper()
	for name, run := range agentRunners {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			test(t, run)
		})
	}
}

func TestToolScheduling_SerialToolIsABarrier(t *testing.T) {
	t.Parallel()

	eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
		var log eventLog
		model, _ := newToolCallModel([]ToolCallContent{
			newToolCall("c1", "p1"),
			newToolCall("c2", "s"),
			newToolCall("c3", "p2"),
		})
		agent := NewAgent(model, WithTools(
			newLoggedTool("p1", true, 50*time.Millisecond, &log),
			newLoggedTool("s", false, 0, &log),
			newLoggedTool("p2", true, 0, &log),
		))

		result, err := run(context.Background(), agent)
		require.NoError(t, err)

		require.Less(t, log.indexOf(t, "end:p1"), log.indexOf(t, "start:s"))
		require.Less(t, log.indexOf(t, "end:s"), log.indexOf(t, "start:p2"))

		var ids []string
		for _, tr := range toolResultsOf(result.Steps[0]) {
			ids = append(ids, tr.ToolCallID)
		}
		require.Equal(t, []string{"c1", "c2", "c3"}, ids)
	})
}

func TestToolScheduling_AdjacentParallelToolsOverlap(t *testing.T) {
	t.Parallel()

	eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
		startedA := make(chan struct{})
		startedB := make(chan struct{})
		// Each tool succeeds only if the other has started while it waits.
		waitForPeer := func(own, peer chan struct{}) func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
			return func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
				close(own)
				select {
				case <-peer:
					return NewTextResponse("overlapped"), nil
				case <-time.After(5 * time.Second):
					return NewTextErrorResponse("peer never started"), nil
				}
			}
		}
		model, _ := newToolCallModel([]ToolCallContent{newToolCall("c1", "a"), newToolCall("c2", "b")})
		agent := NewAgent(model, WithTools(
			NewParallelAgentTool("a", "test tool", waitForPeer(startedA, startedB)),
			NewParallelAgentTool("b", "test tool", waitForPeer(startedB, startedA)),
		))

		result, err := run(context.Background(), agent)
		require.NoError(t, err)

		for _, tr := range toolResultsOf(result.Steps[0]) {
			require.Equal(t, ToolResultOutputContentText{Text: "overlapped"}, tr.Result)
		}
	})
}

func TestToolScheduling_MaxParallelToolCallsCapsConcurrency(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		limit int
		max   int32
	}{
		{name: "default", limit: 0, max: defaultMaxParallelToolCalls},
		{name: "two", limit: 2, max: 2},
		{name: "serial", limit: 1, max: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
				var inFlight, peak atomic.Int32
				tool := NewParallelAgentTool("work", "test tool",
					func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
						now := inFlight.Add(1)
						defer inFlight.Add(-1)
						for {
							seen := peak.Load()
							if now <= seen || peak.CompareAndSwap(seen, now) {
								break
							}
						}
						time.Sleep(20 * time.Millisecond)
						return NewTextResponse("ok"), nil
					})
				calls := make([]ToolCallContent, 0, 8)
				for i := range 8 {
					calls = append(calls, newToolCall("c"+string(rune('0'+i)), "work"))
				}
				model, _ := newToolCallModel(calls)
				agent := NewAgent(model, WithTools(tool), WithMaxParallelToolCalls(tt.limit))

				_, err := run(context.Background(), agent)
				require.NoError(t, err)
				require.LessOrEqual(t, peak.Load(), tt.max)
			})
		})
	}
}

func TestToolScheduling_LimitOfOneRunsInCallOrder(t *testing.T) {
	t.Parallel()

	eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
		var log eventLog
		model, _ := newToolCallModel([]ToolCallContent{
			newToolCall("c1", "a"),
			newToolCall("c2", "b"),
			newToolCall("c3", "c"),
		})
		agent := NewAgent(
			model,
			WithTools(
				newLoggedTool("a", true, 30*time.Millisecond, &log),
				newLoggedTool("b", true, 10*time.Millisecond, &log),
				newLoggedTool("c", true, 0, &log),
			),
			WithMaxParallelToolCalls(1),
		)

		_, err := run(context.Background(), agent)
		require.NoError(t, err)
		require.Equal(t, []string{"start:a", "end:a", "start:b", "end:b", "start:c", "end:c"}, log.snapshot())
	})
}

func TestToolScheduling_DuplicateToolCallIDsKeepCallOrder(t *testing.T) {
	t.Parallel()

	eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
		var log eventLog
		model, _ := newToolCallModel([]ToolCallContent{
			newToolCall("dup", "slow"),
			newToolCall("dup", "fast"),
		})
		agent := NewAgent(model, WithTools(
			newLoggedTool("slow", true, 50*time.Millisecond, &log),
			newLoggedTool("fast", true, 0, &log),
		))

		result, err := run(context.Background(), agent)
		require.NoError(t, err)

		var names []string
		for _, tr := range toolResultsOf(result.Steps[0]) {
			names = append(names, tr.ToolName)
		}
		require.Equal(t, []string{"slow", "fast"}, names)
	})
}

func TestToolScheduling_CancelStopsLaterCallsFromStarting(t *testing.T) {
	t.Parallel()

	eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		var secondRuns atomic.Int32
		canceler := NewAgentTool("canceler", "cancels the run",
			func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
				cancel()
				return NewTextResponse("canceled"), nil
			})
		second := NewAgentTool("second", "must not run",
			func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
				secondRuns.Add(1)
				return NewTextResponse("ran"), nil
			})
		model, modelCalls := newToolCallModel([]ToolCallContent{
			newToolCall("c1", "canceler"),
			newToolCall("c2", "second"),
		})
		agent := NewAgent(model, WithTools(canceler, second))

		_, err := run(ctx, agent)
		require.ErrorIs(t, err, context.Canceled)
		require.Zero(t, secondRuns.Load())
		require.Equal(t, int32(1), modelCalls.Load(), "the model must not be asked again after a cancel")
	})
}

func TestStreamingAgent_OnToolResultFollowsCallOrderWithoutOverlap(t *testing.T) {
	t.Parallel()

	// The slow tool finishes only after the fast one has, so the fast result
	// is ready first and must be held back; running them serially times out.
	fastDone := make(chan struct{})
	slow := NewParallelAgentTool("slow", "test tool",
		func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
			select {
			case <-fastDone:
				return NewTextResponse("slow"), nil
			case <-time.After(5 * time.Second):
				return NewTextErrorResponse("fast never finished"), nil
			}
		})
	fast := NewParallelAgentTool("fast", "test tool",
		func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
			close(fastDone)
			return NewTextResponse("fast"), nil
		})
	model, _ := newToolCallModel([]ToolCallContent{
		newToolCall("call-slow", "slow"),
		newToolCall("call-fast", "fast"),
	})
	agent := NewAgent(model, WithTools(slow, fast))

	var active, overlaps atomic.Int32
	var delivered []ToolResultContent
	_, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt: "run both",
		OnToolResult: func(result ToolResultContent) error {
			if active.Add(1) > 1 {
				overlaps.Add(1)
			}
			defer active.Add(-1)
			delivered = append(delivered, result)
			return nil
		},
	})
	require.NoError(t, err)
	require.Zero(t, overlaps.Load(), "OnToolResult must never run concurrently")
	require.Len(t, delivered, 2)
	require.Equal(t, "call-slow", delivered[0].ToolCallID)
	require.Equal(t, ToolResultOutputContentText{Text: "slow"}, delivered[0].Result)
	require.Equal(t, "call-fast", delivered[1].ToolCallID)
}

func TestStreamingAgent_OnToolResultDeliversProviderResultsWhileStreaming(t *testing.T) {
	t.Parallel()

	var log eventLog
	model, _ := newToolCallModel([]ToolCallContent{newToolCall("call-local", "local")})
	followUp := model.streamFunc
	model.streamFunc = func(ctx context.Context, call Call) (StreamResponse, error) {
		if hasToolMessage(call) {
			return followUp(ctx, call)
		}
		return func(yield func(StreamPart) bool) {
			yield(StreamPart{Type: StreamPartTypeToolCall, ID: "call-local", ToolCallName: "local", ToolCallInput: `{}`})
			yield(StreamPart{Type: StreamPartTypeToolCall, ID: "call-provider", ToolCallName: "web_search", ToolCallInput: `{}`, ProviderExecuted: true})
			yield(StreamPart{Type: StreamPartTypeToolResult, ID: "call-provider", ToolCallName: "web_search", ProviderExecuted: true})
			yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonToolCalls})
		}, nil
	}
	agent := NewAgent(model, WithTools(newLoggedTool("local", false, 0, &log)))

	var delivered []string
	_, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt: "run both",
		OnToolResult: func(result ToolResultContent) error {
			delivered = append(delivered, result.ToolCallID)
			return nil
		},
	})
	require.NoError(t, err)
	// NOTE: The provider already ran its call, so its result is not held for local tools that start after the stream ends.
	require.Equal(t, []string{"call-provider", "call-local"}, delivered)
}

func TestToolScheduling_ToolThatExitsItsGoroutineBecomesAnErrorResult(t *testing.T) {
	t.Parallel()

	eachAgentRunner(t, func(t *testing.T, run func(ctx context.Context, agent Agent) (*AgentResult, error)) {
		var log eventLog
		exits := NewParallelAgentTool("exits", "test tool",
			func(ctx context.Context, _ schedulingInput, _ ToolCall) (ToolResponse, error) {
				runtime.Goexit()
				return ToolResponse{}, nil
			})
		model, _ := newToolCallModel([]ToolCallContent{newToolCall("c1", "exits"), newToolCall("c2", "ok")})
		agent := NewAgent(model, WithTools(exits, newLoggedTool("ok", true, 0, &log)))

		type outcome struct {
			result *AgentResult
			err    error
		}
		done := make(chan outcome, 1)
		go func() {
			result, err := run(context.Background(), agent)
			done <- outcome{result, err}
		}()

		select {
		case got := <-done:
			require.NoError(t, got.err)
			results := toolResultsOf(got.result.Steps[0])
			require.Len(t, results, 2)
			require.Equal(t, "c1", results[0].ToolCallID)
			failure, ok := AsToolResultOutputType[ToolResultOutputContentError](results[0].Result)
			require.True(t, ok)
			require.ErrorContains(t, failure.Error, `tool "exits"`)
			require.Equal(t, "c2", results[1].ToolCallID)
			require.Equal(t, ToolResultOutputContentText{Text: "ok"}, results[1].Result)
		case <-time.After(5 * time.Second):
			require.FailNow(t, "the agent never returned after a tool exited its goroutine")
		}
	})
}
