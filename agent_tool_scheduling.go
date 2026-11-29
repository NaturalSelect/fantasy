package fantasy

import "fmt"

const defaultMaxParallelToolCalls = 5

// scheduleToolCalls returns one result per call, in call order. Adjacent calls
// for which isParallel reports true overlap, at most limit at a time; any
// other call runs alone once every earlier call has finished. A limit below 1
// selects the default and 1 runs every call serially.
func scheduleToolCalls(toolCalls []ToolCallContent, limit int, isParallel func(i int) bool, run func(i int) ToolResultContent, callback func(ToolResultContent) error) []ToolResultContent {
	if limit < 1 {
		limit = defaultMaxParallelToolCalls
	}
	overlaps := func(i int) bool { return limit > 1 && isParallel(i) }

	collector := &resultCollector{
		results:  make([]ToolResultContent, len(toolCalls)),
		done:     make([]bool, len(toolCalls)),
		callback: callback,
	}
	for start := 0; start < len(toolCalls); {
		end := start + 1
		if overlaps(start) {
			for end < len(toolCalls) && overlaps(end) {
				end++
			}
		}
		if end-start == 1 {
			collector.add(start, run(start))
		} else {
			runConcurrently(toolCalls, start, end, limit, run, collector)
		}
		start = end
	}
	return collector.results
}

// resultCollector hands results to its callback in call order, whatever order
// the calls finish in. It is not safe for concurrent use.
type resultCollector struct {
	results   []ToolResultContent
	done      []bool
	delivered int
	callback  func(result ToolResultContent) error
}

func (c *resultCollector) add(index int, result ToolResultContent) {
	c.results[index] = result
	c.done[index] = true
	for c.delivered < len(c.results) && c.done[c.delivered] {
		if c.callback != nil {
			_ = c.callback(c.results[c.delivered])
		}
		c.delivered++
	}
}

// runConcurrently runs every call in [start, end) with at most limit in
// flight and returns once all have reported. Only this goroutine touches the
// collector, so its callback never runs concurrently.
func runConcurrently(toolCalls []ToolCallContent, start, end, limit int, run func(i int) ToolResultContent, collector *resultCollector) {
	type indexedResult struct {
		index  int
		result ToolResultContent
	}
	finished := make(chan indexedResult, end-start)
	slots := make(chan struct{}, limit)
	next := start
	for received := 0; received < end-start; {
		// NOTE: A nil channel never becomes ready, which disables the launch case once every call has started.
		var launch chan<- struct{}
		if next < end {
			launch = slots
		}
		select {
		case launch <- struct{}{}:
			i := next
			next++
			go func() {
				// NOTE: runtime.Goexit skips the assignment below but still runs the defer, so the call reports a failure instead of leaving the batch waiting.
				result := exitedToolResult(toolCalls[i])
				defer func() {
					<-slots
					finished <- indexedResult{index: i, result: result}
				}()
				result = run(i)
			}()
		case r := <-finished:
			received++
			collector.add(r.index, r.result)
		}
	}
}

func exitedToolResult(toolCall ToolCallContent) ToolResultContent {
	return ToolResultContent{
		ToolCallID: toolCall.ToolCallID,
		ToolName:   toolCall.ToolName,
		Result:     ToolResultOutputContentError{Error: fmt.Errorf("tool %q ended its goroutine without returning a result", toolCall.ToolName)},
	}
}
