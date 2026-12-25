package openai

import (
	"context"
	"errors"
	"slices"
	"sync"

	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/option"
	"github.com/charmbracelet/openai-go/packages/param"
	"github.com/charmbracelet/openai-go/packages/ssestream"
	"github.com/charmbracelet/openai-go/responses"
)

const (
	responsesStoredChainLimit  = 256
	responsesStoredMaxRefusals = 3
)

// NOTE: Chains live in memory only, so a new provider starts every conversation in full.
type responsesStoredChains struct {
	maxChains   int
	maxRefusals int

	mu sync.Mutex
	// NOTE: Oldest first.
	chains []responsesChain
	// NOTE: Consecutive continuations the server refused, reset by one that completes.
	refusals int
}

func newResponsesStoredChains() *responsesStoredChains {
	return &responsesStoredChains{
		maxChains:   responsesStoredChainLimit,
		maxRefusals: responsesStoredMaxRefusals,
	}
}

// NOTE: The call continues the longest chain its input extends, or is sent in full.
func (c *responsesStoredChains) beginAttempt(model string, params *responses.ResponseNewParams) (*responsesContinuationAttempt, error) {
	attempt := &responsesContinuationAttempt{chains: c, params: params, request: *params}
	// NOTE: A caller that sets previous_response_id manages the chain itself.
	if !params.Store.Value || params.PreviousResponseID.Valid() || c.stopped() {
		return attempt, nil
	}
	input := params.Input.OfInputItemList
	digests, err := digestInput(input)
	if err != nil {
		return nil, err
	}
	attempt.chain = &responsesChain{model: model, inputDigests: digests}
	if parent, added, ok := c.take(model, input, digests); ok {
		attempt.continued = true
		attempt.request.Input = responses.ResponseNewParamsInputUnion{OfInputItemList: added}
		attempt.request.PreviousResponseID = param.NewOpt(parent.responseID)
	}
	return attempt, nil
}

// NOTE: A chain serves one follow-up, so a second call on the same history is sent in full.
func (c *responsesStoredChains) take(model string, input responses.ResponseInputParam, digests []inputItemDigest) (responsesChain, responses.ResponseInputParam, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	pick := -1
	var added responses.ResponseInputParam
	for i, chain := range c.chains {
		rest, continues := chain.continuedBy(model, input, digests)
		if continues && (pick < 0 || len(chain.inputDigests) > len(c.chains[pick].inputDigests)) {
			pick, added = i, rest
		}
	}
	if pick < 0 {
		return responsesChain{}, nil, false
	}
	parent := c.chains[pick]
	c.chains = slices.Delete(c.chains, pick, pick+1)
	return parent, added, true
}

func (c *responsesStoredChains) add(chain responsesChain, continued bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if continued {
		c.refusals = 0
	}
	c.chains = append(c.chains, chain)
	if len(c.chains) > c.maxChains {
		c.chains = slices.Delete(c.chains, 0, 1)
	}
}

func (c *responsesStoredChains) refuse() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.refusals++
}

// NOTE: A server that keeps refusing cannot continue, so the provider stops asking.
func (c *responsesStoredChains) stopped() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.refusals >= c.maxRefusals
}

// NOTE: Belongs to one call, so it is never shared between goroutines.
type responsesContinuationAttempt struct {
	chains *responsesStoredChains
	params *responses.ResponseNewParams
	// NOTE: Nil when the call takes no part in continuation.
	chain     *responsesChain
	request   responses.ResponseNewParams
	continued bool
}

// NOTE: A refused continuation is sent again in full, since the server has lost its parent.
func (a *responsesContinuationAttempt) send(sendRequest func(responses.ResponseNewParams) error) error {
	err := sendRequest(a.request)
	if !a.continued || !isContinuationRefusal(err) {
		return err
	}
	a.chains.refuse()
	a.continued = false
	a.request = *a.params
	return sendRequest(a.request)
}

func isContinuationRefusal(err error) bool {
	apiErr, ok := errors.AsType[*openai.Error](err)
	return ok && apiErr.Code == previousResponseNotFoundCode
}

// NOTE: Only a completed response leaves a chain to continue from.
func (a *responsesContinuationAttempt) record(response responses.Response) {
	if a.chain == nil || response.Status != responses.ResponseStatusCompleted {
		return
	}
	chain := *a.chain
	chain.responseID = response.ID
	chain.output = assistantTurnOfOutput(response.Output)
	a.chains.add(chain, a.continued)
	a.chain = nil
}

// NOTE: The stream's last event is the final response once it has completed.
func (a *responsesContinuationAttempt) recordStreamed(stream *ssestream.Stream[responses.ResponseStreamEventUnion]) {
	if event := stream.Current(); event.Type == "response.completed" {
		a.record(event.AsResponseCompleted().Response)
	}
}

func (o responsesLanguageModel) createStoredResponse(ctx context.Context, params *responses.ResponseNewParams, capture *responseCapture, callOptions []option.RequestOption) (*responses.Response, error) {
	attempt, err := o.storedChains.beginAttempt(o.modelID, params)
	if err != nil {
		return nil, err
	}
	requestOptions := capture.requestOptions(o.headerFunc, callOptions)
	var response *responses.Response
	err = attempt.send(func(request responses.ResponseNewParams) (err error) {
		response, err = o.client.Responses.New(ctx, request, requestOptions...)
		return err
	})
	if err != nil {
		return nil, err
	}
	if response != nil {
		attempt.record(*response)
	}
	return response, nil
}

// NOTE: The returned release func records the response once the caller stops consuming the stream.
func (o responsesLanguageModel) streamStoredResponse(ctx context.Context, params *responses.ResponseNewParams, capture *responseCapture, callOptions []option.RequestOption) (*ssestream.Stream[responses.ResponseStreamEventUnion], func()) {
	attempt, err := o.storedChains.beginAttempt(o.modelID, params)
	if err != nil {
		return failedResponseStream(err), func() {}
	}
	requestOptions := capture.streamRequestOptions(o.headerFunc, callOptions)
	var stream *ssestream.Stream[responses.ResponseStreamEventUnion]
	// NOTE: The stream carries the error, so a refusal before the first event is seen here.
	_ = attempt.send(func(request responses.ResponseNewParams) error {
		if stream != nil {
			_ = stream.Close()
		}
		stream = o.client.Responses.NewStreaming(ctx, request, requestOptions...)
		return stream.Err()
	})
	return stream, func() {
		_ = stream.Close()
		attempt.recordStreamed(stream)
	}
}
