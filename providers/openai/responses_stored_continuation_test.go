package openai

import (
	"encoding/json"
	"errors"
	"net/http"
	"testing"

	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/packages/param"
	"github.com/charmbracelet/openai-go/responses"
	"github.com/stretchr/testify/require"
)

const storedTestModel = "gpt-4.1"

func storedUser(text string) responses.ResponseInputItemUnionParam {
	return responses.ResponseInputItemParamOfMessage(text, responses.EasyInputMessageRoleUser)
}

func storedAssistant(text string) responses.ResponseInputItemUnionParam {
	return responses.ResponseInputItemParamOfMessage(text, responses.EasyInputMessageRoleAssistant)
}

func storedParams(items ...responses.ResponseInputItemUnionParam) *responses.ResponseNewParams {
	return &responses.ResponseNewParams{
		Model:        storedTestModel,
		Store:        param.NewOpt(true),
		Instructions: param.NewOpt("be brief"),
		Input:        responses.ResponseNewParamsInputUnion{OfInputItemList: items},
	}
}

func storedResponse(t *testing.T, responseID, status, text string) responses.Response {
	t.Helper()
	message := map[string]any{
		"type": "message", "id": "msg_" + responseID, "role": "assistant", "status": "completed",
		"content": []any{map[string]any{"type": "output_text", "text": text, "annotations": []any{}}},
	}
	var response responses.Response
	require.NoError(t, json.Unmarshal([]byte(jsonText(socketResponseStatus(responseID, status, []any{message}))), &response))
	return response
}

func refusalError(t *testing.T) error {
	t.Helper()
	request, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://example.test/responses", http.NoBody)
	require.NoError(t, err)
	return &openai.Error{
		Code:       previousResponseNotFoundCode,
		StatusCode: http.StatusBadRequest,
		Request:    request,
		Response:   &http.Response{StatusCode: http.StatusBadRequest, Body: http.NoBody},
	}
}

// scriptedSend records every request and fails with the scripted errors in order.
type scriptedSend struct {
	errs []error
	sent []responses.ResponseNewParams
}

func (s *scriptedSend) send(request responses.ResponseNewParams) error {
	i := len(s.sent)
	s.sent = append(s.sent, request)
	if i < len(s.errs) {
		return s.errs[i]
	}
	return nil
}

func beginStored(t *testing.T, chains *responsesStoredChains, params *responses.ResponseNewParams) *responsesContinuationAttempt {
	t.Helper()
	attempt, err := chains.beginAttempt(storedTestModel, params)
	require.NoError(t, err)
	return attempt
}

// completeStoredCall runs one call to a completed response and returns the request it sent.
func completeStoredCall(t *testing.T, chains *responsesStoredChains, params *responses.ResponseNewParams, responseID, text string) responses.ResponseNewParams {
	t.Helper()
	attempt := beginStored(t, chains, params)
	send := &scriptedSend{}
	require.NoError(t, attempt.send(send.send))
	require.Len(t, send.sent, 1)
	attempt.record(storedResponse(t, responseID, "completed", text))
	return send.sent[0]
}

func TestResponsesStoredChainsContinueConversation(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	first := completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")
	require.False(t, first.PreviousResponseID.Valid())
	require.Len(t, first.Input.OfInputItemList, 1)

	second := completeStoredCall(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")), "resp_2", "Sure")
	require.Equal(t, "resp_1", second.PreviousResponseID.Value)
	require.Len(t, second.Input.OfInputItemList, 1)
	require.Equal(t, "more", second.Input.OfInputItemList[0].OfMessage.Content.OfString.Value)
	require.True(t, second.Store.Value)
	require.Equal(t, storedTestModel, second.Model)
	require.Equal(t, "be brief", second.Instructions.Value)

	third := completeStoredCall(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more"), storedAssistant("Sure"), storedUser("again")), "resp_3", "Ok")
	require.Equal(t, "resp_2", third.PreviousResponseID.Value)
	require.Len(t, third.Input.OfInputItemList, 1)
}

func TestResponsesStoredChainsSendInFullWhenHistoryChanged(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")

	for name, items := range map[string][]responses.ResponseInputItemUnionParam{
		"edited earlier message": {storedUser("Hallo"), storedAssistant("Hi"), storedUser("more")},
		"edited assistant reply": {storedUser("Hello"), storedAssistant("Hey"), storedUser("more")},
		"nothing new":            {storedUser("Hello"), storedAssistant("Hi")},
	} {
		attempt := beginStored(t, chains, storedParams(items...))
		require.False(t, attempt.continued, name)
		require.False(t, attempt.request.PreviousResponseID.Valid(), name)
		require.Len(t, attempt.request.Input.OfInputItemList, len(items), name)
	}

	attempt, err := chains.beginAttempt("gpt-4o", storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")))
	require.NoError(t, err)
	require.False(t, attempt.continued, "other model")
}

func TestResponsesStoredChainsTakeEachChainOnce(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")
	extended := []responses.ResponseInputItemUnionParam{storedUser("Hello"), storedAssistant("Hi"), storedUser("more")}

	first := beginStored(t, chains, storedParams(extended...))
	second := beginStored(t, chains, storedParams(extended...))
	require.True(t, first.continued)
	require.False(t, second.continued)
	require.Len(t, second.request.Input.OfInputItemList, 3)
}

func TestResponsesStoredChainsPreferLongestChain(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	// NOTE: Both calls begin before either completes, so neither finds a chain to continue.
	short := beginStored(t, chains, storedParams(storedUser("Hello")))
	long := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")))
	short.record(storedResponse(t, "resp_short", "completed", "Hi"))
	long.record(storedResponse(t, "resp_long", "completed", "Done"))

	attempt := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more"), storedAssistant("Done"), storedUser("again")))
	require.True(t, attempt.continued)
	require.Equal(t, "resp_long", attempt.request.PreviousResponseID.Value)
	require.Len(t, attempt.request.Input.OfInputItemList, 1)
}

func TestResponsesStoredChainsEvictOldest(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	chains.maxChains = 2
	for i, name := range []string{"a", "b", "c"} {
		completeStoredCall(t, chains, storedParams(storedUser(name)), "resp_"+name, "Hi")
		require.LessOrEqual(t, len(chains.chains), 2, i)
	}

	evicted := beginStored(t, chains, storedParams(storedUser("a"), storedAssistant("Hi"), storedUser("more")))
	require.False(t, evicted.continued)
	kept := beginStored(t, chains, storedParams(storedUser("c"), storedAssistant("Hi"), storedUser("more")))
	require.True(t, kept.continued)
}

func TestResponsesStoredAttemptResendsInFullWhenRefused(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")

	attempt := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")))
	send := &scriptedSend{errs: []error{refusalError(t)}}
	require.NoError(t, attempt.send(send.send))
	require.Len(t, send.sent, 2)
	require.Equal(t, "resp_1", send.sent[0].PreviousResponseID.Value)
	require.False(t, send.sent[1].PreviousResponseID.Valid())
	require.Len(t, send.sent[1].Input.OfInputItemList, 3)
	require.Equal(t, 1, chains.refusals)

	attempt.record(storedResponse(t, "resp_2", "completed", "Sure"))
	require.Equal(t, 1, chains.refusals, "a full call proves nothing about continuation")
	next := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more"), storedAssistant("Sure"), storedUser("again")))
	require.Equal(t, "resp_2", next.request.PreviousResponseID.Value)
}

func TestResponsesStoredAttemptPassesOtherErrorsThrough(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")

	boom := errors.New("boom")
	attempt := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")))
	send := &scriptedSend{errs: []error{boom}}
	require.ErrorIs(t, attempt.send(send.send), boom)
	require.Len(t, send.sent, 1)
	require.Zero(t, chains.refusals)

	retry := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")))
	require.False(t, retry.continued, "the failed call took its chain with it")
}

func TestResponsesStoredAttemptDoesNotRetryAFullRequest(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	attempt := beginStored(t, chains, storedParams(storedUser("Hello")))
	refusal := refusalError(t)
	send := &scriptedSend{errs: []error{refusal}}
	require.Equal(t, refusal, attempt.send(send.send))
	require.Len(t, send.sent, 1)
	require.Zero(t, chains.refusals)
}

func TestResponsesStoredChainsStopAfterRepeatedRefusals(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	chains.maxRefusals = 2
	history := []responses.ResponseInputItemUnionParam{storedUser("Hello")}
	completeStoredCall(t, chains, storedParams(history...), "resp_0", "Hi")

	for i, id := range []string{"resp_1", "resp_2"} {
		history = append(history, storedAssistant("Hi"), storedUser("more"))
		attempt := beginStored(t, chains, storedParams(history...))
		require.True(t, attempt.continued, i)
		require.NoError(t, attempt.send((&scriptedSend{errs: []error{refusalError(t)}}).send))
		attempt.record(storedResponse(t, id, "completed", "Hi"))
	}

	known := len(chains.chains)
	history = append(history, storedAssistant("Hi"), storedUser("more"))
	attempt := beginStored(t, chains, storedParams(history...))
	require.False(t, attempt.continued)
	require.Len(t, attempt.request.Input.OfInputItemList, len(history))
	attempt.record(storedResponse(t, "resp_3", "completed", "Hi"))
	require.Len(t, chains.chains, known, "a stopped provider records nothing")
}

func TestResponsesStoredChainsResetRefusalsOnSuccess(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")
	refused := beginStored(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more")))
	require.NoError(t, refused.send((&scriptedSend{errs: []error{refusalError(t)}}).send))
	refused.record(storedResponse(t, "resp_2", "completed", "Sure"))
	require.Equal(t, 1, chains.refusals)

	completeStoredCall(t, chains, storedParams(storedUser("Hello"), storedAssistant("Hi"), storedUser("more"), storedAssistant("Sure"), storedUser("again")), "resp_3", "Ok")
	require.Zero(t, chains.refusals)
}

func TestResponsesStoredChainsLeaveOtherCallsAlone(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	completeStoredCall(t, chains, storedParams(storedUser("Hello")), "resp_1", "Hi")
	extended := []responses.ResponseInputItemUnionParam{storedUser("Hello"), storedAssistant("Hi"), storedUser("more")}

	unstored := storedParams(extended...)
	unstored.Store = param.NewOpt(false)
	managed := storedParams(storedUser("more"))
	managed.PreviousResponseID = param.NewOpt("resp_mine")
	for name, params := range map[string]*responses.ResponseNewParams{"store off": unstored, "caller managed": managed} {
		before := len(chains.chains)
		attempt := beginStored(t, chains, params)
		send := &scriptedSend{}
		require.NoError(t, attempt.send(send.send))
		require.Equal(t, *params, send.sent[0], name)
		attempt.record(storedResponse(t, "resp_x", "completed", "Hi"))
		require.Len(t, chains.chains, before, name)
	}
}

func TestResponsesStoredChainsRecordOnlyCompletedResponses(t *testing.T) {
	t.Parallel()

	chains := newResponsesStoredChains()
	for _, status := range []string{"incomplete", "failed", "cancelled"} {
		beginStored(t, chains, storedParams(storedUser("Hello"))).record(storedResponse(t, "resp_1", status, "Hi"))
		require.Empty(t, chains.chains, status)
	}

	attempt := beginStored(t, chains, storedParams(storedUser("Hello")))
	attempt.record(storedResponse(t, "resp_1", "completed", "Hi"))
	attempt.record(storedResponse(t, "resp_2", "completed", "Hi"))
	require.Len(t, chains.chains, 1)
	require.Equal(t, "resp_1", chains.chains[0].responseID)
}
