package openai

import (
	"crypto/sha256"
	"encoding/json"
	"slices"
	"strings"

	"github.com/charmbracelet/openai-go/responses"
)

const previousResponseNotFoundCode = "previous_response_not_found"

type inputItemDigest = [sha256.Size]byte

func digestInput(input responses.ResponseInputParam) ([]inputItemDigest, error) {
	digests := make([]inputItemDigest, len(input))
	for i, item := range input {
		data, err := json.Marshal(item)
		if err != nil {
			return nil, err
		}
		digests[i] = sha256.Sum256(data)
	}
	return digests, nil
}

// NOTE: The server keeps the finished response, so a follow-up sends only what is new.
type responsesChain struct {
	model        string
	responseID   string
	inputDigests []inputItemDigest
	output       assistantTurn
}

// NOTE: Returns only the items the server lacks, or false when input does not extend the chain.
func (c responsesChain) continuedBy(model string, input responses.ResponseInputParam, digests []inputItemDigest) (responses.ResponseInputParam, bool) {
	known := len(c.inputDigests)
	if c.responseID == "" || c.model != model || len(digests) <= known || !slices.Equal(digests[:known], c.inputDigests) {
		return nil, false
	}
	replayed, added := replayedAssistantTurn(input[known:])
	if len(added) == 0 || !replayed.equal(c.output) {
		return nil, false
	}
	// NOTE: Opaque compacted items replace the old history even when the retained user messages match.
	for i := range added {
		if _, opaque := added[i].Overrides(); opaque {
			return nil, false
		}
	}
	return added, true
}

// NOTE: Only text and function calls are compared, since a replayed history carries nothing else.
type assistantTurn struct {
	text  string
	calls []assistantFunctionCall
}

type assistantFunctionCall struct {
	callID    string
	name      string
	arguments string
}

func (t assistantTurn) equal(other assistantTurn) bool {
	return t.text == other.text && slices.Equal(t.calls, other.calls)
}

func assistantTurnOfOutput(output []responses.ResponseOutputItemUnion) assistantTurn {
	var turn assistantTurn
	var text strings.Builder
	for _, item := range output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				if part.Type == "output_text" {
					text.WriteString(part.Text)
				}
			}
		case "function_call":
			turn.calls = append(turn.calls, assistantFunctionCall{callID: item.CallID, name: item.Name, arguments: item.Arguments.OfString})
		}
	}
	turn.text = text.String()
	return turn
}

// NOTE: Returns the leading assistant items as a turn, plus the items after them.
func replayedAssistantTurn(items responses.ResponseInputParam) (assistantTurn, responses.ResponseInputParam) {
	var turn assistantTurn
	var text strings.Builder
	for i, item := range items {
		switch {
		case item.OfMessage != nil && item.OfMessage.Role == responses.EasyInputMessageRoleAssistant:
			text.WriteString(item.OfMessage.Content.OfString.Value)
		case item.OfFunctionCall != nil:
			call := item.OfFunctionCall
			turn.calls = append(turn.calls, assistantFunctionCall{callID: call.CallID, name: call.Name, arguments: call.Arguments})
		case item.OfReasoning != nil, item.OfItemReference != nil:
		default:
			turn.text = text.String()
			return turn, items[i:]
		}
	}
	turn.text = text.String()
	return turn, nil
}
