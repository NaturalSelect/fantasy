package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go/packages/param"
	"github.com/charmbracelet/openai-go/responses"
)

var _ fantasy.CompactModel = responsesLanguageModel{}

// NOTE: Replay the entire output verbatim, including retained user inputs and fields unknown to the SDK.
type responsesCompactedHistory struct {
	Output []json.RawMessage `json:"output"`
}

func (*responsesCompactedHistory) Options() {}

func (h responsesCompactedHistory) MarshalJSON() ([]byte, error) {
	type plain responsesCompactedHistory
	return fantasy.MarshalProviderType(typeResponsesCompactedHistory, plain(h))
}

func (h *responsesCompactedHistory) UnmarshalJSON(data []byte) error {
	type plain responsesCompactedHistory
	var decoded plain
	if err := fantasy.UnmarshalProviderType(data, &decoded); err != nil {
		return err
	}
	history := responsesCompactedHistory(decoded)
	if err := history.validate(); err != nil {
		return err
	}
	*h = history
	return nil
}

func (h responsesCompactedHistory) validate() error {
	found := false
	for i, raw := range h.Output {
		var item struct {
			Type             string `json:"type"`
			Role             string `json:"role"`
			EncryptedContent string `json:"encrypted_content"`
		}
		if err := json.Unmarshal(raw, &item); err != nil {
			return fmt.Errorf("invalid compacted output item %d: %w", i, err)
		}
		// NOTE: Retained input messages may omit the type discriminator.
		if item.Type == "" && item.Role == "" {
			return fmt.Errorf("invalid compacted output item %d: missing type or role", i)
		}
		if item.Type != "compaction" {
			continue
		}
		if item.EncryptedContent == "" {
			return errors.New("compaction item missing encrypted_content")
		}
		found = true
	}
	if !found {
		return errors.New("compacted history missing compaction item")
	}
	return nil
}

func (o responsesLanguageModel) compactParams(call fantasy.Call) (responses.ResponseCompactParams, []fantasy.CallWarning, error) {
	params := responses.ResponseCompactParams{Model: responses.ResponseCompactParamsModel(o.modelID)}
	opts, _ := call.ProviderOptions[Name].(*ResponsesProviderOptions)
	previousID, err := previousResponseID(call.Prompt, opts)
	if err != nil {
		return params, nil, err
	}
	params.PreviousResponseID = previousID
	config := getResponsesModelConfig(o.modelID)
	// NOTE: Standalone compaction does not implicitly continue a stored response.
	replay := responsesReplay{referenceStoredTools: o.storeEnabled(opts), inlineReasoning: true}
	input, warnings := replay.convertPrompt(call.Prompt, config.systemMessageMode)
	if len(input) == 0 && !previousID.Valid() {
		return params, warnings, errors.New("compaction requires input or previous_response_id")
	}
	params.Input.OfResponseInputItemArray = input
	if opts != nil {
		if opts.Instructions != nil {
			params.Instructions = param.NewOpt(*opts.Instructions)
		}
		if opts.PromptCacheKey != nil {
			params.PromptCacheKey = param.NewOpt(*opts.PromptCacheKey)
		}
		if opts.ServiceTier != nil {
			params.ServiceTier = responses.ResponseCompactParamsServiceTier(*opts.ServiceTier)
		}
	}
	return params, warnings, nil
}

func (o responsesLanguageModel) Compact(ctx context.Context, call fantasy.Call) (*fantasy.CompactResponse, error) {
	params, warnings, err := o.compactParams(call)
	if err != nil {
		return nil, err
	}
	var capture responseCapture
	opts := append(callUARequestOptions(call), callHeadersRequestOptions(call)...)
	response, err := o.client.Responses.Compact(ctx, params, capture.requestOptions(o.headerFunc, opts)...)
	if err != nil {
		return nil, toProviderErr(err)
	}
	if response == nil {
		return nil, &fantasy.Error{Title: "no response", Message: "provider returned nil compaction response"}
	}
	// NOTE: The SDK's typed output can omit the entire list when one item fails to decode.
	var history responsesCompactedHistory
	if err := json.Unmarshal([]byte(response.RawJSON()), &history); err != nil {
		return nil, err
	}
	var metadata fantasy.ProviderMetadata
	o.applyHeaders(capture.header(), &metadata)
	return &fantasy.CompactResponse{
		ID: response.ID,
		Prompt: fantasy.Prompt{{
			Role:            fantasy.MessageRoleAssistant,
			ProviderOptions: fantasy.ProviderOptions{Name: &history},
		}},
		Usage:            responsesUsage(response.Usage),
		Warnings:         warnings,
		ProviderMetadata: metadata,
	}, nil
}
