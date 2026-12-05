package anthropic

import (
	"encoding/json"
	"fmt"
	"slices"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/internal/streamactivity"
	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
)

// NOTE: The SDK no longer models these settings, so they travel as raw body fields.
type samplingParams struct {
	temperature *float64
	topP        *float64
	topK        *int64
}

func samplingParamsOf(call fantasy.Call) samplingParams {
	return samplingParams{temperature: call.Temperature, topP: call.TopP, topK: call.TopK}
}

func (s samplingParams) requestOptions() []option.RequestOption {
	var opts []option.RequestOption
	if s.temperature != nil {
		opts = append(opts, option.WithJSONSet("temperature", *s.temperature))
	}
	if s.topP != nil {
		opts = append(opts, option.WithJSONSet("top_p", *s.topP))
	}
	if s.topK != nil {
		opts = append(opts, option.WithJSONSet("top_k", *s.topK))
	}
	return opts
}

func (s samplingParams) unsupportedWarnings(reason string) []fantasy.CallWarning {
	var warnings []fantasy.CallWarning
	for _, setting := range []struct {
		name string
		set  bool
	}{
		{"temperature", s.temperature != nil},
		{"TopP", s.topP != nil},
		{"TopK", s.topK != nil},
	} {
		if !setting.set {
			continue
		}
		warnings = append(warnings, fantasy.CallWarning{
			Type:    fantasy.CallWarningTypeUnsupportedSetting,
			Setting: setting.name,
			Details: fmt.Sprintf("%s is not supported %s", setting.name, reason),
		})
	}
	return warnings
}

type messagesRequest struct {
	params   anthropic.BetaMessageNewParams
	rawTools []json.RawMessage
	sampling samplingParams
	// NOTE: Top-level fields such as cache_control can only be set here, so a thread has to compare them.
	extraBody map[string]any
}

func (r messagesRequest) withThreadBeta() messagesRequest {
	r.params.Betas = slices.Concat(r.params.Betas, []anthropic.AnthropicBeta{anthropic.AnthropicBetaMessageThreads2026_08_12})
	return r
}

func (r messagesRequest) creatingThread() messagesRequest {
	r = r.withThreadBeta()
	create := anthropic.NewBetaThreadCreateParams()
	r.params.Thread = anthropic.BetaMessageThreadParamUnion{OfCreate: &create}
	return r
}

func (r messagesRequest) continuingThread(replyID string, added []anthropic.BetaMessageParam) messagesRequest {
	r = r.withThreadBeta()
	r.params.Thread = anthropic.BetaMessageThreadParamOfContinue(replyID)
	// NOTE: The server keeps the system prompt and tools of the thread, and rejects a continue request that sends them.
	r.params.System = nil
	r.rawTools = nil
	r.params.Messages = added
	return r
}

func (r messagesRequest) options(call fantasy.Call) []option.RequestOption {
	reqOpts := callUARequestOptions(call)
	reqOpts = append(reqOpts, callHeadersRequestOptions(call)...)
	if len(r.rawTools) > 0 {
		// NOTE: Tools are raw JSON because the SDK does not model every beta tool type, such as computer use.
		reqOpts = append(reqOpts, option.WithJSONSet("tools", r.rawTools))
	}
	reqOpts = append(reqOpts, r.sampling.requestOptions()...)
	for k, v := range r.extraBody {
		reqOpts = append(reqOpts, option.WithJSONSet(k, v))
	}
	if len(r.params.Betas) > 0 {
		// NOTE: Beta requests have always carried this query, so keep sending it next to the beta header.
		reqOpts = append(reqOpts, option.WithQuery("beta", "true"))
	}
	return reqOpts
}

func (r messagesRequest) streamOptions(call fantasy.Call) []option.RequestOption {
	return append(r.options(call), option.WithMiddleware(streamactivity.Middleware))
}
