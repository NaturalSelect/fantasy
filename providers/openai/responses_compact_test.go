package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

const compactOutput = `[
	{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"},{"type":"input_image","image_url":"data:image/png;base64,YQ=="}]},
	{"type":"compaction","id":"cmp_1","encrypted_content":"opaque+/=","extra":{"version":42}}
]`

const compactResult = `{"object":"response.compaction","id":"resp_cmp_1","output":` + compactOutput + `,
	"usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":20},"output_tokens":8,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":108}}`

func compactModel(t *testing.T, model fantasy.LanguageModel) fantasy.CompactModel {
	t.Helper()
	cm, ok := model.(fantasy.CompactModel)
	require.True(t, ok)
	return cm
}

func TestResponsesCompactRequest(t *testing.T) {
	t.Parallel()

	requests := make(chan map[string]any, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/responses/compact" {
			http.NotFound(w, r)
			return
		}
		if r.UserAgent() != "compact-test" || r.Header.Get("X-Test") != "call" || r.Header.Get("Authorization") != "Bearer test-api-key" {
			t.Error("missing per-call or provider headers")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		requests <- body
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Test-Response", "captured")
		_, _ = w.Write([]byte(compactResult))
	}))
	defer server.Close()

	header := WithLanguageModelHeaderFunc(func(h http.Header, m *ProviderMetadata) {
		m.ExtraFields = map[string]json.RawMessage{"test": json.RawMessage(jsonText(h.Get("X-Test-Response")))}
	})
	p, err := New(WithUseResponsesAPI(), WithAPIKey("test-api-key"), WithBaseURL(server.URL+"/v1/"),
		WithHeaders(map[string]string{"X-Test": "provider"}), WithLanguageModelOptions(header))
	require.NoError(t, err)
	chat, err := p.LanguageModel(t.Context(), "chat-only")
	require.NoError(t, err)
	_, ok := chat.(fantasy.CompactModel)
	require.False(t, ok)
	model, err := p.LanguageModel(t.Context(), "gpt-5")
	require.NoError(t, err)
	call := fantasy.Call{
		Prompt: fantasy.Prompt{
			fantasy.NewSystemMessage("system"), userMessage("hello"),
			toolCallMessage("call_1", `{}`), toolResultMessage("call_1", "sunny"),
			assistantMessage("done"),
			{Role: fantasy.MessageRoleAssistant},
		},
		Tools: []fantasy.Tool{weatherTool()}, MaxOutputTokens: new(int64(100)), Temperature: new(0.5),
		Headers: map[string]string{"X-Test": "call"}, UserAgent: "compact-test",
		ProviderOptions: NewResponsesProviderOptions(&ResponsesProviderOptions{
			Instructions: new("keep details"), PromptCacheKey: new("cache"), ServiceTier: new(ServiceTierPriority),
			Store: new(false), ReasoningEffort: new(ReasoningEffortHigh),
		}),
	}
	result, err := compactModel(t, model).Compact(t.Context(), call)
	require.NoError(t, err)
	body := <-requests
	require.Len(t, body, 5)
	require.Equal(t, "gpt-5", body["model"])
	require.Equal(t, "keep details", body["instructions"])
	require.Equal(t, "cache", body["prompt_cache_key"])
	require.Equal(t, "priority", body["service_tier"])
	items := storedInputItems(t, body)
	require.Len(t, items, 5)
	require.Equal(t, "developer", items[0]["role"])
	require.Equal(t, "user", items[1]["role"])
	require.Equal(t, "function_call", items[2]["type"])
	require.Equal(t, "function_call_output", items[3]["type"])
	require.Equal(t, "assistant", items[4]["role"])
	require.Len(t, result.Warnings, 1)
	require.Equal(t, "resp_cmp_1", result.ID)
	require.Equal(t, fantasy.Usage{InputTokens: 80, CacheReadTokens: 20, OutputTokens: 8, ReasoningTokens: 3, TotalTokens: 108}, result.Usage)
	metadata, ok := result.ProviderMetadata[Name].(*ResponsesProviderMetadata)
	require.True(t, ok)
	require.Empty(t, metadata.ResponseID)
	require.JSONEq(t, `"captured"`, string(metadata.ExtraFields["test"]))
}

func TestResponsesCompactReplay(t *testing.T) {
	t.Parallel()
	for _, transport := range []string{"http", "stored", "websocket"} {
		t.Run(transport, func(t *testing.T) {
			t.Parallel()
			mux := http.NewServeMux()
			requests := make(chan map[string]any, 2)
			mux.HandleFunc("POST /responses/compact", func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					return
				}
				requests <- body
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(compactResult))
			})
			var recorded func() []map[string]any
			opts := []Option{WithUseResponsesAPI(), WithAPIKey("test")}
			if transport == "websocket" {
				opts = append(opts, WithResponsesWebSocket())
				socket := newFakeResponsesSocketServer(t, numberedReply("Hi"))
				mux.HandleFunc("GET /responses", socket.serve)
				recorded = func() []map[string]any {
					var bodies []map[string]any
					for _, frame := range socket.recordedFrames() {
						bodies = append(bodies, frame.body)
					}
					return bodies
				}
			} else {
				if transport == "stored" {
					opts = append(opts, WithResponsesStoredContinuation())
				}
				httpServer := &fakeStoredResponsesServer{reply: storedNumberedReply("Hi")}
				mux.HandleFunc("POST /responses", httpServer.serve)
				recorded = httpServer.recordedBodies
			}
			server := httptest.NewServer(mux)
			defer server.Close()
			provider, err := New(append(opts, WithBaseURL(server.URL))...)
			require.NoError(t, err)
			model, err := provider.LanguageModel(t.Context(), "gpt-5")
			require.NoError(t, err)
			cm := compactModel(t, model)
			previous := testCall(nil, &ResponsesProviderOptions{PreviousResponseID: new("resp_0")})
			result, err := cm.Compact(t.Context(), previous)
			require.NoError(t, err)
			require.Equal(t, map[string]any{"model": "gpt-5", "previous_response_id": "resp_0"}, <-requests)

			data := jsonText(result.Prompt)
			var prompt fantasy.Prompt
			require.NoError(t, json.Unmarshal([]byte(data), &prompt))
			require.Error(t, json.Unmarshal([]byte(strings.Replace(data, "opaque+/=", "", 1)), new(fantasy.Prompt)))
			previous.Prompt = prompt
			_, err = cm.Compact(t.Context(), previous)
			require.ErrorContains(t, err, previousResponseIDHistoryError)

			prompt = append(prompt, userMessage("next"))
			require.Equal(t, "Hi", generateText(t, model, prompt))
			streamFinish(t, model, fantasy.Call{Prompt: prompt})
			followUp := continuedPrompt(prompt, "Hi", "again")
			require.Equal(t, "Hi", generateText(t, model, followUp))
			bodies := recorded()
			require.Len(t, bodies, 3)
			for _, body := range bodies[:2] {
				require.NotContains(t, body, "previous_response_id")
				items := storedInputItems(t, body)
				require.Len(t, items, 3)
				require.JSONEq(t, compactOutput, jsonText(items[:2]))
				require.Contains(t, jsonText(items[2]), "next")
			}
			if transport != "http" {
				require.Contains(t, []string{"resp_1", "resp_2"}, bodies[2]["previous_response_id"])
				require.Len(t, storedInputItems(t, bodies[2]), 1)
			}
			_, err = cm.Compact(t.Context(), fantasy.Call{Prompt: followUp})
			require.NoError(t, err)
			body := <-requests
			require.NotContains(t, body, "previous_response_id")
			items := storedInputItems(t, body)
			require.Len(t, items, 5)
			require.JSONEq(t, compactOutput, jsonText(items[:2]))
		})
	}
}

func compactedTestPrompt(t *testing.T) fantasy.Prompt {
	t.Helper()
	var history responsesCompactedHistory
	require.NoError(t, json.Unmarshal([]byte(compactResult), &history))
	return fantasy.Prompt{{Role: fantasy.MessageRoleAssistant, ProviderOptions: fantasy.ProviderOptions{Name: &history}}}
}

func TestResponsesCompactReusedPrompt(t *testing.T) {
	t.Parallel()
	for _, options := range []string{"", `,"provider_options":null`, `,"provider_options":{}`} {
		prompt := compactedTestPrompt(t)
		data := `[{"role":"assistant","content":` + jsonText(assistantMessage("new").Content) + options + `}]`
		require.NoError(t, json.Unmarshal([]byte(data), &prompt))
		input, warnings := toResponsesPrompt(prompt, "system", false)
		require.Empty(t, warnings)
		require.Len(t, input, 1)
		require.Equal(t, "new", input[0].OfMessage.Content.OfString.Value)
	}
}

func TestResponsesCompactAgentSystemOverride(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ name, initial, override string }{
		{"insert", "", "step"}, {"replace", "initial", "step"}, {"remove", "initial", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			server := newFakeStoredResponsesServer(t, storedNumberedReply("Hi"))
			model := newStoredResponsesModel(t, server.server.URL)
			agent := fantasy.NewAgent(model, fantasy.WithSystemPrompt(tc.initial))
			prompt := compactedTestPrompt(t)
			prepare := func(ctx context.Context, _ fantasy.PrepareStepFunctionOptions) (context.Context, fantasy.PrepareStepResult, error) {
				return ctx, fantasy.PrepareStepResult{System: &tc.override}, nil
			}
			_, err := agent.Generate(t.Context(), fantasy.AgentCall{Prompt: "next", Messages: prompt, PrepareStep: prepare})
			require.NoError(t, err)
			_, err = agent.Stream(t.Context(), fantasy.AgentStreamCall{Prompt: "next", Messages: prompt, PrepareStep: prepare})
			require.NoError(t, err)
			bodies := server.recordedBodies()
			require.Len(t, bodies, 2)
			for _, body := range bodies {
				items := storedInputItems(t, body)
				if tc.override != "" {
					require.Len(t, items, 4)
					require.Equal(t, "system", items[0]["role"])
					require.Equal(t, tc.override, items[0]["content"])
					items = items[1:]
				}
				require.Len(t, items, 3)
				require.JSONEq(t, compactOutput, jsonText(items[:2]))
				require.Contains(t, jsonText(items[2]), "next")
			}
		})
	}
}

func TestResponsesCompactStoredReasoning(t *testing.T) {
	t.Parallel()
	model := testResponsesLM()
	model.storedChains = newResponsesStoredChains()
	reasoning := fantasy.ReasoningPart{ProviderOptions: fantasy.ProviderOptions{Name: &ResponsesReasoningMetadata{
		ItemID: "rs_1", Finalized: true, EncryptedContent: new("encrypted"),
	}}}
	prompt := fantasy.Prompt{{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{
		reasoning, reasoning, fantasy.ToolCallPart{ProviderExecuted: true, ToolCallID: "ws_1"},
	}}}
	for _, store := range []*bool{nil, new(true), new(false)} {
		call := testCall(prompt, &ResponsesProviderOptions{Store: store})
		params, warnings, err := model.compactParams(call)
		require.NoError(t, err)
		require.Empty(t, warnings)
		items := params.Input.OfResponseInputItemArray
		if store != nil && !*store {
			require.Len(t, items, 1)
		} else {
			require.Len(t, items, 2)
			require.NotNil(t, items[1].OfItemReference)
			require.Equal(t, "ws_1", items[1].OfItemReference.ID)
		}
		require.NotNil(t, items[0].OfReasoning)
		require.Equal(t, "encrypted", items[0].OfReasoning.EncryptedContent.Value)
	}
	params, _, err := model.prepareParams(fantasy.Call{Prompt: prompt})
	require.NoError(t, err)
	require.Len(t, params.Input.OfInputItemList, 1)
	require.NotNil(t, params.Input.OfInputItemList[0].OfItemReference)
}

func TestResponsesCompactDoesNotContinueOldPrefix(t *testing.T) {
	t.Parallel()
	server := newFakeStoredResponsesServer(t, storedNumberedReply(""))
	model := newStoredResponsesModel(t, server.server.URL)
	generateText(t, model, fantasy.Prompt{userMessage("hello")})
	first := storedInputItems(t, server.recordedBodies()[0])[0]
	history := &responsesCompactedHistory{Output: []json.RawMessage{
		json.RawMessage(jsonText(first)), json.RawMessage(`{"type":"compaction","encrypted_content":"opaque"}`),
	}}
	generateText(t, model, fantasy.Prompt{
		{Role: fantasy.MessageRoleAssistant, ProviderOptions: fantasy.ProviderOptions{Name: history}}, userMessage("next"),
	})
	body := server.recordedBodies()[1]
	require.NotContains(t, body, "previous_response_id")
	require.Len(t, storedInputItems(t, body), 3)
}

func TestResponsesCompactRetainedItems(t *testing.T) {
	t.Parallel()
	const output = `[{"role":"user","content":"hello"},{"type":"future_item","extra":1},{"type":"compaction","encrypted_content":"valid"}]`
	var history responsesCompactedHistory
	require.NoError(t, json.Unmarshal([]byte(`{"output":`+output+`}`), &history))
	require.JSONEq(t, output, jsonText(history.Output))
}

func TestResponsesCompactErrors(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ output, wantErr string }{
		{`[]`, "missing compaction item"},
		{`[{"type":"message"}]`, "missing compaction item"},
		{`[{"type":"compaction"}]`, "missing encrypted_content"},
		{`[null,{"type":"compaction","encrypted_content":"valid"}]`, "invalid compacted output item 0"},
		{`[{"type":"compaction","encrypted_content":"valid"},42]`, "invalid compacted output item 1"},
		{`[{}, {"type":"compaction","encrypted_content":"valid"}]`, "invalid compacted output item 0"},
	} {
		body := []byte(`{"output":` + tc.output + `}`)
		require.ErrorContains(t, json.Unmarshal(body, new(responsesCompactedHistory)), tc.wantErr)
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(body)
		}))
		cm := compactModel(t, newStoredResponsesModel(t, server.URL))
		result, err := cm.Compact(t.Context(), fantasy.Call{Prompt: testPrompt})
		server.Close()
		require.ErrorContains(t, err, tc.wantErr)
		require.Nil(t, result)
	}
	server := newFakeStoredResponsesServer(t, storedRepliesInOrder(storedReply{status: http.StatusNotFound}))
	cm := compactModel(t, newStoredResponsesModel(t, server.server.URL))
	_, err := cm.Compact(t.Context(), fantasy.Call{})
	require.ErrorContains(t, err, "requires input")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = cm.Compact(ctx, fantasy.Call{Prompt: testPrompt})
	require.ErrorIs(t, err, context.Canceled)
	require.Empty(t, server.recordedBodies())
	_, err = cm.Compact(t.Context(), fantasy.Call{Prompt: testPrompt})
	var providerErr *fantasy.ProviderError
	require.ErrorAs(t, err, &providerErr)
	require.Equal(t, http.StatusNotFound, providerErr.StatusCode)
	require.Len(t, server.recordedBodies(), 1)
}
