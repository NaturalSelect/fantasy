// Package openai provides an implementation of the fantasy AI SDK for OpenAI's language models.
package openai

import (
	"cmp"
	"context"
	"maps"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/internal/httpheaders"
	"charm.land/fantasy/providers/internal/requestcompress"
	"github.com/charmbracelet/openai-go"
	"github.com/charmbracelet/openai-go/option"
)

const (
	// Name is the name of the OpenAI provider.
	Name = "openai"
	// DefaultURL is the default URL for the OpenAI API.
	DefaultURL = "https://api.openai.com/v1"
)

type provider struct {
	options options
	// NOTE: Nil unless WithResponsesWebSocket is set.
	responsesSockets *responsesSocketPool
	// NOTE: Nil unless WithResponsesStoredContinuation is set.
	responsesStoredChains *responsesStoredChains
}

type options struct {
	baseURL                     string
	apiKey                      string
	organization                string
	project                     string
	name                        string
	useResponsesAPI             bool
	responsesWebSocket          bool
	responsesStoredContinuation bool
	responsesAPIFunc            func(modelID string) bool
	headers                     map[string]string
	userAgent                   string
	client                      option.HTTPClient
	requestCompression          requestcompress.Settings
	requestCompressor           *requestcompress.Compressor
	sdkOptions                  []option.RequestOption
	objectMode                  fantasy.ObjectMode
	languageModelOptions        []LanguageModelOption
}

// Option defines a function that configures OpenAI provider options.
type Option = func(*options)

// New creates a new OpenAI provider with the given options.
func New(opts ...Option) (fantasy.Provider, error) {
	providerOptions := options{
		headers:              map[string]string{},
		languageModelOptions: make([]LanguageModelOption, 0),
	}
	for _, o := range opts {
		o(&providerOptions)
	}

	providerOptions.baseURL = cmp.Or(providerOptions.baseURL, DefaultURL)
	providerOptions.name = cmp.Or(providerOptions.name, Name)

	if providerOptions.organization != "" {
		providerOptions.headers["OpenAi-Organization"] = providerOptions.organization
	}
	if providerOptions.project != "" {
		providerOptions.headers["OpenAi-Project"] = providerOptions.project
	}

	compressor, err := providerOptions.requestCompression.Build()
	if err != nil {
		return nil, err
	}
	// One compressor for the whole provider: every model built from it shares
	// what the server accepted rather than re-learning it.
	providerOptions.requestCompressor = compressor

	if providerOptions.responsesWebSocket && providerOptions.responsesStoredContinuation {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "WithResponsesWebSocket and WithResponsesStoredContinuation cannot be combined"}
	}

	p := &provider{options: providerOptions}
	if providerOptions.responsesWebSocket {
		p.responsesSockets = newResponsesSocketPool()
	}
	if providerOptions.responsesStoredContinuation {
		p.responsesStoredChains = newResponsesStoredChains()
	}
	return p, nil
}

// WithBaseURL sets the base URL for the OpenAI provider.
func WithBaseURL(baseURL string) Option {
	return func(o *options) {
		o.baseURL = baseURL
	}
}

// WithAPIKey sets the API key for the OpenAI provider.
func WithAPIKey(apiKey string) Option {
	return func(o *options) {
		o.apiKey = apiKey
	}
}

// WithOrganization sets the organization for the OpenAI provider.
func WithOrganization(organization string) Option {
	return func(o *options) {
		o.organization = organization
	}
}

// WithProject sets the project for the OpenAI provider.
func WithProject(project string) Option {
	return func(o *options) {
		o.project = project
	}
}

// WithName sets the name for the OpenAI provider.
func WithName(name string) Option {
	return func(o *options) {
		o.name = name
	}
}

// WithHeaders sets the headers for the OpenAI provider.
func WithHeaders(headers map[string]string) Option {
	return func(o *options) {
		maps.Copy(o.headers, headers)
	}
}

// WithHTTPClient sets the HTTP client for the OpenAI provider.
func WithHTTPClient(client option.HTTPClient) Option {
	return func(o *options) {
		o.client = client
	}
}

// WithSDKOptions sets the SDK options for the OpenAI provider.
func WithSDKOptions(opts ...option.RequestOption) Option {
	return func(o *options) {
		o.sdkOptions = append(o.sdkOptions, opts...)
	}
}

// WithLanguageModelOptions sets the language model options for the OpenAI provider.
func WithLanguageModelOptions(opts ...LanguageModelOption) Option {
	return func(o *options) {
		o.languageModelOptions = append(o.languageModelOptions, opts...)
	}
}

// WithUseResponsesAPI configures the provider to use the responses API for models that support it.
func WithUseResponsesAPI() Option {
	return func(o *options) {
		o.useResponsesAPI = true
	}
}

// NOTE: WithResponsesWebSocket uses WebSocket for generation without fallback. Explicit compaction is HTTP-only.
func WithResponsesWebSocket() Option {
	return func(o *options) {
		o.responsesWebSocket = true
	}
}

// WithResponsesStoredContinuation stores Responses API calls on the server and sends follow-ups as new input only, which needs a server that honors previous_response_id.
func WithResponsesStoredContinuation() Option {
	return func(o *options) {
		o.responsesStoredContinuation = true
	}
}

// WithResponsesAPIFunc sets a custom filter for which models use the Responses API.
// When set, this function is called instead of the default IsResponsesModel().
func WithResponsesAPIFunc(fn func(modelID string) bool) Option {
	return func(o *options) {
		o.responsesAPIFunc = fn
	}
}

// WithUserAgent sets an explicit User-Agent header, overriding the default and any
// value set via WithHeaders.
func WithUserAgent(ua string) Option {
	return func(o *options) {
		o.userAgent = ua
	}
}

// WithObjectMode sets the object generation mode.
func WithObjectMode(om fantasy.ObjectMode) Option {
	return func(o *options) {
		// not supported
		if om == fantasy.ObjectModeJSON {
			om = fantasy.ObjectModeAuto
		}
		o.objectMode = om
	}
}

func (o *provider) newClient() openai.Client {
	openaiClientOptions := make([]option.RequestOption, 0, 5+len(o.options.headers)+len(o.options.sdkOptions))
	openaiClientOptions = append(openaiClientOptions, option.WithMaxRetries(0))

	if o.options.apiKey != "" {
		openaiClientOptions = append(openaiClientOptions, option.WithAPIKey(o.options.apiKey))
	}
	if o.options.baseURL != "" {
		openaiClientOptions = append(openaiClientOptions, option.WithBaseURL(o.options.baseURL))
	}

	defaultUA := httpheaders.DefaultUserAgent(fantasy.Version)
	resolved := httpheaders.ResolveHeaders(o.options.headers, o.options.userAgent, defaultUA)
	for key, value := range resolved {
		openaiClientOptions = append(openaiClientOptions, option.WithHeader(key, value))
	}

	httpClient := o.options.client
	if o.options.requestCompressor != nil {
		httpClient = o.options.requestCompressor.WrapDoer(httpClient)
	}
	if httpClient != nil {
		openaiClientOptions = append(openaiClientOptions, option.WithHTTPClient(httpClient))
	}

	openaiClientOptions = append(openaiClientOptions, o.options.sdkOptions...)

	return openai.NewClient(openaiClientOptions...)
}

// LanguageModel implements fantasy.Provider.
func (o *provider) LanguageModel(_ context.Context, modelID string) (fantasy.LanguageModel, error) {
	client := o.newClient()

	if o.options.useResponsesAPI && o.isResponsesModel(modelID) {
		// Not supported for responses API
		objectMode := o.options.objectMode
		if objectMode == fantasy.ObjectModeJSON {
			objectMode = fantasy.ObjectModeAuto
		}
		// The responses language model has its own parameter and usage
		// handling; of the language model options, only the header hook
		// is shared with the chat completions model.
		return newResponsesLanguageModel(modelID, o.options.name, client, objectMode, languageModelHeaderFunc(o.options.languageModelOptions), o.responsesSockets, o.responsesStoredChains), nil
	}

	languageModelOptions := append([]LanguageModelOption{}, o.options.languageModelOptions...)
	languageModelOptions = append(languageModelOptions, WithLanguageModelObjectMode(o.options.objectMode))

	return newLanguageModel(
		modelID,
		o.options.name,
		client,
		languageModelOptions...,
	), nil
}

func (o *provider) Name() string {
	return o.options.name
}

// ImageModel implements fantasy.ImageModelProvider.
func (o *provider) ImageModel(_ context.Context, modelID string) (fantasy.ImageModel, error) {
	if modelID == "" {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "image model ID is empty"}
	}
	return newImageModel(modelID, o.options.name, o.newClient()), nil
}

// EmbeddingModel implements fantasy.EmbeddingModelProvider.
func (o *provider) EmbeddingModel(_ context.Context, modelID string) (fantasy.EmbeddingModel, error) {
	if modelID == "" {
		return nil, &fantasy.Error{Title: "invalid argument", Message: "embedding model ID is empty"}
	}
	return newEmbeddingModel(modelID, o.options.name, o.newClient()), nil
}

func (o *provider) isResponsesModel(modelID string) bool {
	if o.options.responsesAPIFunc != nil {
		return o.options.responsesAPIFunc(modelID)
	}
	return IsResponsesModel(modelID)
}
