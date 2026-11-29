package typesafe

import (
	"encoding/json"

	"charm.land/fantasy"
)

// Global type identifiers for TypeSafe-specific provider data.
const (
	TypeProviderDecisionOptions = Name + ".decision_options"
	TypeProviderMetadata        = Name + ".metadata"
)

// Register TypeSafe provider-specific types with the global registry.
func init() {
	fantasy.RegisterProviderType(TypeProviderDecisionOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v DecisionProviderOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeProviderMetadata, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ProviderMetadata
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
}

// DecisionProviderOptions represents additional options for TypeSafe decision calls.
type DecisionProviderOptions struct {
	// LongContext opts in to long inputs by sending the
	// TypeSafe-Danger-Zone-Long-Context header.
	LongContext *bool `json:"long_context,omitempty"`
	// StructuredState sends Input as structured state. Input must be one TextPart holding a JSON object or array.
	StructuredState *bool `json:"structured_state,omitempty"`
	// Assets are images you reference yourself: write a key anywhere in Input text, instructions or criteria.
	Assets map[string]fantasy.FilePart `json:"assets,omitempty"`
}

// Options implements the ProviderOptions interface.
func (*DecisionProviderOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for DecisionProviderOptions.
func (o DecisionProviderOptions) MarshalJSON() ([]byte, error) {
	type plain DecisionProviderOptions
	return fantasy.MarshalProviderType(TypeProviderDecisionOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for DecisionProviderOptions.
func (o *DecisionProviderOptions) UnmarshalJSON(data []byte) error {
	type plain DecisionProviderOptions
	var wrapped struct {
		Type string          `json:"type"`
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(data, &wrapped); err != nil {
		return err
	}
	// NOTE: Direct decoding sees the envelope; the registry passes only its data.
	if wrapped.Type == TypeProviderDecisionOptions {
		data = wrapped.Data
	}
	var p struct {
		plain
		Assets map[string]json.RawMessage `json:"assets"`
	}
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	if p.Assets != nil {
		p.plain.Assets = make(map[string]fantasy.FilePart, len(p.Assets))
	}
	for key, raw := range p.Assets {
		part, err := fantasy.UnmarshalMessagePart(raw)
		if err != nil {
			return invalidArgumentf("asset %q: %v", key, err)
		}
		file, ok := part.(fantasy.FilePart)
		if !ok {
			return invalidArgumentf("asset %q must be a FilePart", key)
		}
		p.plain.Assets[key] = file
	}
	*o = DecisionProviderOptions(p.plain)
	return nil
}

// NewDecisionProviderOptions creates new decision options for TypeSafe.
func NewDecisionProviderOptions(opts *DecisionProviderOptions) fantasy.ProviderOptions {
	if opts == nil {
		return fantasy.ProviderOptions{}
	}
	return fantasy.ProviderOptions{
		Name: opts,
	}
}

// ProviderMetadata represents additional metadata from the TypeSafe provider.
// It is found in the response under Name.
type ProviderMetadata struct {
	// RequestID identifies the request for TypeSafe support. It is empty
	// when the response had no request ID.
	RequestID string `json:"request_id"`
}

// Options implements the ProviderOptions interface.
func (*ProviderMetadata) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ProviderMetadata.
func (m ProviderMetadata) MarshalJSON() ([]byte, error) {
	type plain ProviderMetadata
	return fantasy.MarshalProviderType(TypeProviderMetadata, plain(m))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ProviderMetadata.
func (m *ProviderMetadata) UnmarshalJSON(data []byte) error {
	type plain ProviderMetadata
	var wrapped struct {
		Type string          `json:"type"`
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(data, &wrapped); err != nil {
		return err
	}
	if wrapped.Type == TypeProviderMetadata {
		data = wrapped.Data
	}
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*m = ProviderMetadata(p)
	return nil
}
