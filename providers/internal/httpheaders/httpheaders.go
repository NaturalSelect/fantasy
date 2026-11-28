// Package httpheaders provides shared User-Agent resolution for all HTTP-based providers.
package httpheaders

import (
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
)

// DefaultUserAgent returns the default User-Agent string for the SDK.
// The result is "Charm Fantasy/<version>".
func DefaultUserAgent(version string) string {
	return fmt.Sprintf("Charm-Fantasy/%s (https://charm.land/fantasy)", version)
}

// ResolveHeaders returns a new header map, with a User-Agent field.
//
// Setting the value via WithUserAgent() takes precedence, however the user
// agent can also be set via HTTP headers (i.e. WithHeaders()). Otherwise, the
// default user agent will be used, i.e. Charm Fantasy/0.11.0.
//
// Also note that the input map is never mutated.
func ResolveHeaders(headers map[string]string, explicitUA, defaultUA string) map[string]string {
	out := canonicalHeaders(headers)
	if explicitUA != "" {
		out["User-Agent"] = explicitUA
	} else if _, ok := out["User-Agent"]; !ok {
		out["User-Agent"] = defaultUA
	}

	return out
}

func canonicalHeaders(headers map[string]string) map[string]string {
	out := make(map[string]string, len(headers))
	// NOTE: When spellings canonicalize to the same header, the lexicographically last original key wins.
	for _, k := range slices.Sorted(maps.Keys(headers)) {
		out[http.CanonicalHeaderKey(k)] = headers[k]
	}
	return out
}

// ResponseHeaders flattens response headers into a map that keeps the last
// value of each header under its canonical and its lowercase key. The lowercase
// key is what the retry logic reads.
func ResponseHeaders(in http.Header) map[string]string {
	out := make(map[string]string, len(in)*2)
	for _, k := range slices.Sorted(maps.Keys(in)) {
		if v := in[k]; len(v) > 0 {
			out[http.CanonicalHeaderKey(k)] = v[len(v)-1]
			out[strings.ToLower(k)] = v[len(v)-1]
		}
	}
	return out
}

// CallUserAgent resolves the User-Agent for a single API call. It returns the
// resolved UA string and true if a per-call override should be applied, or
// empty string and false if the client-level UA should be used as-is.
func CallUserAgent(callUA string) (string, bool) {
	if callUA != "" {
		return callUA, true
	}
	return "", false
}

// CallHeaders resolves per-call headers. It returns the headers map and true
// if per-call headers should be applied, or nil and false if the client-level
// headers should be used as-is.
func CallHeaders(headers map[string]string) (map[string]string, bool) {
	if len(headers) > 0 {
		return canonicalHeaders(headers), true
	}
	return nil, false
}
