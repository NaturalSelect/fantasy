package google

import (
	"context"
	"net/http"

	"charm.land/fantasy/providers/internal/httpheaders"
)

type errorResponseKey struct{}

type errorResponse struct {
	statusCode int
	headers    map[string]string
}

func captureErrorResponse(ctx context.Context) (context.Context, *errorResponse) {
	r := new(errorResponse)
	return context.WithValue(ctx, errorResponseKey{}, r), r
}

// NOTE: genai.APIError retains only the JSON envelope, not the HTTP response.
type errorResponseTransport struct{ base http.RoundTripper }

func (t errorResponseTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.base.RoundTrip(req)
	if resp != nil && (resp.StatusCode < 200 || resp.StatusCode >= 300) {
		if r, ok := req.Context().Value(errorResponseKey{}).(*errorResponse); ok {
			r.statusCode = resp.StatusCode
			r.headers = httpheaders.ResponseHeaders(resp.Header)
		}
	}
	return resp, err
}
