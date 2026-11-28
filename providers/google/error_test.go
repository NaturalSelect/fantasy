package google

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
	"google.golang.org/genai"
)

func TestImageAndEmbeddingHTTPError(t *testing.T) {
	t.Parallel()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		status, err := strconv.Atoi(r.Header.Get("X-Test-Status"))
		if err != nil {
			http.Error(w, "missing test status", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if status == http.StatusTooManyRequests {
			w.Header().Set("Retry-After", "12")
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, `{"error":{"message":"mock"}}`)
	}))
	t.Cleanup(server.Close)
	p, err := New(WithVertex("test-project", "us-central1"), WithSkipAuth(true), WithHTTPClient(server.Client()), WithBaseURL(server.URL))
	require.NoError(t, err)
	for _, modelID := range []string{"gemini-image", "imagen-4.0-generate-001", "gemini-embedding-2"} {
		t.Run(modelID, func(t *testing.T) {
			var call func(context.Context, map[string]string) error
			if modelID == "gemini-embedding-2" {
				model, err := p.(fantasy.EmbeddingModelProvider).EmbeddingModel(t.Context(), modelID)
				require.NoError(t, err)
				call = func(ctx context.Context, headers map[string]string) error {
					_, err := model.Embed(ctx, fantasy.EmbeddingCall{Inputs: fantasy.TextEmbeddingInputs("a"), Headers: headers})
					return err
				}
			} else {
				model, err := p.(fantasy.ImageModelProvider).ImageModel(t.Context(), modelID)
				require.NoError(t, err)
				call = func(ctx context.Context, headers map[string]string) error {
					_, err := model.Generate(ctx, fantasy.ImageCall{Prompt: "a cat", Headers: headers})
					return err
				}
			}
			for _, status := range []int{http.StatusTooManyRequests, http.StatusServiceUnavailable, http.StatusBadRequest} {
				t.Run(strconv.Itoa(status), func(t *testing.T) {
					t.Parallel()
					err := call(t.Context(), map[string]string{"X-Test-Status": strconv.Itoa(status)})
					var providerErr *fantasy.ProviderError
					require.ErrorAs(t, err, &providerErr)
					require.Equal(t, status, providerErr.StatusCode)
					require.Equal(t, "mock", providerErr.Message)
					require.Equal(t, status != http.StatusBadRequest, providerErr.IsRetryable())
					require.Equal(t, "application/json", providerErr.ResponseHeaders["content-type"])
					if status == http.StatusTooManyRequests {
						require.Equal(t, "12", providerErr.ResponseHeaders["retry-after"])
					}
				})
			}
		})
	}
}

func TestToProviderErr_WrapsUnexpectedEOF(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		err  error
	}{
		{"direct", io.ErrUnexpectedEOF},
		{"wrapped", fmt.Errorf("read stream: %w", io.ErrUnexpectedEOF)},
		{"double_wrapped", fmt.Errorf("google: %w", fmt.Errorf("sse: %w", io.ErrUnexpectedEOF))},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			got := toProviderErr(tc.err)

			providerErr, ok := errors.AsType[*fantasy.ProviderError](got)
			if !ok {
				t.Fatalf("toProviderErr did not wrap %v as *fantasy.ProviderError (got %T)", tc.err, got)
			}
			if !errors.Is(providerErr.Cause, io.ErrUnexpectedEOF) {
				t.Errorf("ProviderError.Cause = %v, want chain containing io.ErrUnexpectedEOF", providerErr.Cause)
			}
			if !providerErr.IsRetryable() {
				t.Error("wrapped io.ErrUnexpectedEOF must be retryable so retry.go engages")
			}
		})
	}
}

func TestToProviderErr_PassesThroughUnrelatedErrors(t *testing.T) {
	t.Parallel()

	err := errors.New("something unrelated")
	got := toProviderErr(err)
	if got != err {
		t.Errorf("toProviderErr mutated unrelated error: got %v, want %v", got, err)
	}
}

func TestToProviderErr_PassesThroughPlainEOF(t *testing.T) {
	t.Parallel()

	got := toProviderErr(io.EOF)
	if _, ok := errors.AsType[*fantasy.ProviderError](got); ok {
		t.Errorf("toProviderErr wrapped io.EOF as ProviderError; should pass through")
	}
}

// ErrorType carries Google's own name for the failure, so a caller can tell a
// quota refusal from a bad request without matching on prose.
func TestToProviderErr_CarriesTheErrorType(t *testing.T) {
	t.Parallel()

	apiErr := genai.APIError{
		Code:    429,
		Status:  "RESOURCE_EXHAUSTED",
		Message: "Resource has been exhausted",
	}

	providerErr, ok := errors.AsType[*fantasy.ProviderError](toProviderErr(apiErr))
	if !ok {
		t.Fatalf("toProviderErr did not wrap %v as *fantasy.ProviderError", apiErr)
	}
	if providerErr.ErrorType != "RESOURCE_EXHAUSTED" {
		t.Errorf("ErrorType = %q, want %q", providerErr.ErrorType, "RESOURCE_EXHAUSTED")
	}
}
