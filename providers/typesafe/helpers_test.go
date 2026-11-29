package typesafe

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

type recordedRequest struct {
	method string
	path   string
	query  string
	header http.Header
	body   []byte
	parts  []recordedPart
}

type recordedPart struct {
	name, contentType string
	data              []byte
}

func (r recordedRequest) fields(t *testing.T) map[string]json.RawMessage {
	t.Helper()
	var fields map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(r.body, &fields))
	return fields
}

func (r recordedRequest) question(t *testing.T, name string) string {
	t.Helper()
	var questions map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(r.fields(t)["questions"], &questions))
	return string(questions[name])
}

type testServer struct {
	url string

	mu       sync.Mutex
	requests []recordedRequest
}

func (s *testServer) add(r recordedRequest) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.requests = append(s.requests, r)
}

func (s *testServer) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.requests)
}

func (s *testServer) last(t *testing.T) recordedRequest {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	require.NotEmpty(t, s.requests, "the server saw no request")
	return s.requests[len(s.requests)-1]
}

func newTestProvider(t *testing.T, handler http.HandlerFunc, opts ...Option) (fantasy.DecisionModelProvider, *testServer) {
	t.Helper()

	recorded := &testServer{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := recordedRequest{method: r.Method, path: r.URL.Path, query: r.URL.RawQuery, header: r.Header.Clone()}
		var err error
		if strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/") {
			reader, parseErr := r.MultipartReader()
			err = parseErr
			for err == nil {
				part, nextErr := reader.NextPart()
				if nextErr == io.EOF {
					break
				}
				if nextErr != nil {
					err = nextErr
					break
				}
				var data []byte
				data, err = io.ReadAll(part)
				rec.parts = append(rec.parts, recordedPart{part.FormName(), part.Header.Get("Content-Type"), data})
			}
			if len(rec.parts) > 0 {
				rec.body = rec.parts[0].data
			}
		} else {
			rec.body, err = io.ReadAll(r.Body)
		}
		recorded.add(rec)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(rec.body))
		handler(w, r)
	}))
	t.Cleanup(server.Close)
	recorded.url = server.URL

	p, err := New(append([]Option{WithAPIKey("test-key"), WithBaseURL(server.URL)}, opts...)...)
	require.NoError(t, err)
	decisionProvider, ok := p.(fantasy.DecisionModelProvider)
	require.True(t, ok)
	return decisionProvider, recorded
}

func newTestModel(t *testing.T, handler http.HandlerFunc, opts ...Option) (fantasy.DecisionModel, *testServer) {
	t.Helper()

	provider, server := newTestProvider(t, handler, opts...)
	model, err := provider.DecisionModel(t.Context(), "")
	require.NoError(t, err)
	return model, server
}

// respond answers every request with the given status, headers (as key and
// value pairs) and body.
func respond(status int, body string, headers ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		for i := 0; i+1 < len(headers); i += 2 {
			w.Header().Set(headers[i], headers[i+1])
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

// answerAll answers every question of the request with a valid answer of its type.
func answerAll(w http.ResponseWriter, r *http.Request) {
	var request struct {
		Questions map[string]struct {
			Type     string          `json:"type"`
			Criteria json.RawMessage `json:"criteria"`
		} `json:"questions"`
	}
	_ = json.NewDecoder(r.Body).Decode(&request)

	answers := map[string]any{}
	for name, question := range request.Questions {
		switch question.Type {
		case "noul":
			answers[name] = map[string]any{"type": "noul", "noul": 0.5}
		case "choice":
			var options map[string]json.RawMessage
			if err := json.Unmarshal(question.Criteria, &options); err != nil || len(options) == 0 {
				http.Error(w, "invalid choice criteria", http.StatusBadRequest)
				return
			}
			probabilities := make(map[string]int, len(options))
			var winner string
			for option := range options {
				if winner == "" {
					winner = option
				}
				probabilities[option] = 0
			}
			probabilities[winner] = 1
			answers[name] = map[string]any{"type": "choice", "choice": winner, "confidence": 1, "probabilities": probabilities}
		case "score":
			var levels []json.RawMessage
			if err := json.Unmarshal(question.Criteria, &levels); err != nil || len(levels) == 0 {
				http.Error(w, "invalid score criteria", http.StatusBadRequest)
				return
			}
			probabilities := make(map[string]int, len(levels))
			legend := make(map[string]json.RawMessage, len(levels))
			for i, level := range levels {
				legend[strconv.Itoa(i)] = level
				probabilities[strconv.Itoa(i)] = 0
			}
			probabilities["0"] = 1
			answers[name] = map[string]any{"type": "score", "score": 0, "confidence": 1, "probabilities": probabilities, "legend": legend}
		case "box":
			answers[name] = map[string]any{"type": "box", "confidence": nil, "box": map[string]any{"top": 0, "bottom": 1, "left": 0, "right": 1}}
		}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"model": "jev-1.14.0", "answers": answers, "usage": map[string]int{"input_tokens": 0, "output_tokens": 0}})
}

func textCall(questions map[string]fantasy.Question) fantasy.DecisionCall {
	return fantasy.DecisionCall{
		Input:     []fantasy.MessagePart{fantasy.TextPart{Text: "hello"}},
		Questions: questions,
	}
}

func noulCall() fantasy.DecisionCall {
	return textCall(map[string]fantasy.Question{
		"q": fantasy.NoulQuestion{Instructions: fantasy.String("Is it spam?")},
	})
}

const (
	pngHeader  = "\x89PNG\r\n\x1a\n"
	jpegHeader = "\xff\xd8\xff"
)

func pngPart(data string) fantasy.FilePart {
	return fantasy.FilePart{Data: []byte(pngHeader + data), MediaType: "image/png"}
}

func imageRef(file fantasy.FilePart) string {
	sum := sha256.Sum256(file.Data)
	return "image_" + hex.EncodeToString(sum[:])[:16]
}
