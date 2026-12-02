package requestcompress

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"crypto/rand"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"charm.land/fantasy"
	"github.com/klauspost/compress/snappy"
	"github.com/klauspost/compress/zstd"
	brrr "github.com/molecule-man/go-brrr"
	"github.com/stretchr/testify/require"
)

// decoders undoes each encoding with an independent decoder, so a test proves
// the bytes are a stream any conforming reader can open, not merely something
// our own encoder recognizes.
var decoders = map[fantasy.RequestEncoding]func(t *testing.T, raw []byte) []byte{
	fantasy.RequestEncodingGzip: func(t *testing.T, raw []byte) []byte {
		zr, err := gzip.NewReader(bytes.NewReader(raw))
		require.NoError(t, err)
		out, err := io.ReadAll(zr)
		require.NoError(t, err)
		return out
	},
	fantasy.RequestEncodingBrotli: func(t *testing.T, raw []byte) []byte {
		out, err := brrr.Decompress(raw)
		require.NoError(t, err)
		return out
	},
	fantasy.RequestEncodingZstd: func(t *testing.T, raw []byte) []byte {
		zr, err := zstd.NewReader(nil)
		require.NoError(t, err)
		defer zr.Close()
		out, err := zr.DecodeAll(raw, nil)
		require.NoError(t, err)
		return out
	},
	fantasy.RequestEncodingDeflate: func(t *testing.T, raw []byte) []byte {
		zr, err := zlib.NewReader(bytes.NewReader(raw))
		require.NoError(t, err)
		out, err := io.ReadAll(zr)
		require.NoError(t, err)
		return out
	},
	fantasy.RequestEncodingSnappy: func(t *testing.T, raw []byte) []byte {
		out, err := snappy.Decode(nil, raw)
		require.NoError(t, err)
		return out
	},
}

// prose is compressible without being degenerate: one phrase repeated many
// times shrinks past the inflation limit and would be sent plain.
func prose(lines int) string {
	var sb strings.Builder
	for i := range lines {
		fmt.Fprintf(&sb, "message %d says hello to participant %d. ", i, i*7%13)
	}
	return sb.String()
}

func TestCodecs(t *testing.T) {
	t.Parallel()

	for encoding, codec := range codecs {
		t.Run(codec.name, func(t *testing.T) {
			t.Parallel()

			t.Run("repetitive JSON compresses and round-trips", func(t *testing.T) {
				t.Parallel()
				body := []byte(`{"text":"` + prose(300) + `"}`)
				out, ok := codec.forWire(body)
				require.True(t, ok)
				require.Less(t, len(out), len(body)*3/4)
				require.Equal(t, body, decoders[encoding](t, out))
			})

			t.Run("incompressible input is declined", func(t *testing.T) {
				t.Parallel()
				// Random bytes do not shrink. Sending them wrapped would
				// spend the header and the server's inflation for nothing,
				// so the body goes up exactly as it came.
				body := make([]byte, 1<<14)
				_, err := rand.Read(body)
				require.NoError(t, err)

				out, ok := codec.forWire(body)
				require.False(t, ok)
				require.Empty(t, out)
			})
		})
	}

	t.Run("every public encoding has a codec and a decoder", func(t *testing.T) {
		t.Parallel()
		for _, encoding := range []fantasy.RequestEncoding{
			fantasy.RequestEncodingGzip,
			fantasy.RequestEncodingBrotli,
			fantasy.RequestEncodingZstd,
			fantasy.RequestEncodingDeflate,
			fantasy.RequestEncodingSnappy,
		} {
			require.Contains(t, codecs, encoding)
			require.Contains(t, decoders, encoding)
		}
	})
}

func TestWorthSending(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		original   int
		compressed int
		want       bool
	}{
		{"smaller", 1000, 400, true},
		{"same size", 1000, 1000, false},
		{"larger", 1000, 1001, false},
		{"empty result", 1000, 0, false},
		{"at the inflation limit", 100, 1, true},
		{"past the inflation limit", 101, 1, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got := worthSending(make([]byte, tt.original), make([]byte, tt.compressed))
			require.Equal(t, tt.want, got)
		})
	}

	t.Run("a body that compresses past the limit is sent plain", func(t *testing.T) {
		t.Parallel()
		// A megabyte of one byte shrinks by far more than 100x, which a
		// server enforcing that limit would answer with a 413.
		body := bytes.Repeat([]byte{'a'}, 1<<20)
		out, ok := codecs[fantasy.RequestEncodingZstd].forWire(body)
		require.False(t, ok)
		require.Empty(t, out)
	})
}

// recordingServer answers 415 to any body with a Content-Encoding listed in
// refuse, and 200 to everything else, noting each arrival's encoding.
type recordingServer struct {
	server    *httptest.Server
	mu        sync.Mutex
	encodings []string
}

func newRecordingServer(t *testing.T, refuse ...string) *recordingServer {
	t.Helper()
	rs := &recordingServer{}
	rs.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		encoding := r.Header.Get("Content-Encoding")

		rs.mu.Lock()
		rs.encodings = append(rs.encodings, encoding)
		rs.mu.Unlock()

		for _, refused := range refuse {
			if encoding == refused {
				w.WriteHeader(http.StatusUnsupportedMediaType)
				return
			}
		}
		_, _ = w.Write([]byte(`{}`))
	}))
	t.Cleanup(rs.server.Close)
	return rs
}

func (rs *recordingServer) seen() []string {
	rs.mu.Lock()
	defer rs.mu.Unlock()
	return append([]string(nil), rs.encodings...)
}

func post(t *testing.T, client *http.Client, url string) {
	t.Helper()
	body := `{"text":"` + prose(60) + `"}`
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")

	res, err := client.Do(req)
	require.NoError(t, err)
	require.NoError(t, res.Body.Close())
}

func TestCompressorCascade(t *testing.T) {
	t.Parallel()

	all := []fantasy.RequestEncoding{
		fantasy.RequestEncodingSnappy,
		fantasy.RequestEncodingDeflate,
		fantasy.RequestEncodingZstd,
		fantasy.RequestEncodingBrotli,
		fantasy.RequestEncodingGzip,
	}

	t.Run("each refused encoding falls to the next, then to plain", func(t *testing.T) {
		t.Parallel()
		rs := newRecordingServer(t, "snappy", "deflate", "zstd", "br", "gzip")
		client := &http.Client{Transport: New(all).WrapTransport(nil)}

		post(t, client, rs.server.URL)

		require.Equal(t, []string{"snappy", "deflate", "zstd", "br", "gzip", ""}, rs.seen())
	})

	t.Run("the first accepted encoding is remembered", func(t *testing.T) {
		t.Parallel()
		rs := newRecordingServer(t, "snappy", "deflate")
		client := &http.Client{Transport: New(all).WrapTransport(nil)}

		post(t, client, rs.server.URL)
		post(t, client, rs.server.URL)

		require.Equal(t, []string{"snappy", "deflate", "zstd", "zstd"}, rs.seen())
	})

	t.Run("no preference means gzip", func(t *testing.T) {
		t.Parallel()
		rs := newRecordingServer(t)
		client := &http.Client{Transport: New(nil).WrapTransport(nil)}

		post(t, client, rs.server.URL)

		require.Equal(t, []string{"gzip"}, rs.seen())
	})

	t.Run("an unknown encoding is skipped", func(t *testing.T) {
		t.Parallel()
		rs := newRecordingServer(t)
		unknown := fantasy.RequestEncoding(99)
		client := &http.Client{Transport: New([]fantasy.RequestEncoding{unknown, fantasy.RequestEncodingGzip}).WrapTransport(nil)}

		post(t, client, rs.server.URL)

		require.Equal(t, []string{"gzip"}, rs.seen())
	})

	t.Run("the preference list is not shared with the caller", func(t *testing.T) {
		t.Parallel()
		rs := newRecordingServer(t)
		preferences := []fantasy.RequestEncoding{fantasy.RequestEncodingGzip}
		compressor := New(preferences)
		preferences[0] = fantasy.RequestEncodingZstd
		client := &http.Client{Transport: compressor.WrapTransport(nil)}

		post(t, client, rs.server.URL)

		require.Equal(t, []string{"gzip"}, rs.seen())
	})
}

// The compressor must not disturb the framing the SDK established: it declares
// the compressed length and keeps the body replayable.
func TestRequestWithBody(t *testing.T) {
	t.Parallel()

	original, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://example.invalid", strings.NewReader(`{"a":"b"}`))
	require.NoError(t, err)
	original.Header.Set("Content-Type", "application/json")
	original.ContentLength = 9

	compressed := requestWithBody(original, []byte("gzipped"), "gzip")

	require.Equal(t, "gzip", compressed.Header.Get("Content-Encoding"))
	require.EqualValues(t, 7, compressed.ContentLength,
		"a stale length makes net/http drop the request")
	require.NotEmpty(t, compressed.Header.Get("Content-Type"))

	replay, err := compressed.GetBody()
	require.NoError(t, err)
	replayed, err := io.ReadAll(replay)
	require.NoError(t, err)
	require.Equal(t, "gzipped", string(replayed))

	plain := requestWithBody(original, []byte("plain"), "")
	require.Empty(t, plain.Header.Get("Content-Encoding"))

	require.Equal(t, "", original.Header.Get("Content-Encoding"),
		"the caller's request is never modified")

	plainBody, err := io.ReadAll(original.Body)
	require.NoError(t, err)
	require.Equal(t, `{"a":"b"}`, string(plainBody), "the caller's body is still there")
}

func TestCompressedBodyCandidate(t *testing.T) {
	t.Parallel()

	// Past the floor, so the checks below are being tested for what they
	// actually gate on rather than for size.
	big := `{"a":"` + strings.Repeat("x", MinBodyBytes) + `"}`

	tests := []struct {
		name     string
		method   string
		body     io.Reader
		ctype    string
		encoding string
		clearGet bool
		want     bool
	}{
		{"json body", http.MethodPost, strings.NewReader(big), "application/json", "", false, true},
		{"json with parameters", http.MethodPost, strings.NewReader(big), "application/json; charset=utf-8", "", false, true},
		{"empty body", http.MethodPost, nil, "application/json", "", false, false},
		{"already encoded", http.MethodPost, strings.NewReader(big), "application/json", "gzip", false, false},
		{"not json", http.MethodPost, strings.NewReader(big), "multipart/form-data", "", false, false},
		{"body with no way to replay it", http.MethodPost, strings.NewReader(big), "application/json", "", true, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			req, err := http.NewRequestWithContext(t.Context(), tt.method, "http://example.invalid", tt.body)
			require.NoError(t, err)
			if tt.ctype != "" {
				req.Header.Set("Content-Type", tt.ctype)
			}
			if tt.encoding != "" {
				req.Header.Set("Content-Encoding", tt.encoding)
			}
			if req.Body != nil {
				req.ContentLength = int64(len(big))
			}
			if tt.clearGet {
				req.GetBody = nil
			}

			_, got := compressedBodyCandidate(req)
			require.Equal(t, tt.want, got)
			if req.Body != nil {
				remaining, _ := io.ReadAll(req.Body)
				require.Equal(t, len(big), len(remaining),
					"probing a body must not consume the caller's copy")
			}
		})
	}

	t.Run("too short to be worth it", func(t *testing.T) {
		t.Parallel()
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://example.invalid", strings.NewReader(`{"a":1}`))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.ContentLength = 7

		_, ok := compressedBodyCandidate(req)
		require.False(t, ok)
	})
}

// Enabling compression without supplying a client must not quietly drop the
// SDK's own defaults.
func TestWrapDoerKeepsClientBehavior(t *testing.T) {
	t.Parallel()

	compressor := New([]fantasy.RequestEncoding{fantasy.RequestEncodingGzip})

	t.Run("no client supplied", func(t *testing.T) {
		t.Parallel()
		client, ok := compressor.WrapDoer(nil).(*http.Client)
		require.True(t, ok, "a native client keeps the SDK's redirect and origin handling")

		transport, ok := client.Transport.(*compressingTransport)
		require.True(t, ok)
		inner, ok := transport.base.(*http.Transport)
		require.True(t, ok)
		require.Equal(t, sdkDefaultResponseHeaderTimeout, inner.ResponseHeaderTimeout)
	})

	t.Run("caller client", func(t *testing.T) {
		t.Parallel()
		supplied := &http.Client{Transport: &countingRoundTripper{}, Timeout: 30}
		client, ok := compressor.WrapDoer(supplied).(*http.Client)
		require.True(t, ok)
		require.EqualValues(t, 30, client.Timeout, "the caller's settings survive")

		transport, ok := client.Transport.(*compressingTransport)
		require.True(t, ok)
		_, ok = transport.base.(*countingRoundTripper)
		require.True(t, ok, "a caller's own transport stays in the path")

		require.NotSame(t, supplied, client)
	})

	t.Run("caller client without a transport", func(t *testing.T) {
		t.Parallel()
		client, ok := compressor.WrapDoer(&http.Client{}).(*http.Client)
		require.True(t, ok)

		transport, ok := client.Transport.(*compressingTransport)
		require.True(t, ok)
		require.Same(t, http.DefaultTransport, transport.base)
	})

	t.Run("bespoke doer", func(t *testing.T) {
		t.Parallel()
		_, ok := compressor.WrapDoer(&countingClient{}).(*compressingClient)
		require.True(t, ok)
	})
}

type countingRoundTripper struct{}

func (countingRoundTripper) RoundTrip(*http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("{}"))}, nil
}

type countingClient struct{ calls int }

func (c *countingClient) Do(*http.Request) (*http.Response, error) {
	c.calls++
	return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("{}"))}, nil
}
