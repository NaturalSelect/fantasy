// Package requestcompress compresses JSON request bodies on their way to a
// provider.
//
// It is for clients that re-upload a whole conversation on every turn: gzip
// shrinks that JSON by roughly 4x, and brotli does better for less CPU, which
// matters on a slow uplink. Only bodies the server reads as JSON are
// compressed, and an uncompressed request is what the server gets whenever
// anything is in doubt.
package requestcompress

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"charm.land/fantasy"
	"github.com/klauspost/compress/snappy"
	"github.com/klauspost/compress/zstd"
	brrr "github.com/molecule-man/go-brrr"
)

const (
	// MinBodyBytes leaves short bodies alone: compressing a few hundred
	// bytes of JSON saves nothing and costs a header on every request.
	MinBodyBytes = 1024

	// gzipLevel and deflateLevel balance compression ratio against CPU on
	// the critical path of every request.
	gzipLevel    = 6
	deflateLevel = 6

	// brotliLevel balances compression ratio against latency on the
	// critical path of every request.
	brotliLevel = 4

	// maxInflationRatio is the largest decompressed-to-compressed size a
	// server is documented to accept: OpenAI answers 413 above 100x, and a
	// 413 is never retried, so such a body is sent plain instead.
	maxInflationRatio = 100

	// sdkDefaultResponseHeaderTimeout mirrors the default client of the
	// openai-go and anthropic-sdk-go SDKs so that enabling compression
	// without supplying a client changes nothing about how requests fail
	// when a server never answers.
	sdkDefaultResponseHeaderTimeout = 10 * time.Minute
)

// Doer is the client shape both Stainless-generated SDKs accept.
type Doer interface {
	Do(*http.Request) (*http.Response, error)
}

type encodeFunc func([]byte) ([]byte, error)

// codec pairs a Content-Encoding name with the levels it accepts. The
// encoding's levels are documented on [fantasy.RequestEncoding].
type codec struct {
	name string
	// encoderAt returns the encoder for level, "" meaning the codec's
	// default. The error says which levels the codec accepts.
	encoderAt func(level string) (encodeFunc, error)
}

var codecs = map[fantasy.RequestEncoding]codec{
	fantasy.RequestEncodingGzip: {name: "gzip", encoderAt: numericLevels(1, 9, gzipLevel, encodeGzip)},
	// NOTE: brrr.Compress is one-shot and takes the exact input size as its size hint, so no writer is needed for a body already in memory.
	fantasy.RequestEncodingBrotli:  {name: "br", encoderAt: numericLevels(brrr.BestSpeed, brrr.BestCompression, brotliLevel, brrr.Compress)},
	fantasy.RequestEncodingZstd:    {name: "zstd", encoderAt: zstdEncoderAt},
	fantasy.RequestEncodingDeflate: {name: "deflate", encoderAt: numericLevels(1, 9, deflateLevel, encodeDeflate)},
	fantasy.RequestEncodingSnappy:  {name: "snappy", encoderAt: snappyEncoderAt},
}

// choice is a codec with its level settled.
type choice struct {
	name   string
	encode encodeFunc
}

// choiceAt settles c at level, "" meaning the codec's default.
func (c codec) choiceAt(level string) (choice, error) {
	encode, err := c.encoderAt(level)
	if err != nil {
		return choice{}, err
	}
	return choice{name: c.name, encode: encode}, nil
}

// forWire compresses body, reporting whether the result is worth sending.
func (c choice) forWire(body []byte) ([]byte, bool) {
	out, err := c.encode(body)
	if err != nil || !worthSending(body, out) {
		return nil, false
	}
	return out, true
}

// numericLevels accepts the whole numbers from lowest to highest as levels,
// and fallback when no level is given.
func numericLevels(lowest, highest, fallback int, encode func(body []byte, level int) ([]byte, error)) func(string) (encodeFunc, error) {
	return func(level string) (encodeFunc, error) {
		n := fallback
		if level != "" {
			var err error
			n, err = strconv.Atoi(level)
			if err != nil || n < lowest || n > highest {
				return nil, fmt.Errorf("must be a whole number from %d to %d", lowest, highest)
			}
		}
		return func(body []byte) ([]byte, error) { return encode(body, n) }, nil
	}
}

func zstdEncoderAt(level string) (encodeFunc, error) {
	selected := zstd.SpeedDefault
	if level != "" {
		known, parsed := zstd.EncoderLevelFromString(level)
		if !known {
			return nil, errors.New(`must be "fastest", "default", "better" or "best"`)
		}
		selected = parsed
	}
	return func(body []byte) ([]byte, error) { return encodeZstd(body, selected) }, nil
}

func snappyEncoderAt(level string) (encodeFunc, error) {
	if level != "" {
		return nil, errors.New("snappy has no levels")
	}
	return encodeSnappy, nil
}

// worthSending is the one place that decides whether a compressed body goes
// out: it must be smaller, since incompressible JSON would spend the header
// and the server's inflation for nothing, and it must not inflate past what
// servers accept.
func worthSending(original, compressed []byte) bool {
	return len(compressed) > 0 &&
		len(compressed) < len(original) &&
		len(original) <= maxInflationRatio*len(compressed)
}

// Compressor carries the encodings to try and what the server has accepted so
// far. One Compressor should serve every request to a server, so that what it
// accepted is learned once.
type Compressor struct {
	choices []choice

	// settled is the index into choices of the encoding the server
	// accepted, or len(choices) when only plain bodies get through. It
	// starts at 0 and is stored on the first non-refusal answer, so a server
	// that speaks gzip but not brotli costs one refused request per client
	// rather than one per request.
	settled atomic.Int64
}

// Settings collects what a provider's options asked for, in whatever order
// they came, until the provider's New builds the Compressor from it.
type Settings struct {
	enabled   bool
	encodings []fantasy.RequestEncoding
	levels    map[fantasy.RequestEncoding]string
}

// Enable turns compression on, over an encoding preference list, most
// preferred first.
func (s *Settings) Enable(encodings []fantasy.RequestEncoding) {
	s.enabled = true
	s.encodings = slices.Clone(encodings)
}

// SetLevel asks for encoding to be compressed at level. The last level set
// for an encoding wins. It does not turn compression on.
func (s *Settings) SetLevel(encoding fantasy.RequestEncoding, level string) {
	if s.levels == nil {
		s.levels = map[fantasy.RequestEncoding]string{}
	}
	s.levels[encoding] = level
}

// Build checks the levels and returns the Compressor, or nil when compression
// was never enabled. Every level is checked even when compression is off or
// the encoding is not among those preferred, so a mistake is reported rather
// than waiting for the option that would use it. Enabling without naming an
// encoding is equivalent to gzip alone.
func (s Settings) Build() (*Compressor, error) {
	chosen := make(map[fantasy.RequestEncoding]choice, len(s.levels))
	for _, encoding := range slices.Sorted(maps.Keys(s.levels)) {
		level := s.levels[encoding]
		known, ok := codecs[encoding]
		if !ok {
			return nil, &fantasy.Error{
				Title:   "invalid argument",
				Message: fmt.Sprintf("request compression level %q set for unknown request encoding %d", level, encoding),
			}
		}
		if level == "" {
			return nil, &fantasy.Error{
				Title:   "invalid argument",
				Message: fmt.Sprintf("request compression level for %s is empty", known.name),
			}
		}
		selected, err := known.choiceAt(level)
		if err != nil {
			return nil, &fantasy.Error{
				Title:   "invalid argument",
				Message: fmt.Sprintf("request compression level %q for %s: %v", level, known.name, err),
				Cause:   err,
			}
		}
		chosen[encoding] = selected
	}

	if !s.enabled {
		return nil, nil
	}

	encodings := s.encodings
	if len(encodings) == 0 {
		encodings = []fantasy.RequestEncoding{fantasy.RequestEncodingGzip}
	}
	compressor := &Compressor{}
	for _, encoding := range encodings {
		known, ok := codecs[encoding]
		if !ok {
			continue
		}
		selected, ok := chosen[encoding]
		if !ok {
			var err error
			if selected, err = known.choiceAt(""); err != nil {
				return nil, err
			}
		}
		compressor.choices = append(compressor.choices, selected)
	}
	return compressor, nil
}

// WrapTransport returns a RoundTripper that compresses request bodies before
// handing them to base, falling back down the preference list when the answer
// says the server could not read them. A nil base means
// http.DefaultTransport.
func (c *Compressor) WrapTransport(base http.RoundTripper) http.RoundTripper {
	if base == nil {
		base = http.DefaultTransport
	}
	return &compressingTransport{base: base, compressor: c}
}

// WrapDoer wraps client so its requests are compressed. The result keeps
// whatever behavior the caller supplied: a native *http.Client comes back as a
// clone with the compressor under its redirect policy, so the SDK's origin
// checks keep working; a caller's bespoke Doer keeps its own Do.
func (c *Compressor) WrapDoer(client Doer) Doer {
	switch base := client.(type) {
	case nil:
		return &http.Client{Transport: c.WrapTransport(sdkDefaultTransport())}
	case *http.Client:
		clone := *base
		clone.Transport = c.WrapTransport(base.Transport)
		return &clone
	default:
		return &compressingClient{base: client, compressor: c}
	}
}

// sdkDefaultTransport reproduces the transport the SDKs build for themselves
// when no client is supplied: http.DefaultTransport with a header timeout so a
// server that accepts the connection and never answers fails instead of
// hanging, and the wrap preserved when DefaultTransport has been wrapped.
func sdkDefaultTransport() http.RoundTripper {
	if t, ok := http.DefaultTransport.(*http.Transport); ok {
		t = t.Clone()
		t.ResponseHeaderTimeout = sdkDefaultResponseHeaderTimeout
		return t
	}
	return http.DefaultTransport
}

// send performs one send of req, compressed when its body qualifies, falling
// back down the preference list and finally to plain when the server's answer
// says it could not read what it was given.
func (c *Compressor) send(req *http.Request, send func(*http.Request) (*http.Response, error)) (*http.Response, error) {
	body, ok := compressedBodyCandidate(req)
	if !ok {
		return send(req)
	}

	start := int(c.settled.Load())
	if start >= len(c.choices) {
		// Only plain bodies ever got through. Skipping the cascade also
		// skips the encoding cost for a server that would refuse it.
		return send(req)
	}

	attempted := false
	for i := start; i < len(c.choices); i++ {
		selected := c.choices[i]
		compressed, ok := selected.forWire(body)
		if !ok {
			continue
		}
		attempted = true

		res, err := send(requestWithBody(req, compressed, selected.name))
		if err != nil {
			return nil, err
		}
		if bodyRejected(res) {
			// The server could not read this encoding. Drain and drop the
			// rejection, then try the next one.
			drainAndClose(res)
			continue
		}
		c.settled.Store(int64(i))
		return res, nil
	}

	// Every encoding was refused or declined. Send the same request
	// uncompressed; whether the server can serve it at all is for the
	// caller to find out.
	res, err := send(requestWithBody(req, body, ""))
	if err != nil {
		return nil, err
	}
	// Settle on plain only when an encoding was actually refused: a body
	// every encoder declined says nothing about the server, and a plain
	// answer that is itself a refusal says nothing either.
	if attempted && !bodyRejected(res) {
		c.settled.Store(int64(len(c.choices)))
	}
	return res, nil
}

// compressingTransport compresses request bodies and falls back down the
// preference list when the answer says the server could not read them.
type compressingTransport struct {
	base       http.RoundTripper
	compressor *Compressor
}

// RoundTrip sends req, compressing its body when that is possible and worth
// it. The caller's request is never modified.
func (t *compressingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return t.compressor.send(req, t.base.RoundTrip)
}

// compressingClient is the same compressor for a caller's bespoke Doer, which
// the SDKs keep at Do level.
type compressingClient struct {
	base       Doer
	compressor *Compressor
}

// Do sends req, compressing its body when that is possible and worth it.
func (c *compressingClient) Do(req *http.Request) (*http.Response, error) {
	return c.compressor.send(req, c.base.Do)
}

// CloseIdleConnections forwards to the base client when it can.
func (c *compressingClient) CloseIdleConnections() {
	if closer, ok := c.base.(interface{ CloseIdleConnections() }); ok {
		closer.CloseIdleConnections()
	}
}

// compressedBodyCandidate reports whether req's body is worth compressing, and
// hands it over without consuming the request's own copy.
//
// The bytes come from GetBody, not Body, on purpose: reading Body would empty
// the request the caller owns, and a body judged too short to compress still
// has to be sent. The SDKs serialize every request body into memory and always
// record GetBody, so anything they built qualifies; a hand-made streaming body
// does not, and is left alone.
func compressedBodyCandidate(req *http.Request) ([]byte, bool) {
	if req.Body == nil || req.Body == http.NoBody || req.GetBody == nil {
		return nil, false
	}
	if !strings.HasPrefix(req.Header.Get("Content-Type"), "application/json") {
		// Multipart bodies carry file attachments, which are already dense,
		// and anything else is not the JSON this endpoint was built for.
		return nil, false
	}
	if req.ContentLength == 0 {
		return nil, false
	}
	if req.Header.Get("Content-Encoding") != "" {
		// Somebody already encoded this body. Stacking another encoding on
		// top would hand the server a body it has to undo in the right order.
		return nil, false
	}

	body, err := req.GetBody()
	if err != nil {
		return nil, false
	}
	defer body.Close() //nolint:errcheck

	content, err := io.ReadAll(body)
	if err != nil || len(content) < MinBodyBytes {
		return nil, false
	}
	return content, true
}

// encodeThroughWriter runs body through the compressing writer newWriter
// builds over a buffer, for the codecs that are an io.WriteCloser.
func encodeThroughWriter(body []byte, newWriter func(io.Writer) (io.WriteCloser, error)) ([]byte, error) {
	var buf bytes.Buffer
	zw, err := newWriter(&buf)
	if err != nil {
		return nil, err
	}
	if _, err := zw.Write(body); err != nil {
		return nil, err
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func encodeGzip(body []byte, level int) ([]byte, error) {
	return encodeThroughWriter(body, func(w io.Writer) (io.WriteCloser, error) {
		return gzip.NewWriterLevel(w, level)
	})
}

// encodeDeflate writes the zlib format that RFC 9110 means by "deflate", not
// raw DEFLATE.
func encodeDeflate(body []byte, level int) ([]byte, error) {
	return encodeThroughWriter(body, func(w io.Writer) (io.WriteCloser, error) {
		return zlib.NewWriterLevel(w, level)
	})
}

// zstdEncoders holds one lazily built encoder per level, shared process-wide:
// an Encoder used only through EncodeAll is safe for concurrent use and costs
// nothing between calls. The map is filled at initialization and only read
// afterwards. The default level matches `zstd -3`, the level OpenAI's
// documentation uses.
var zstdEncoders = func() map[zstd.EncoderLevel]func() (*zstd.Encoder, error) {
	encoders := map[zstd.EncoderLevel]func() (*zstd.Encoder, error){}
	for _, level := range []zstd.EncoderLevel{
		zstd.SpeedFastest, zstd.SpeedDefault, zstd.SpeedBetterCompression, zstd.SpeedBestCompression,
	} {
		encoders[level] = sync.OnceValues(func() (*zstd.Encoder, error) {
			return zstd.NewWriter(nil, zstd.WithEncoderLevel(level))
		})
	}
	return encoders
}()

func encodeZstd(body []byte, level zstd.EncoderLevel) ([]byte, error) {
	encoder, err := zstdEncoders[level]()
	if err != nil {
		return nil, err
	}
	return encoder.EncodeAll(body, nil), nil
}

// encodeSnappy writes the block format Prometheus remote write uses, not the
// framed stream format.
func encodeSnappy(body []byte) ([]byte, error) {
	return snappy.Encode(nil, body), nil
}

// requestWithBody rebuilds req around a body the caller already holds. The
// original request is not modified, in keeping with the RoundTripper contract,
// and both ContentLength and GetBody describe the new body: a stale length
// makes net/http report "ContentLength=N with Body length M" and drop the
// request, and a GetBody that replays different bytes turns any retry into a
// request the server has never seen.
func requestWithBody(req *http.Request, body []byte, encoding string) *http.Request {
	clone := req.Clone(req.Context())
	clone.Body = io.NopCloser(bytes.NewReader(body))
	clone.ContentLength = int64(len(body))
	clone.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(body)), nil
	}
	if encoding != "" {
		clone.Header.Set("Content-Encoding", encoding)
	} else {
		clone.Header.Del("Content-Encoding")
	}
	return clone
}

// bodyRejected reports whether the answer says the server could not read the
// encoding. Only 415 does: a 429 or a 5xx can arrive after a request was
// served and charged, so replaying it would be a second request, not a
// fallback.
//
// NOTE: A 400 can reject the parameters rather than the encoding.
func bodyRejected(res *http.Response) bool {
	return res.StatusCode == http.StatusUnsupportedMediaType
}

// drainAndClose empties res so the connection underneath can be reused, which
// is the polite thing to do before the retry takes a fresh one.
func drainAndClose(res *http.Response) {
	_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 64<<10))
	_ = res.Body.Close()
}
