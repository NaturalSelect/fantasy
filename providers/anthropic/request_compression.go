package anthropic

import (
	"charm.land/fantasy"
	"charm.land/fantasy/providers/internal/requestcompress"
)

// WithRequestCompression compresses JSON request bodies of at least a
// kilobyte, using the encodings given, most preferred first. No encodings is
// equivalent to gzip alone.
//
// It is off by default. api.anthropic.com accepts only gzip: it answers 400 to
// br, zstd and deflate, and a 400 is never retried, so any other encoding
// surfaces as an error. A server behind WithBaseURL may read other encodings
// or none.
//
// It has no effect on Bedrock, which signs the request body before it is sent,
// or on Vertex AI, which is not known to read a compressed body.
//
// A 415 answer to a compressed body falls back to the next encoding, then to
// an uncompressed request. The first encoding the server accepts is
// remembered, so the cascade is paid once per provider, not once per request.
// A 400 can reject the parameters rather than the encoding, and a 429 or a 5xx
// can arrive after a request was served and charged, so none of them is
// replayed.
func WithRequestCompression(encodings ...fantasy.RequestEncoding) Option {
	return func(o *options) {
		// One compressor for the whole provider: every model built from it
		// shares what the server accepted rather than re-learning it.
		o.requestCompressor = requestcompress.New(encodings)
	}
}
