package anthropic

import (
	"charm.land/fantasy"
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
		o.requestCompression.Enable(encodings)
	}
}

// WithRequestCompressionLevel sets the compression level for one encoding. The
// levels each encoding accepts are documented on [fantasy.RequestEncoding];
// without this option an encoding uses its default level.
//
// A level the encoding does not accept makes New return an error, whether or
// not compression is enabled and whether or not the encoding is among those
// listed in [WithRequestCompression]. This option alone does not enable
// compression, and it may come before or after [WithRequestCompression]. When
// an encoding is given a level more than once, the last one wins.
func WithRequestCompressionLevel(encoding fantasy.RequestEncoding, level string) Option {
	return func(o *options) {
		o.requestCompression.SetLevel(encoding, level)
	}
}
