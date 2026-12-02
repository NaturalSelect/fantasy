package openai

import (
	"charm.land/fantasy"
)

// RequestEncoding identifies a Content-Encoding the compressor can put on a
// JSON request body. It is [fantasy.RequestEncoding].
type RequestEncoding = fantasy.RequestEncoding

// The encodings this package has always named. The others are
// [fantasy.RequestEncodingZstd], [fantasy.RequestEncodingDeflate] and
// [fantasy.RequestEncodingSnappy].
const (
	EncodingGzip   = fantasy.RequestEncodingGzip
	EncodingBrotli = fantasy.RequestEncodingBrotli
)

// WithRequestCompression compresses JSON request bodies, for servers that
// accept a Content-Encoding, using the encodings given, most preferred first.
// No encodings is equivalent to gzip alone.
//
// It is off by default, and the encoding is the caller's choice: every JSON
// request of at least a kilobyte is sent in the first encoding listed, whatever
// the endpoint. OpenAI documents only zstd, and only for POST /v1/responses;
// it does not document any encoding for Chat Completions. Many OpenAI
// compatible servers read no compressed body at all and answer 400.
//
// A 415 answer to a compressed body falls back to the next encoding, then to
// an uncompressed request, so a server that answers 415 for an encoding behaves
// exactly as it did before the option existed. The fallback deliberately
// matches only that status: a 400 can reject the parameters rather than the
// encoding, and a 429 or a 5xx can arrive after a request was served and
// charged, so replaying either would be a second request, not a fallback. The
// first encoding the server accepts is remembered, so the cascade is paid once
// per provider, not once per request.
//
// A body that would shrink by more than 100x is sent plain, because OpenAI
// answers such a request with 413.
//
// The wrapper never touches `Accept-Encoding`. Setting it by hand disables
// net/http's transparent response gunzipping, and this package has no
// decompressor to make up for that.
func WithRequestCompression(encodings ...RequestEncoding) Option {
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
func WithRequestCompressionLevel(encoding RequestEncoding, level string) Option {
	return func(o *options) {
		o.requestCompression.SetLevel(encoding, level)
	}
}
