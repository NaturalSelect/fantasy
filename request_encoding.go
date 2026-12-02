package fantasy

// RequestEncoding identifies a Content-Encoding a provider can put on a JSON
// request body.
//
// Which encodings a server accepts is the server's business: see each
// provider's WithRequestCompression for what is known about it. Each encoding
// documents the compression levels its provider's WithRequestCompressionLevel
// accepts, as strings in the encoding's own terms.
type RequestEncoding int

const (
	// RequestEncodingGzip is Content-Encoding: gzip. Levels are "1" to "9"
	// and the default is "6".
	RequestEncodingGzip RequestEncoding = iota
	// RequestEncodingBrotli is Content-Encoding: br. Levels are "0" to "11"
	// and the default is "4".
	RequestEncodingBrotli
	// RequestEncodingZstd is Content-Encoding: zstd. Levels are "fastest",
	// "default", "better" and "best", compared without regard to case, and
	// the default is "default", about zstd -3. Numeric zstd levels are not
	// accepted.
	RequestEncodingZstd
	// RequestEncodingDeflate is Content-Encoding: deflate, the zlib format of
	// RFC 9110 rather than raw DEFLATE. Levels are "1" to "9" and the default
	// is "6".
	RequestEncodingDeflate
	// RequestEncodingSnappy is Content-Encoding: snappy, in the block format
	// Prometheus remote write uses. It is not an IANA-registered encoding and
	// has no levels.
	RequestEncodingSnappy
)
