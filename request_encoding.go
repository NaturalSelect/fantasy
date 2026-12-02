package fantasy

// RequestEncoding identifies a Content-Encoding a provider can put on a JSON
// request body.
//
// Which encodings a server accepts is the server's business: see each
// provider's WithRequestCompression for what is known about it.
type RequestEncoding int

const (
	// RequestEncodingGzip is Content-Encoding: gzip.
	RequestEncodingGzip RequestEncoding = iota
	// RequestEncodingBrotli is Content-Encoding: br.
	RequestEncodingBrotli
	// RequestEncodingZstd is Content-Encoding: zstd.
	RequestEncodingZstd
	// RequestEncodingDeflate is Content-Encoding: deflate, the zlib format of
	// RFC 9110 rather than raw DEFLATE.
	RequestEncodingDeflate
	// RequestEncodingSnappy is Content-Encoding: snappy, in the block format
	// Prometheus remote write uses. It is not an IANA-registered encoding.
	RequestEncodingSnappy
)
