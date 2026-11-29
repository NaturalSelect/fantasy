package openai

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
)

func redactedRequestDump(req *http.Request) (string, []byte) {
	const limit = 64 << 10
	const marker = "\n[truncated]"
	if req == nil || req.URL == nil {
		return "", nil
	}
	r := req.Clone(req.Context())
	r.URL = &url.URL{Scheme: req.URL.Scheme, Host: req.URL.Host, Path: req.URL.Path, RawPath: req.URL.RawPath}
	r.RequestURI = ""
	r.Host = r.URL.Host
	r.TransferEncoding = nil
	for key := range r.Header {
		switch http.CanonicalHeaderKey(key) {
		case "Content-Type", "Content-Length", "Content-Encoding", "Accept", "User-Agent":
		default:
			r.Header[key] = []string{"[REDACTED]"}
		}
	}
	headers, _ := httputil.DumpRequest(r, false)
	var src io.Reader = bytes.NewReader(headers)
	// NOTE: edit uploads contain private files, even if a caller overrides Content-Type.
	mediaType, _, _ := strings.Cut(r.Header.Get("Content-Type"), ";")
	isJSON := strings.EqualFold(strings.TrimSpace(mediaType), "application/json")
	if isJSON && !strings.HasSuffix(r.URL.Path, "/images/edits") && r.GetBody != nil {
		if body, err := r.GetBody(); err == nil {
			defer body.Close()
			src = io.MultiReader(src, body)
		}
	}
	dump, _ := io.ReadAll(io.LimitReader(src, limit+1))
	if len(dump) > limit {
		dump = append(dump[:limit-len(marker)], marker...)
	}
	return r.URL.String(), dump
}
