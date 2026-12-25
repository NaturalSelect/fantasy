// Package streamactivity tells a stream idle watchdog about response bytes the provider SDK would otherwise drop.
package streamactivity

import (
	"context"
	"io"
	"net/http"

	"charm.land/fantasy"
)

// NOTE: The SDK stream decoders skip SSE comment lines and ping events, so liveness has to be read off the wire.
func Middleware(req *http.Request, next func(*http.Request) (*http.Response, error)) (*http.Response, error) {
	res, err := next(req)
	if err != nil || res == nil || res.Body == nil {
		return res, err
	}
	// NOTE: Headers can arrive well before the first body bytes.
	fantasy.NoteStreamActivity(req.Context())
	res.Body = &body{ReadCloser: res.Body, ctx: req.Context()}
	return res, err
}

type body struct {
	io.ReadCloser
	ctx context.Context
}

func (b *body) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if n > 0 {
		fantasy.NoteStreamActivity(b.ctx)
	}
	return n, err
}
