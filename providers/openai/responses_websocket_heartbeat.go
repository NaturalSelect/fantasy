package openai

import (
	"encoding/binary"
	"io"
	"net/http"
	"sync/atomic"

	"charm.land/fantasy"
	"github.com/charmbracelet/openai-go/option"
)

// NOTE: The SDK handles ping and pong on its own reader, without passing them to Recv.
type responsesSocketBody struct {
	io.ReadWriteCloser
	waiting atomic.Pointer[responsesSocketDecoder]

	header    [10]byte
	headerLen int
	remaining uint64
}

func (b *responsesSocketBody) wrapUpgrade(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	res, err := next(req)
	if err != nil || res == nil || res.StatusCode != http.StatusSwitchingProtocols {
		return res, err
	}
	if body, ok := res.Body.(io.ReadWriteCloser); ok {
		b.ReadWriteCloser = body
		res.Body = b
	}
	return res, nil
}

func (b *responsesSocketBody) Read(p []byte) (int, error) {
	n, err := b.ReadWriteCloser.Read(p)
	if b.sawHeartbeat(p[:n]) {
		if d := b.waiting.Load(); d != nil {
			fantasy.NoteStreamActivity(d.ctx)
		}
	}
	return n, err
}

// NOTE: RFC 6455 server frames are unmasked. Track boundaries across reads without buffering data frames.
func (b *responsesSocketBody) sawHeartbeat(p []byte) bool {
	const ping, pong = 0x89, 0x8a
	seen := false
	for len(p) > 0 {
		if b.remaining == 0 {
			b.header[b.headerLen] = p[0]
			b.headerLen++
			p = p[1:]
			if b.headerLen < 2 {
				continue
			}
			switch b.header[1] {
			case 126:
				if b.headerLen < 4 {
					continue
				}
				b.remaining = uint64(binary.BigEndian.Uint16(b.header[2:]))
			case 127:
				if b.headerLen < 10 {
					continue
				}
				b.remaining = binary.BigEndian.Uint64(b.header[2:])
			default:
				b.remaining = uint64(b.header[1])
			}
			b.headerLen = 0
		}
		n := min(b.remaining, uint64(len(p)))
		b.remaining -= n
		p = p[n:]
		if b.remaining == 0 && b.header[1] <= 125 && (b.header[0] == ping || b.header[0] == pong) {
			seen = true
		}
	}
	return seen
}
