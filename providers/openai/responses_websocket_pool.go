package openai

import (
	"net/http"
	"slices"
	"sync"
	"time"

	"github.com/charmbracelet/openai-go/responses"
)

const (
	responsesSocketIdleTimeout = 5 * time.Minute
	// NOTE: The service ends a connection after 60 minutes, so retire it earlier.
	responsesSocketMaxAge  = 55 * time.Minute
	responsesSocketMaxIdle = 4
)

// NOTE: A connection serves one response at a time and is in the pool only while idle.
type responsesSocketPool struct {
	idleTimeout time.Duration
	maxAge      time.Duration
	maxIdle     int

	mu sync.Mutex
	// NOTE: Least recently used first.
	idle []*responsesSocket
}

func newResponsesSocketPool() *responsesSocketPool {
	return &responsesSocketPool{
		idleTimeout: responsesSocketIdleTimeout,
		maxAge:      responsesSocketMaxAge,
		maxIdle:     responsesSocketMaxIdle,
	}
}

type responsesSocket struct {
	connection *responses.ResponseConnection
	body       responsesSocketBody
	handshake  *http.Response
	// NOTE: Per-call headers travel in the handshake only, so they pin the connection.
	handshakeKey string
	openedAt     time.Time
	idleTimer    *time.Timer
	chain        responsesChain
	// NOTE: Stops continuing on a server that does not keep the cache.
	continuationRefused bool
}

func (s *responsesSocket) expired(maxAge time.Duration) bool {
	return time.Since(s.openedAt) >= maxAge
}

func closeInBackground(socket *responsesSocket) {
	go func() { _ = socket.connection.Close() }()
}

// NOTE: A connection that can continue the conversation comes with only the input new to it.
func (p *responsesSocketPool) take(handshakeKey, model string, input responses.ResponseInputParam, digests []inputItemDigest) (*responsesSocket, responses.ResponseInputParam) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closeExpired()

	pick := -1
	var added responses.ResponseInputParam
	for i := len(p.idle) - 1; i >= 0; i-- {
		socket := p.idle[i]
		if socket.handshakeKey != handshakeKey {
			continue
		}
		if rest, ok := socket.chain.continuedBy(model, input, digests); ok {
			pick, added = i, rest
			break
		}
		if pick < 0 && socket.chain.responseID == "" {
			pick = i
		}
	}
	if pick < 0 && len(p.idle) >= p.maxIdle {
		pick = slices.IndexFunc(p.idle, func(socket *responsesSocket) bool { return socket.handshakeKey == handshakeKey })
	}
	if pick < 0 {
		return nil, nil
	}

	socket := p.idle[pick]
	p.idle = slices.Delete(p.idle, pick, pick+1)
	socket.idleTimer.Stop()
	return socket, added
}

func (p *responsesSocketPool) closeExpired() {
	p.idle = slices.DeleteFunc(p.idle, func(socket *responsesSocket) bool {
		if !socket.expired(p.maxAge) {
			return false
		}
		socket.idleTimer.Stop()
		closeInBackground(socket)
		return true
	})
}

func (p *responsesSocketPool) put(socket *responsesSocket) {
	if socket.expired(p.maxAge) {
		closeInBackground(socket)
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	socket.idleTimer = time.AfterFunc(p.idleTimeout, func() { p.expire(socket) })
	p.idle = append(p.idle, socket)
	if len(p.idle) > p.maxIdle {
		evicted := p.idle[0]
		p.idle = p.idle[1:]
		evicted.idleTimer.Stop()
		closeInBackground(evicted)
	}
}

func (p *responsesSocketPool) expire(socket *responsesSocket) {
	p.mu.Lock()
	i := slices.Index(p.idle, socket)
	if i >= 0 {
		p.idle = slices.Delete(p.idle, i, i+1)
	}
	p.mu.Unlock()
	if i >= 0 {
		closeInBackground(socket)
	}
}
