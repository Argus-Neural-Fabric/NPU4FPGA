package workbench

import "sync"

// EventBus provides lightweight pub/sub messaging between decoupled workbench plugins.
type EventBus struct {
	mu   sync.RWMutex
	subs map[string][]func(any)
}

// NewEventBus creates a new EventBus.
func NewEventBus() *EventBus {
	return &EventBus{subs: make(map[string][]func(any))}
}

// Subscribe registers fn to receive payloads published on topic.
func (b *EventBus) Subscribe(topic string, fn func(any)) {
	if b == nil || fn == nil {
		return
	}
	b.mu.Lock()
	b.subs[topic] = append(b.subs[topic], fn)
	b.mu.Unlock()
}

// Publish broadcasts payload synchronously to all subscribers of topic.
func (b *EventBus) Publish(topic string, payload any) {
	if b == nil {
		return
	}
	b.mu.RLock()
	list := make([]func(any), len(b.subs[topic]))
	copy(list, b.subs[topic])
	b.mu.RUnlock()
	for _, fn := range list {
		fn(payload)
	}
}
