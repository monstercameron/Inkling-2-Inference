package domain

// MaxStoredThreadBytes keeps persisted conversations comfortably under the
// typical 5 MiB localStorage quota (UTF-16 storage doubles byte counts for
// non-ASCII text, so the budget is deliberately conservative).
const MaxStoredThreadBytes = 2_400_000

// CompactThreadsForStorage serialises threads for persistence. When the JSON
// exceeds maxBytes it strips inline image data (data URLs) from the oldest
// messages first, keeping the text of every conversation intact. It returns
// the serialised JSON and how many images were omitted.
func CompactThreadsForStorage(threads []Thread, maxBytes int) (string, int) {
	raw := MarshalThreads(threads)
	if len(raw) <= maxBytes {
		return raw, 0
	}
	// Work on a deep-enough copy so the in-memory conversation keeps its images.
	cp := make([]Thread, len(threads))
	for i, t := range threads {
		cp[i] = t
		cp[i].Messages = append([]ChatMessage(nil), t.Messages...)
	}
	type ref struct{ thread, msg int }
	var withImages []ref
	// Threads are stored newest-first; walk from the end (oldest) backwards.
	for ti := len(cp) - 1; ti >= 0; ti-- {
		for mi := range cp[ti].Messages {
			if len(cp[ti].Messages[mi].Images) > 0 {
				withImages = append(withImages, ref{ti, mi})
			}
		}
	}
	omitted := 0
	for _, r := range withImages {
		m := &cp[r.thread].Messages[r.msg]
		omitted += len(m.Images)
		m.Images = nil
		raw = MarshalThreads(cp)
		if len(raw) <= maxBytes {
			break
		}
	}
	return raw, omitted
}
