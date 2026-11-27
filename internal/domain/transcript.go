package domain

import (
	"encoding/json"
	"math"
	"sort"
)

// Transcript virtualization and scroll memory.
//
// Chat turns have wildly different heights (a one-line reply, a table, an
// applet), so the transcript windows over measured heights instead of a fixed
// row height: turns near the viewport are rendered, the rest are represented
// by padding. Turns not measured yet use the average measured height.

// VirtualizeAfterTurns is the transcript length above which turns are windowed.
const VirtualizeAfterTurns = 40

// DefaultTurnPitch is the assumed height (px, including the gap below) of a
// turn that has never been measured, before any turn has been.
const DefaultTurnPitch = 180.0

// TurnWindow is the half-open range of rendered turns and the padding that
// stands in for the turns above and below it. End < 0 means "through the last
// turn", so a window that reaches the end keeps following appended turns.
type TurnWindow struct {
	Start, End        int
	PadTop, PadBottom float64
}

// Span is the concrete [start, end) of rendered turns out of n.
func (w TurnWindow) Span(n int) (start, end int) {
	end = w.End
	if end < 0 || end > n {
		end = n
	}
	return min(max(w.Start, 0), end), end
}

// Resolve clamps w to the turns in pitches and recomputes its padding; an
// open-ended window stays open-ended.
func (w TurnWindow) Resolve(pitches []float64) TurnWindow {
	start, end := w.Span(len(pitches))
	n := len(pitches)
	out := TurnWindow{Start: start, End: end}
	if w.End < 0 {
		out.End = -1
	}
	for i := 0; i < start; i++ {
		out.PadTop += pitches[i]
	}
	for i := end; i < n; i++ {
		out.PadBottom += pitches[i]
	}
	return out
}

// AtEnd reports whether the window reaches the last turn.
func (w TurnWindow) AtEnd(n int) bool { return w.End < 0 || w.End >= n }

// TurnPitches returns each turn's height: measured when known, otherwise the
// average of the measured ones (or DefaultTurnPitch).
func TurnPitches(ids []string, measured map[string]float64) []float64 {
	est, count := 0.0, 0
	for _, h := range measured {
		if h > 0 {
			est += h
			count++
		}
	}
	if count > 0 {
		est /= float64(count)
	} else {
		est = DefaultTurnPitch
	}
	out := make([]float64, len(ids))
	for i, id := range ids {
		if h := measured[id]; h > 0 {
			out[i] = h
		} else {
			out[i] = est
		}
	}
	return out
}

// TurnOffset is the distance from the top of the transcript to turn index.
func TurnOffset(pitches []float64, index int) float64 {
	y := 0.0
	for i := 0; i < index && i < len(pitches); i++ {
		y += pitches[i]
	}
	return y
}

// WindowForScroll is the window covering the viewport [scrollTop,
// scrollTop+viewport) plus overscan pixels on each side. A window that
// reaches the last turn is open-ended (End = -1).
func WindowForScroll(pitches []float64, scrollTop, viewport, overscan float64) TurnWindow {
	n := len(pitches)
	if n == 0 {
		return TurnWindow{End: -1}
	}
	lo, hi := scrollTop-overscan, scrollTop+viewport+overscan
	start, end, y := n-1, n, 0.0
	found := false
	for i, h := range pitches {
		if !found && y+h > lo {
			start, found = i, true
		}
		if y >= hi {
			end = i
			break
		}
		y += h
	}
	if end <= start {
		end = min(start+1, n)
	}
	w := TurnWindow{Start: start, End: end}
	if end == n {
		w.End = -1
	}
	return w.Resolve(pitches)
}

// TurnGeometry indexes one immutable set of positive row pitches. Prefix
// offsets preserve the addition order used by TurnOffset and WindowForScroll.
type TurnGeometry struct {
	pitches  []float64
	offsets  []float64
	integral bool
}

func IndexTurnPitches(pitches []float64) *TurnGeometry {
	g := &TurnGeometry{pitches: pitches, offsets: make([]float64, len(pitches)+1), integral: true}
	for i, h := range pitches {
		g.offsets[i+1] = g.offsets[i] + h
		if h != math.Trunc(h) {
			g.integral = false
		}
	}
	g.integral = g.integral && g.offsets[len(pitches)] < 1<<53
	return g
}

func (g *TurnGeometry) Offset(row int) float64 {
	return g.offsets[min(max(row, 0), len(g.pitches))]
}

func (g *TurnGeometry) Resolve(w TurnWindow) TurnWindow {
	n := len(g.pitches)
	start, end := w.Span(n)
	w.Start, w.PadTop, w.PadBottom = start, g.offsets[start], 0
	if w.End >= 0 {
		w.End = end
	} else {
		w.End = -1
	}
	if end < n {
		if g.integral {
			w.PadBottom = g.offsets[n] - g.offsets[end]
		} else {
			// Estimated rows can have fractional heights. Preserve the forward
			// sum so half-pixel padding rounds exactly as it did before indexing.
			w.PadBottom = TurnOffset(g.pitches[end:], n-end)
		}
	}
	return w
}

func (g *TurnGeometry) Window(scrollTop, viewport, overscan float64) TurnWindow {
	n := len(g.pitches)
	if n == 0 {
		return TurnWindow{End: -1}
	}
	lo, hi := scrollTop-overscan, scrollTop+viewport+overscan
	if hi < lo {
		return WindowForScroll(g.pitches, scrollTop, viewport, overscan)
	}
	start := min(n-1, sort.Search(n, func(i int) bool { return g.offsets[i+1] > lo }))
	end := sort.Search(n, func(i int) bool { return g.offsets[i] >= hi })
	end = max(end, start+1)
	if end == n {
		end = -1
	}
	return g.Resolve(TurnWindow{Start: start, End: end})
}

// ScrollAnchor remembers where a reader was in a thread: the turn at the top
// of the viewport and how far (px) it was scrolled past, or that they were
// following the end. Turn-relative, so it survives virtualization and
// different screen sizes.
type ScrollAnchor struct {
	TurnID string  `json:"t,omitempty"`
	Offset float64 `json:"o,omitempty"`
	AtEnd  bool    `json:"e,omitempty"`
}

// Restores reports whether opening the thread should restore a position
// rather than start at the end.
func (a ScrollAnchor) Restores() bool { return a.TurnID != "" && !a.AtEnd }

// MaxScrollAnchors bounds the stored positions.
const MaxScrollAnchors = 500

// DecodeScrollAnchors reads stored positions; bad input yields an empty map.
func DecodeScrollAnchors(raw string) map[string]ScrollAnchor {
	out := map[string]ScrollAnchor{}
	if raw != "" {
		_ = json.Unmarshal([]byte(raw), &out)
	}
	return out
}

// EncodeScrollAnchors stores positions for threads that still exist (keep),
// at most MaxScrollAnchors, dropping following-the-end entries first since
// "at the end" is also the default.
func EncodeScrollAnchors(anchors map[string]ScrollAnchor, keep func(threadID string) bool) string {
	ids := make([]string, 0, len(anchors))
	for id, a := range anchors {
		if keep == nil || keep(id) {
			if a.TurnID != "" || a.AtEnd {
				ids = append(ids, id)
			}
		}
	}
	if len(ids) > MaxScrollAnchors {
		sort.Slice(ids, func(i, j int) bool {
			ai, aj := anchors[ids[i]], anchors[ids[j]]
			if ai.AtEnd != aj.AtEnd {
				return !ai.AtEnd
			}
			return ids[i] < ids[j]
		})
		ids = ids[:MaxScrollAnchors]
	}
	out := make(map[string]ScrollAnchor, len(ids))
	for _, id := range ids {
		out[id] = anchors[id]
	}
	raw, _ := json.Marshal(out)
	return string(raw)
}
