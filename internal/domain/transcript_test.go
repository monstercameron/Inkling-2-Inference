package domain

import (
	"fmt"
	"testing"
)

func uniform(n int, h float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = h
	}
	return out
}

func TestWindowForScroll(t *testing.T) {
	p := uniform(1000, 100) // 100 000 px of transcript
	w := WindowForScroll(p, 50_000, 800, 400)
	// 49 600..51 200 px (viewport plus 400 px each side) covers turns 496..511.
	if w.Start != 496 || w.End != 512 {
		t.Fatalf("window %d..%d", w.Start, w.End)
	}
	if w.PadTop != 49_600 || w.PadBottom != float64(1000-512)*100 {
		t.Fatalf("pads %.0f/%.0f", w.PadTop, w.PadBottom)
	}
	if rendered := w.End - w.Start; rendered > 30 {
		t.Fatalf("rendered %d turns of 1000", rendered)
	}
	if w.PadTop+w.PadBottom+float64(w.End-w.Start)*100 != 100_000 {
		t.Fatal("padding plus rendered turns must equal the full height")
	}

	end := WindowForScroll(p, 100_000-800, 800, 400)
	if end.End != -1 || !end.AtEnd(1000) || end.PadBottom != 0 {
		t.Fatalf("window at the end should be open-ended: %+v", end)
	}
	if _, e := end.Resolve(uniform(1003, 100)).Span(1003); e != 1003 {
		t.Fatalf("open-ended window must follow appended turns: %d", e)
	}

	top := WindowForScroll(p, 0, 800, 400)
	if top.Start != 0 || top.PadTop != 0 {
		t.Fatalf("top: %+v", top)
	}
	if w := WindowForScroll(nil, 0, 800, 400); w.End != -1 {
		t.Fatalf("empty: %+v", w)
	}
	// Scrolled past the end (list shrank underneath): still renders the tail.
	if w := WindowForScroll(uniform(10, 100), 5000, 800, 0); w.Start != 9 || !w.AtEnd(10) {
		t.Fatalf("past end: %+v", w)
	}
}

func TestTurnPitchesEstimate(t *testing.T) {
	ids := []string{"a", "b", "c"}
	if p := TurnPitches(ids, nil); p[0] != DefaultTurnPitch {
		t.Fatalf("default: %v", p)
	}
	p := TurnPitches(ids, map[string]float64{"a": 100, "b": 300})
	if p[0] != 100 || p[1] != 300 || p[2] != 200 {
		t.Fatalf("estimate: %v", p)
	}
	if TurnOffset(p, 2) != 400 || TurnOffset(p, 99) != 600 {
		t.Fatal("offset")
	}
}

func TestIndexedGeometryMatchesLinearWindows(t *testing.T) {
	for _, pitch := range []float64{77, 88.5, 250.0 / 3} {
		pitches := uniform(171, pitch)
		for i := 0; i < len(pitches); i += 5 {
			pitches[i] = float64(37 + i)
		}
		g := IndexTurnPitches(pitches)
		for row := -1; row <= len(pitches)+1; row++ {
			top := TurnOffset(pitches, row)
			if g.Offset(row) != top {
				t.Fatalf("offset at %d differs", row)
			}
			for _, delta := range []float64{-0.25, 0, 0.25, 750} {
				for _, overscan := range []float64{0, 600} {
					want := WindowForScroll(pitches, top+delta, 840, overscan)
					if got := g.Window(top+delta, 840, overscan); got != want {
						t.Fatalf("row %d pitch %g: got %+v, want %+v", row, pitch, got, want)
					}
				}
			}
		}
		for _, w := range []TurnWindow{{Start: -8, End: 3}, {Start: 800, End: -1}, {Start: 90, End: 42}} {
			if got, want := g.Resolve(w), w.Resolve(pitches); got != want {
				t.Fatalf("resolve %+v: got %+v, want %+v", w, got, want)
			}
		}
	}
}

func TestScrollAnchorsRoundTrip(t *testing.T) {
	in := map[string]ScrollAnchor{
		"t1":    {TurnID: "m5", Offset: 42.5},
		"t2":    {AtEnd: true},
		"gone":  {TurnID: "m1"},
		"empty": {},
	}
	raw := EncodeScrollAnchors(in, func(id string) bool { return id != "gone" })
	out := DecodeScrollAnchors(raw)
	if len(out) != 2 || out["t1"] != in["t1"] || !out["t2"].AtEnd {
		t.Fatalf("round trip: %s → %+v", raw, out)
	}
	if !in["t1"].Restores() || in["t2"].Restores() {
		t.Fatal("Restores")
	}
	if len(DecodeScrollAnchors("{not json")) != 0 {
		t.Fatal("bad input")
	}
	many := map[string]ScrollAnchor{}
	for i := 0; i < MaxScrollAnchors+50; i++ {
		many[fmt.Sprintf("x%04d", i)] = ScrollAnchor{AtEnd: i%2 == 0, TurnID: "m"}
	}
	kept := DecodeScrollAnchors(EncodeScrollAnchors(many, nil))
	if len(kept) != MaxScrollAnchors {
		t.Fatalf("cap: %d", len(kept))
	}
	mid := 0
	for _, a := range kept {
		if !a.AtEnd {
			mid++
		}
	}
	if mid != (MaxScrollAnchors+50)/2 {
		t.Fatalf("mid-thread positions should be kept first: %d", mid)
	}
}
