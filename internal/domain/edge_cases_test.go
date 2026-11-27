package domain

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestSanitizeTitleUnicodeAndBoundaryEdgeCases(t *testing.T) {
	// Multibyte UTF-8 titles (>48 runes) must never split mid-codepoint.
	cjk := "🚀 " + strings.Repeat("日本語テスト", 12) // 74 runes, >200 bytes
	got := SanitizeTitle("  \"" + cjk + "\"\nwith newline  ")
	if !utf8.ValidString(got) {
		t.Fatalf("SanitizeTitle produced invalid UTF-8: %q", got)
	}
	if !strings.HasSuffix(got, "…") {
		t.Fatalf("expected ellipsis on truncated title, got %q", got)
	}
	if len([]rune(got)) > 49 {
		t.Fatalf("expected at most 48 runes + ellipsis, got %d runes: %q", len([]rune(got)), got)
	}

	// Exact 48-rune multibyte string must NOT be truncated (even though byte length > 48).
	exact48 := strings.Repeat("é", 48)
	if got := SanitizeTitle(exact48); got != exact48 {
		t.Fatalf("48-rune multibyte title was unnecessarily truncated: %q", got)
	}

	// Quotes-only and whitespace-only titles fall back to default.
	for _, blank := range []string{"", "   \n\t ", `"""`, "''", "```"} {
		if got := SanitizeTitle(blank); got != "New conversation" {
			t.Errorf("SanitizeTitle(%q) = %q, want New conversation", blank, got)
		}
	}
}

func TestTranscriptVirtualizationAndScrollAnchorEdgeCases(t *testing.T) {
	// Empty pitches return open-ended window cleanly for both linear and indexed paths.
	if w := WindowForScroll(nil, 100, 600, 200); w.Start != 0 || w.End != -1 || w.PadTop != 0 || w.PadBottom != 0 {
		t.Fatalf("empty WindowForScroll: %+v", w)
	}
	emptyGeo := IndexTurnPitches(nil)
	if w := emptyGeo.Window(100, 600, 200); w.Start != 0 || w.End != -1 {
		t.Fatalf("empty TurnGeometry.Window: %+v", w)
	}
	if emptyGeo.Offset(-5) != 0 || emptyGeo.Offset(99) != 0 {
		t.Fatalf("empty TurnGeometry.Offset out-of-bounds failed")
	}

	// TurnWindow.Span clamps negative start, inverted bounds, and oversized end.
	if s, e := (TurnWindow{Start: -5, End: 100}).Span(10); s != 0 || e != 10 {
		t.Fatalf("Span clamp failed: %d..%d", s, e)
	}
	if s, e := (TurnWindow{Start: 8, End: 3}).Span(10); s != 3 || e != 3 {
		t.Fatalf("Span inverted clamp failed: %d..%d", s, e)
	}

	// Fractional pitches: TurnGeometry.Window matches WindowForScroll across boundary scrolls.
	pitches := TurnPitches(
		[]string{"t1", "t2", "t3", "t4", "t5"},
		map[string]float64{"t1": 100.5, "t3": 250.25, "bad": -10},
	)
	geo := IndexTurnPitches(pitches)
	for _, tc := range []struct{ scroll, vp, over float64 }{
		{-500, 300, 50},   // scrolled above top
		{0, 200, 0},       // exact top, zero overscan
		{250, 150, 25},    // middle fractional range
		{99999, 400, 100}, // scrolled far past bottom
		{200, -100, -50},  // hi < lo fallback
	} {
		want := WindowForScroll(pitches, tc.scroll, tc.vp, tc.over)
		got := geo.Window(tc.scroll, tc.vp, tc.over)
		if got != want {
			t.Errorf("scroll=%v vp=%v over=%v: geo=%+v want=%+v", tc.scroll, tc.vp, tc.over, got, want)
		}
	}

	// DecodeScrollAnchors tolerates empty & corrupt JSON.
	if m := DecodeScrollAnchors(""); m == nil || len(m) != 0 {
		t.Fatalf("expected empty non-nil map for blank anchors, got %v", m)
	}
	if m := DecodeScrollAnchors("{corrupt"); m == nil || len(m) != 0 {
		t.Fatalf("expected empty non-nil map for corrupt anchors, got %v", m)
	}

	// EncodeScrollAnchors caps at MaxScrollAnchors, dropping AtEnd entries before pinned ones.
	anchors := make(map[string]ScrollAnchor, MaxScrollAnchors+20)
	for i := 0; i < 10; i++ {
		anchors[fmt.Sprintf("pinned_%03d", i)] = ScrollAnchor{TurnID: "m5", Offset: 42, AtEnd: false}
	}
	for i := 0; i < MaxScrollAnchors+10; i++ {
		anchors[fmt.Sprintf("tail_%04d", i)] = ScrollAnchor{TurnID: "m1", AtEnd: true}
	}
	anchors["empty_ignored"] = ScrollAnchor{}
	encoded := EncodeScrollAnchors(anchors, func(id string) bool { return id != "tail_0000" })
	decoded := DecodeScrollAnchors(encoded)
	if len(decoded) != MaxScrollAnchors {
		t.Fatalf("expected encoded anchors capped at %d, got %d", MaxScrollAnchors, len(decoded))
	}
	if _, kept := decoded["tail_0000"]; kept {
		t.Fatal("filtered-out thread anchor was kept")
	}
	for i := 0; i < 10; i++ {
		key := fmt.Sprintf("pinned_%03d", i)
		if a, ok := decoded[key]; !ok || !a.Restores() {
			t.Fatalf("pinned anchor %s was dropped under cap: %+v", key, a)
		}
	}
}

func TestMarkdownAndAppletHeadInjectionEdgeCases(t *testing.T) {
	// Horizontal rules, 3-digit ordered list vs 4-digit non-list, aligned GFM table, and inline styles.
	md := strings.Join([]string{
		"---",
		"* * *",
		"999. max three-digit list item",
		"1000. four-digit paragraph not list",
		"",
		"| Name | Score |",
		"|:-----|------:|",
		"| Ada  | 100   |",
		"",
		"Mix **bold** *italic* ~~strike~~ `code` [go](https://go.dev).",
	}, "\r\n")
	blocks := ParseMarkdown(md)
	hasHR, hasList, hasTable := false, false, false
	for _, b := range blocks {
		switch b.Kind {
		case BlockHR:
			hasHR = true
		case BlockList:
			hasList = true
			if !b.Ordered || len(b.Items) != 1 {
				t.Fatalf("expected 1 ordered list item (999.), got %+v", b)
			}
		case BlockTable:
			hasTable = true
			if len(b.Headers) != 2 || len(b.Rows) != 1 || b.Rows[0][0] != "Ada" || b.Rows[0][1] != "100" {
				t.Fatalf("unexpected table parse: %+v", b)
			}
		}
	}
	if !hasHR || !hasList || !hasTable {
		t.Fatalf("expected HR, ordered list, and table in parsed blocks: %+v", blocks)
	}

	// injectIntoHead handles <head attr>, <html> without <head>, <!doctype> alone, and plain fragments.
	if got := injectIntoHead(`<html lang="en"><head data-x="1"><title>A</title></head></html>`, "<S/>"); !strings.Contains(got, `<head data-x="1"><S/><title>`) {
		t.Fatalf("head-with-attr injection failed: %s", got)
	}
	if got := injectIntoHead(`<!doctype html><html><body>hi</body></html>`, "<S/>"); !strings.Contains(got, `<html><S/><body>`) {
		t.Fatalf("html-without-head injection failed: %s", got)
	}
	if got := injectIntoHead(`<!DOCTYPE html><div>hi</div>`, "<S/>"); !strings.HasPrefix(got, `<!DOCTYPE html><S/><div>`) {
		t.Fatalf("doctype-only injection failed (would cause quirks mode): %s", got)
	}
	if got := injectIntoHead(`<div>plain</div>`, "<S/>"); got != `<S/><div>plain</div>` {
		t.Fatalf("plain fragment injection failed: %s", got)
	}
}

func TestSyncTieBreakersAndThreadsEqualEdgeCases(t *testing.T) {
	// Equal UpdatedAt and equal message count prefers remote for cross-device convergence.
	local := []Thread{
		{ID: "", UpdatedAt: 999, Messages: []ChatMessage{{ID: "x", Role: "user", Content: "ignored"}}},
		{ID: "t1", Title: "Local", CreatedAt: 10, UpdatedAt: 100, Messages: []ChatMessage{{ID: "m1", Role: "user", Content: "a"}}},
		{ID: "t_b", Title: "B", CreatedAt: 50, UpdatedAt: 200, Messages: []ChatMessage{{ID: "m2", Role: "user", Content: "b"}}},
		{ID: "t_a", Title: "A", CreatedAt: 50, UpdatedAt: 200, Messages: []ChatMessage{{ID: "m3", Role: "user", Content: "c"}}},
	}
	remote := []Thread{
		{ID: "", UpdatedAt: 999, Messages: []ChatMessage{{ID: "x", Role: "user", Content: "ignored"}}},
		{ID: "t_empty", UpdatedAt: 999},
		{ID: "t1", Title: "Remote", CreatedAt: 10, UpdatedAt: 100, Messages: []ChatMessage{{ID: "m1", Role: "user", Content: "a"}}},
	}
	got := MergeSyncedThreads(local, remote, []string{""}, nil, false)
	if len(got) != 3 {
		t.Fatalf("expected 3 valid threads, got %d: %+v", len(got), got)
	}
	// Deterministic ordering: UpdatedAt DESC -> CreatedAt DESC -> ID ASC.
	if got[0].ID != "t_a" || got[1].ID != "t_b" || got[2].ID != "t1" {
		t.Fatalf("unexpected tie-break order: %s, %s, %s", got[0].ID, got[1].ID, got[2].ID)
	}
	if got[2].Title != "Remote" {
		t.Fatalf("expected remote to win equal UpdatedAt + message count tie, got %q", got[2].Title)
	}

	// ThreadsEqual catches header flag differences and length differences.
	a := []Thread{{ID: "t1", UpdatedAt: 1, Archived: false}}
	b := []Thread{{ID: "t1", UpdatedAt: 1, Archived: true}}
	if ThreadsEqual(a, b) || ThreadsEqual(a, nil) {
		t.Fatal("ThreadsEqual failed to detect archived flag or length difference")
	}
}

func TestWakeGateResamplingPrerollWrapAndHangoverEdgeCases(t *testing.T) {
	// 48 kHz -> 16 kHz (3x downsampling). Feed > WakeMaxPrerollFrames silent frames to wrap ring buffer.
	gate := NewWakeGate(48000)
	frameSamples48k := WakeFrameSamples * 3
	silence := make([]float32, frameSamples48k)
	for i := 0; i < WakeMaxPrerollFrames+4; i++ {
		if evs := gate.Process(silence); len(evs) != 0 {
			t.Fatalf("silent frame %d unexpectedly emitted events: %d", i, len(evs))
		}
	}

	// Loud frame opens gate and flushes exactly WakeMaxPrerollFrames preroll frames + 1 trigger frame.
	loud := make([]float32, frameSamples48k)
	for i := range loud {
		loud[i] = float32(0.5 * math.Sin(float64(i)*0.1))
	}
	openEvs := gate.Process(loud)
	wantOpenLen := 1 + WakeMaxPrerollFrames + 1
	if len(openEvs) != wantOpenLen || openEvs[0].Type != "gate_open" {
		t.Fatalf("expected %d events (gate_open + %d preroll + trigger), got %d", wantOpenLen, WakeMaxPrerollFrames, len(openEvs))
	}

	// Feed WakeHangoverFrames silent frames; only the final frame should emit "silence".
	sawSilence := false
	for i := 0; i < WakeHangoverFrames; i++ {
		evs := gate.Process(silence)
		for _, e := range evs {
			if e.Type == "silence" {
				if i != WakeHangoverFrames-1 {
					t.Fatalf("silence emitted early at hangover frame %d", i)
				}
				sawSilence = true
			}
		}
	}
	if !sawSilence {
		t.Fatal("expected silence event after WakeHangoverFrames quiet frames")
	}
}

func TestReminderClampingDurationsAndStaleGenerationEdgeCases(t *testing.T) {
	// Duration formatting across minute and hour boundaries.
	cases := []struct {
		sec  float64
		want string
	}{
		{0.1, "1s"},
		{59.4, "59s"},
		{60, "1m"},
		{61, "1m 1s"},
		{3600, "1h"},
		{3660, "1h 1m"},
	}
	for _, c := range cases {
		if got := FormatReminderDuration(c.sec); got != c.want {
			t.Errorf("FormatReminderDuration(%v) = %q, want %q", c.sec, got, c.want)
		}
	}

	// Delay clamping at min (1s) and max (86400s), plus stale generation guard.
	var fired []ScheduledReminder
	rm := NewReminderManager(func(rem ScheduledReminder, _ time.Time) {
		fired = append(fired, rem)
	})
	var callbacks []func()
	rm.afterFunc = func(_ time.Duration, fn func()) reminderTimer {
		callbacks = append(callbacks, fn)
		return &noopTimer{}
	}

	shortRem, err := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "Quick", DelaySeconds: 0.2})
	if err != nil || shortRem.DelaySeconds != MinReminderDelaySeconds {
		t.Fatalf("expected clamp to MinReminderDelaySeconds, got %+v err=%v", shortRem, err)
	}
	longRem, err := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "Long", DelaySeconds: 999999})
	if err != nil || longRem.DelaySeconds != MaxReminderDelaySeconds {
		t.Fatalf("expected clamp to MaxReminderDelaySeconds, got %+v err=%v", longRem, err)
	}

	// Update shortRem so its generation increments; firing the stale callback must be a no-op.
	newDelay := 30.0
	if _, err := rm.Update(UpdateReminderRequest{ID: shortRem.ID, DelaySeconds: &newDelay}); err != nil {
		t.Fatalf("Update failed: %v", err)
	}
	callbacks[0]() // stale gen callback for shortRem
	if len(fired) != 0 {
		t.Fatalf("stale reminder callback fired unexpectedly: %+v", fired)
	}
	callbacks[len(callbacks)-1]() // active gen callback for shortRem
	if len(fired) != 1 || fired[0].ID != shortRem.ID {
		t.Fatalf("expected active callback to fire once, got %+v", fired)
	}
	rm.CancelThread("t1")
}

type noopTimer struct{}

func (*noopTimer) Stop() bool { return true }
