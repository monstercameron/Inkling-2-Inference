package e2e

import (
	"strconv"
	"strings"
	"testing"
	"time"
)

// Rows share one interaction language: a state-layer wash on hover, a
// darker wash and a small push on press, and lists rise in staggered.
func TestInteractionStatesAndListEntrance(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "first thread for the list")
	waitVisible(t, p.Locator(".msg-assistant .msg-actions"), "reply")
	click(t, p.Locator("#sidebar button.btn-new"), "new conversation")

	row := p.Locator("#sidebar .thread-link").First()
	waitVisible(t, row, "thread row")
	after := func() string {
		return evalString(t, p, `() => getComputedStyle(document.querySelector('#sidebar .thread-link'), '::after').backgroundColor`)
	}
	if bg := after(); bg != "rgba(0, 0, 0, 0)" {
		t.Fatalf("state layer visible at rest: %s", bg)
	}
	if err := row.Hover(); err != nil {
		t.Fatal(err)
	}
	time.Sleep(250 * time.Millisecond)
	hover := after()
	if hover == "rgba(0, 0, 0, 0)" {
		t.Fatal("hovering a row shows no state layer")
	}

	box, err := row.BoundingBox()
	if err != nil || box == nil {
		t.Fatalf("row box: %v", err)
	}
	if err := p.Mouse().Down(); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	press := after()
	scale := evalString(t, p, `() => { const m = new DOMMatrix(getComputedStyle(document.querySelector('#sidebar .thread-link')).transform); return String(m.a); }`)
	_ = p.Mouse().Up()
	if press == hover || press == "rgba(0, 0, 0, 0)" {
		t.Fatalf("press wash %s should differ from hover %s", press, hover)
	}
	if v, _ := strconv.ParseFloat(scale, 64); v >= 1 || v < 0.95 {
		t.Fatalf("pressed row scale %s, want a subtle push (--press-scale-row)", scale)
	}

	// Lists enter staggered: the second item starts one step after the first.
	anim := evalString(t, p, `() => { const li = document.querySelectorAll('#sidebar .thread-list > li');
		const a = getComputedStyle(li[0]), b = getComputedStyle(li[1]);
		return a.animationName + ' ' + a.animationDelay + ' ' + b.animationDelay; }`)
	if !strings.HasPrefix(anim, "list-in 0s ") || strings.HasSuffix(anim, " 0s") {
		t.Fatalf("thread list entrance: %q", anim)
	}
	s.AssertNoRuntimeErrors()
}
