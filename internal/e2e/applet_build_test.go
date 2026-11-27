package e2e

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

// While an applet's code streams, its card shows the code flowing in under a
// blur with a spinner (not an empty frame); repeated tool failures collapse
// into one readable card.
func TestAppletBuildStateAndToolErrorCards(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if err := p.EmulateMedia(playwright.PageEmulateMediaOptions{ColorScheme: playwright.ColorSchemeDark}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "build-applet for me")
	shot := func(name string) {
		if dir := os.Getenv("SHOT_DIR"); dir != "" {
			_, _ = p.Screenshot(playwright.PageScreenshotOptions{Path: playwright.String(filepath.Join(dir, name+".png"))})
		}
	}

	building := p.Locator(".applet.is-building")
	waitVisible(t, building, "building card")
	waitVisible(t, building.Locator(".build-spinner"), "spinner")
	if n, _ := building.Locator("iframe").Count(); n != 0 {
		t.Fatal("a half-written applet must not be previewed")
	}
	// The code flows in: more lines appear while it builds.
	first, _ := building.Locator(".build-line").Count()
	time.Sleep(700 * time.Millisecond)
	shot("applet-building")
	later, _ := building.Locator(".build-line").Count()
	if later <= first && first < buildTailLinesForTest {
		t.Fatalf("code is not flowing in: %d then %d lines", first, later)
	}
	if blur := evalString(t, p, `() => getComputedStyle(document.querySelector('.applet-build-code')).filter`); blur == "none" {
		t.Fatal("building code should be blurred")
	}

	// Finished: the real preview replaces the building card.
	waitVisible(t, p.Locator(".msg-assistant .applet-frame"), "applet preview")
	// The first reply must not move the composer above the conversation.
	if first := evalString(t, p, `() => document.querySelector('.chat-layout').firstElementChild.id`); first != "chat-scroll" {
		t.Fatalf("chat layout starts with #%s; the transcript must stay above the composer", first)
	}
	if n, _ := p.Locator(".applet.is-building").Count(); n != 0 {
		t.Fatal("building card still shown after the code finished")
	}

	// The two identical preset failures are one card with a ×2 count.
	cards := p.Locator(".tool-run.is-card")
	if n, _ := cards.Count(); n != 1 {
		t.Fatalf("%d error cards; identical failures should collapse into one", n)
	}
	if c, _ := cards.Locator(".tool-run-count [aria-hidden=true]").InnerText(); c != "×"+strconv.Itoa(2) {
		t.Fatalf("repeat count %q", c)
	}
	if name, _ := cards.Locator(".tool-run-name").InnerText(); name != "Applet preset source" {
		t.Fatalf("tool name %q", name)
	}
	time.Sleep(400 * time.Millisecond)
	shot("applet-done")
	for _, e := range s.ConsoleErrors() {
		if !strings.Contains(e, "status of 404") && !strings.Contains(e, "status of 405") {
			t.Fatalf("console error: %s", e)
		}
	}
}

const buildTailLinesForTest = 18

// A full-page app (own background, 100vh centering, taller than any fixed
// frame) blends into the reply: transparent, sized to its content, no inner
// scrolling, and it settles instead of chasing its own viewport.
func TestAppletBlendsAndSizesToContent(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if err := p.EmulateMedia(playwright.PageEmulateMediaOptions{ColorScheme: playwright.ColorSchemeDark}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "calc-applet please")
	frame := p.Locator(".msg-assistant iframe.applet-frame")
	waitVisible(t, frame, "applet frame")
	WaitUntil(t, 6*time.Second, "frame sized to its content", func() bool {
		v, _ := frame.GetAttribute("data-sized")
		return v == "1"
	})
	time.Sleep(1200 * time.Millisecond) // let any runaway growth show itself
	h1 := toNum(evalString2(t, p, `() => document.querySelector('.msg-assistant iframe.applet-frame').offsetHeight`))
	time.Sleep(800 * time.Millisecond)
	h2 := toNum(evalString2(t, p, `() => document.querySelector('.msg-assistant iframe.applet-frame').offsetHeight`))
	// 120 screen + 5×86 keys + gaps/padding ≈ 700 px of content.
	if h1 < 600 || h1 > 900 || h1 != h2 {
		t.Fatalf("frame height %.0f then %.0f; want the content's height (~700) and stable", h1, h2)
	}
	box := evalString(t, p, `() => { const f = document.querySelector('.applet:not(.is-building)'); const cs = getComputedStyle(f);
		return cs.borderTopWidth + ' ' + cs.backgroundColor + ' ' + cs.overflow; }`)
	if box != "0px rgba(0, 0, 0, 0) visible" {
		t.Fatalf("applet still sits in a box: %s", box)
	}
	inner := p.FrameLocator(".msg-assistant iframe.applet-frame")
	bg, err := inner.Locator("body").Evaluate(`b => getComputedStyle(b).backgroundImage + '|' + getComputedStyle(document.documentElement).colorScheme`, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := bg.(string); got != "none|dark" {
		t.Fatalf("app should be transparent and in the page's scheme: %s", got)
	}
	if v, _ := p.Locator(".applet .block-head .seg-btn").Count(); v != 2 {
		t.Fatal("the Preview/Code controls belong on top")
	}
	shot := os.Getenv("SHOT_DIR")
	if shot != "" {
		_, _ = p.Evaluate(`() => document.querySelector('.msg-assistant .md').scrollIntoView({block: 'start', behavior: 'instant'})`)
		time.Sleep(300 * time.Millisecond)
		_, _ = p.Screenshot(playwright.PageScreenshotOptions{Path: playwright.String(filepath.Join(shot, "applet-blend.png")), FullPage: playwright.Bool(false)})
	}
	s.AssertNoRuntimeErrors()
}
