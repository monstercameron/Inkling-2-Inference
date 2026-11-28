package e2e

import (
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

// The splash shows the mascot, the wordmark and a rotating status line, fills
// its progress bar from the real download, leaves with an ink wipe once the
// app mounts, and steps aside at once under reduced motion.
func checkSplash(t *testing.T, s *Session, wantLetters int) {
	t.Helper()
	p := s.Page
	if n, _ := p.Locator("#boot-banner .splash-word span").Count(); n != wantLetters {
		t.Fatalf("wordmark letters: %d", n)
	}
	if line := evalString(t, p, `() => document.getElementById('boot-line').textContent`); line == "" {
		t.Fatal("no status line")
	}
	WaitUntil(t, 5*time.Second, "splash hidden after the app mounted", func() bool {
		return evalString(t, p, `() => String(document.getElementById('boot-banner').hidden)`) == "true"
	})
	if v := evalString(t, p, `() => document.getElementById('boot-banner').getAttribute('aria-valuenow')`); v != "100" {
		t.Fatalf("download progress ended at %q, want 100", v)
	}
	if c := evalString(t, p, `() => document.getElementById('boot-banner').className`); c != "splash has-progress is-ready is-leaving" {
		t.Fatalf("splash classes %q; want progress, ready and the ink-wipe exit", c)
	}
}

func TestSplashStudio(t *testing.T) {
	s := NewSession(t)
	checkSplash(t, s, 7)
	p := s.Page

	// Reduced motion: no flourish, the splash is simply gone.
	if err := p.EmulateMedia(playwright.PageEmulateMediaOptions{ReducedMotion: playwright.ReducedMotionReduce}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator("#app-shell"), "app after reload")
	WaitUntil(t, 3*time.Second, "splash hidden", func() bool {
		return evalString(t, p, `() => String(document.getElementById('boot-banner').hidden)`) == "true"
	})
	if c := evalString(t, p, `() => document.getElementById('boot-banner').className`); c == "splash has-progress is-ready is-leaving" {
		t.Fatal("reduced motion still played the ink-wipe exit")
	}

	// Messages arrive with their playful entrances.
	if err := p.EmulateMedia(playwright.PageEmulateMediaOptions{ReducedMotion: playwright.ReducedMotionNoPreference}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "hello splash")
	waitVisible(t, p.Locator(".msg-assistant .msg-actions"), "reply")
	if a := evalString(t, p, `() => getComputedStyle(document.querySelector('.msg-user')).animationName + ' ' + getComputedStyle(document.querySelector('.msg-assistant')).animationName`); a != "msg-pop msg-swing" {
		t.Fatalf("message entrances: %q", a)
	}
	s.AssertNoRuntimeErrors()
}

func TestSplashPhone(t *testing.T) {
	s := NewMobileSession(t)
	checkSplash(t, s, 7)
	s.AssertNoRuntimeErrors()
}
