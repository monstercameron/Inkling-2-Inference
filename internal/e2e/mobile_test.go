package e2e

import (
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

// The standalone phone app: pairing, local state, chat through the gateway,
// navigation, and the connection manager.

func noHorizontalOverflow(t *testing.T, p playwright.Page, where string) {
	t.Helper()
	if v := evalString(t, p, `() => document.documentElement.scrollWidth <= innerWidth + 1`); v != "true" {
		t.Fatalf("%s: page scrolls horizontally", where)
	}
}

func TestMobilePairChatAndPersist(t *testing.T) {
	s := NewMobileSession(t)
	p := s.Page
	if v := evalString(t, p, `() => document.querySelector('link[rel=manifest]')?.getAttribute('href') || ''`); v != "/manifest.webmanifest" {
		t.Fatalf("manifest link: %q", v)
	}

	// Wrong code: an inline error, focus stays in the field.
	code := p.Locator("#m-pair-code")
	waitVisible(t, code, "pairing screen")
	if m, _ := code.GetAttribute("inputmode"); m != "numeric" {
		t.Fatalf("code inputmode=%q", m)
	}
	noHorizontalOverflow(t, p, "pairing")
	if err := code.Fill("0000 0000"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator(".m-pair-form button[type=submit]"), "connect")
	waitVisible(t, p.Locator("#m-pair-error"), "wrong-code error")
	if inv, _ := code.GetAttribute("aria-invalid"); inv != "true" {
		t.Fatalf("aria-invalid=%q", inv)
	}

	PairMobile(t, s)
	waitVisible(t, p.Locator(".m-empty"), "empty chats state")
	noHorizontalOverflow(t, p, "chats")

	// New chat → send → streamed reply from the laptop.
	click(t, p.Locator("#m-new-chat"), "new chat")
	waitVisible(t, p.Locator("#composer-input"), "phone composer")
	if a, _ := p.Locator("#m-mic").Count(); a != 1 {
		t.Fatal("an empty composer should offer the microphone")
	}
	if err := p.Locator("#composer-input").Fill("hello from my phone"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator("#m-send"), "send")
	waitVisible(t, p.Locator(".msg-user:has-text('hello from my phone')"), "user bubble")
	waitVisible(t, p.Locator(".msg-assistant .msg-actions"), "finished reply")
	noHorizontalOverflow(t, p, "chat")
	if got := s.Backend.Stats().ChatPrompts; len(got) == 0 || !strings.Contains(got[len(got)-1], "hello from my phone") {
		t.Fatalf("laptop never saw the prompt: %v", got)
	}

	// Android back leaves the chat; the thread is listed with a preview.
	if _, err := p.GoBack(); err != nil {
		t.Fatal(err)
	}
	row := p.Locator(".m-thread", playwright.PageLocatorOptions{HasText: "hello from my phone"})
	waitVisible(t, row, "thread row")
	if n, _ := row.Locator(".m-thread-preview").Count(); n != 1 {
		t.Fatal("thread row has no preview")
	}

	// State lives on the phone; the session cookie survives a reload.
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, row, "thread after reload")
	if n, _ := p.Locator("#m-pair-code").Count(); n != 0 {
		t.Fatal("reload signed the phone out")
	}

	// Settings: laptop state and sign out (chats stay on the phone).
	click(t, p.Locator("#m-nav-settings"), "settings tab")
	waitVisible(t, p.Locator("#m-model-state"), "model state")
	noHorizontalOverflow(t, p, "settings")
	click(t, p.Locator(".m-btn-danger"), "sign out")
	waitVisible(t, p.Locator("#m-pair-code"), "pairing after sign-out")
	PairMobile(t, s)
	waitVisible(t, row, "chats kept after signing back in")
	for _, e := range append(s.ConsoleErrors(), s.PageErrors()...) {
		// The deliberate wrong code is the only failure allowed.
		if !strings.Contains(e, "/gateway/pair") && !strings.Contains(e, "status of 401") {
			t.Fatalf("runtime error: %s", e)
		}
	}
}

func TestMobileConnectionManager(t *testing.T) {
	s := NewMobileSession(t)
	p := s.Page
	PairMobile(t, s)
	banner := p.Locator("#m-conn-banner")

	// The phone loses its network: offline banner; back online: it reconnects
	// at once instead of waiting out the backoff.
	if err := s.Context.SetOffline(true); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator("#m-conn-banner.is-offline"), "offline banner")
	time.Sleep(300 * time.Millisecond)
	if err := s.Context.SetOffline(false); err != nil {
		t.Fatal(err)
	}
	waitHidden(t, banner, "banner cleared after reconnecting")

	// Studio stops on the laptop while the gateway is up.
	s.Backend.Close()
	click(t, p.Locator("#m-nav-settings"), "settings") // any navigation; the poll notices
	click(t, p.Locator("#m-nav-chats"), "chats")       // within the 3 s status poll
	waitVisible(t, p.Locator("#m-conn-banner.is-laptop-offline"), "laptop-offline banner")

	// The gateway itself goes away: unreachable, with a retry countdown.
	s.WebHost.CloseClientConnections()
	s.WebHost.Close()
	click(t, p.Locator("#m-conn-banner button"), "start (fails) → probe")
	waitVisible(t, p.Locator("#m-conn-banner.is-unreachable"), "unreachable banner")
	waitVisible(t, p.Locator("#m-conn-banner button:has-text('Retry now')"), "retry button")

	// Composing while disconnected keeps the text and explains why.
	click(t, p.Locator("#m-new-chat"), "new chat")
	if err := p.Locator("#composer-input").Fill("queued words"); err != nil {
		t.Fatal(err)
	}
	if d, _ := p.Locator("#m-send").IsDisabled(); !d {
		t.Fatal("send should be disabled while the laptop is unreachable")
	}
	if v, _ := p.Locator("#composer-input").InputValue(); v != "queued words" {
		t.Fatalf("draft lost: %q", v)
	}
}
