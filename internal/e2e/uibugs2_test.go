package e2e

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"

	"inkling-studio/internal/domain"
)

// Regression tests for the second UI defect sweep (and the transcript-follow
// report): each pins a user-visible behaviour that used to be broken.

func sendPrompt(t *testing.T, p playwright.Page, text string) {
	t.Helper()
	box := p.Locator("#composer-input")
	if err := box.Fill(text); err != nil {
		t.Fatal(err)
	}
	press(t, box, "Enter")
}

func chatGap(t *testing.T, p playwright.Page) float64 {
	t.Helper()
	v, err := p.Evaluate(`() => { const el = document.getElementById('chat-scroll');
		return el.scrollHeight - el.scrollTop - el.clientHeight; }`)
	if err != nil {
		t.Fatal(err)
	}
	return toNum(v)
}

// Composer popovers on a phone stay inside the viewport.
func TestUIBugComposerPopoversFitPhone(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if err := p.SetViewportSize(390, 780); err != nil {
		t.Fatal(err)
	}
	// Boot at phone width so the sidebar starts as a closed drawer.
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator("#tools-trigger"), "composer tools")
	for _, id := range []string{"tools", "voice"} {
		click(t, p.Locator("#"+id+"-trigger"), id+" trigger")
		panel := p.Locator("#" + id + "-panel")
		waitVisible(t, panel, id+" panel")
		time.Sleep(250 * time.Millisecond) // let the pop-in animation settle
		box, err := panel.BoundingBox()
		if err != nil || box == nil {
			t.Fatalf("%s panel box: %v", id, err)
		}
		if box.X < 0 || box.X+box.Width > 390 {
			t.Fatalf("#%s-panel spans %.0f..%.0f, outside the 390px viewport", id, box.X, box.X+box.Width)
		}
		press(t, panel, "Escape")
		waitHidden(t, panel, id+" panel closed")
	}
	s.AssertNoRuntimeErrors()
}

// Unsent text and attachments belong to their thread: a new or different
// thread starts clean, and coming back restores the draft.
func TestUIBugComposerDraftStaysWithThread(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "first thread hello")
	waitVisible(t, p.Locator(".msg-assistant .msg-actions"), "first reply")

	if err := p.Locator("#gwc-file-picker").SetInputFiles([]playwright.InputFile{
		{Name: "draft.csv", MimeType: "text/csv", Buffer: []byte("a,b\n1,2\n")},
	}); err != nil {
		t.Fatal(err)
	}
	chip := p.Locator("ul.attachments li.att-chip:has-text('draft.csv')")
	waitVisible(t, chip, "draft attachment")
	if err := p.Locator("#composer-input").Fill("half-written idea"); err != nil {
		t.Fatal(err)
	}

	click(t, p.Locator("#sidebar button.btn-new"), "new conversation")
	WaitUntil(t, 3*time.Second, "composer cleared in the new thread", func() bool {
		n, _ := p.Locator("ul.attachments li.att-chip").Count()
		v, _ := p.Locator("#composer-input").InputValue()
		return n == 0 && v == ""
	})

	click(t, p.Locator("#sidebar .thread-title-text:has-text('first thread hello')"), "first thread")
	waitVisible(t, chip, "draft attachment restored")
	WaitUntil(t, 3*time.Second, "draft text restored", func() bool {
		v, _ := p.Locator("#composer-input").InputValue()
		return v == "half-written idea"
	})
	s.AssertNoRuntimeErrors()
}

// A title refinement that lands after the user sent another message must not
// replace the thread with its stale snapshot (dropping the new message), and
// it runs only once.
func TestUIBugLateTitleRefinementKeepsNewMessages(t *testing.T) {
	s := NewSession(t, func(mb *MockBackend) { mb.TitleDelay = 1200 * time.Millisecond })
	p := s.Page
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	for i, msg := range []string{"turn one", "turn two", "turn three"} {
		sendPrompt(t, p, msg)
		WaitUntil(t, 5*time.Second, msg+" answered", func() bool {
			n, _ := p.Locator(".msg-assistant .msg-actions").Count()
			return n == i+1
		})
	}
	// The refinement for turn three is now in flight; keep talking.
	sendPrompt(t, p, "turn four")
	WaitUntil(t, 5*time.Second, "refined title applied", func() bool {
		return s.Backend.Stats().TitleCalls >= 1 &&
			strings.Contains(evalString(t, p, `() => document.querySelector('#sidebar .thread.is-active, #sidebar [aria-current="page"]')?.textContent || ''`), "Concise Chat Title")
	})
	time.Sleep(300 * time.Millisecond)
	if n, _ := p.Locator(".msg-user:has-text('turn four')").Count(); n != 1 {
		t.Fatalf("the late title refinement dropped the newer message (turn four bubbles: %d)", n)
	}
	sendPrompt(t, p, "turn five")
	waitVisible(t, p.Locator(".msg-user:has-text('turn five')"), "turn five")
	WaitUntil(t, 5*time.Second, "turn five answered", func() bool {
		n, _ := p.Locator(".msg-assistant .msg-actions").Count()
		return n == 5
	})
	time.Sleep(400 * time.Millisecond)
	if c := s.Backend.Stats().TitleCalls; c != 1 {
		t.Fatalf("title refinement ran %d times; it must run once per thread", c)
	}
	s.AssertNoRuntimeErrors()
}

// When a tool-call turn speaks its follow-up answer, the collapsed bubble
// shows that it is being read aloud (highlight + pressed Stop toggle).
func TestUIBugMultiRoundSpeechHighlightsTurn(t *testing.T) {
	s := NewSession(t, func(mb *MockBackend) { mb.TTSDelay = 1500 * time.Millisecond })
	p := s.Page
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	click(t, p.Locator("#voice-trigger"), "voice trigger")
	waitVisible(t, p.Locator("#voice-panel"), "voice panel")
	click(t, p.Locator("label[for='voice-autospeak']"), "auto-speak")
	press(t, p.Locator("#voice-panel"), "Escape")

	sendPrompt(t, p, "trigger-tool save my todos")
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('All set!')"), "round-two answer")
	waitVisible(t, p.Locator(".msg-assistant.is-speaking"), "speaking highlight on the collapsed turn")
	stop := p.Locator(".msg-assistant.is-speaking").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Stop reading aloud"})
	waitVisible(t, stop, "Stop reading aloud toggle")
	if v, _ := stop.GetAttribute("aria-pressed"); v != "true" {
		t.Fatalf("read-aloud toggle aria-pressed=%q, want true", v)
	}
}

// A failed reply offers copy and regenerate, but not read-aloud or fork.
func TestUIBugErrorBubbleActions(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "error-chat please")
	bubble := p.Locator(".msg-assistant.is-error")
	waitVisible(t, bubble.Locator(".msg-actions"), "error bubble actions")
	labels, err := bubble.Locator(".msg-actions button").EvaluateAll(`els => els.map(e => e.getAttribute('aria-label'))`)
	if err != nil {
		t.Fatal(err)
	}
	got := fmt.Sprint(labels)
	for _, want := range []string{"Copy message", "Regenerate response"} {
		if !strings.Contains(got, want) {
			t.Fatalf("error bubble is missing %q: %s", want, got)
		}
	}
	for _, banned := range []string{"Read aloud", "Start a new conversation from here"} {
		if strings.Contains(got, banned) {
			t.Fatalf("error bubble still offers %q: %s", banned, got)
		}
	}
}

// Sandboxed applet frames are theme-matched before their document paints.
func TestUIBugAppletFrameNoWhiteFlash(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if err := p.EmulateMedia(playwright.PageEmulateMediaOptions{ColorScheme: playwright.ColorSchemeDark}); err != nil {
		t.Fatal(err)
	}
	bg := evalString(t, p, `() => { const f = document.createElement('iframe'); f.className = 'applet-frame';
		document.getElementById('app-shell').append(f); const c = getComputedStyle(f).backgroundColor; f.remove(); return c; }`)
	if bg == "rgb(255, 255, 255)" || bg == "" {
		t.Fatalf("dark-theme applet frame background is %q (white flash)", bg)
	}
}

// The transcript keeps following new content when the incoming turn is
// taller than the old "near the bottom" slack (long dictated prompts, voice
// UI resizing the viewport), and stops following once the reader scrolls up.
func TestUIBugChatFollowsNewTurns(t *testing.T) {
	now := time.Now().UnixMilli()
	var msgs []domain.ChatMessage
	for i := 0; i < 24; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs = append(msgs, domain.ChatMessage{ID: fmt.Sprintf("seed%02d", i), Role: role, Content: strings.Repeat("Earlier line of the conversation. ", 6)})
	}
	raw, _ := json.Marshal([]domain.Thread{{ID: "long", Title: "Long thread", TitleCustom: true, CreatedAt: now, UpdatedAt: now, Messages: msgs}})
	s := NewSession(t)
	p := s.Page
	if err := p.AddInitScript(playwright.Script{Content: playwright.String(
		`if (!sessionStorage.getItem('seeded')) { sessionStorage.setItem('seeded', '1'); localStorage.setItem('inkling-studio-gwc-threads-v1', ` +
			strconvQuote(string(raw)) + `); }`)}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	waitVisible(t, p.Locator(".msg-assistant").Last(), "seeded transcript")

	// A long prompt (as dictation produces) makes the new turn far taller
	// than the old 160px follow slack.
	sendPrompt(t, p, "slow-stream "+strings.Repeat("this is a long spoken request that keeps going ", 14))
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('word25')"), "streamed reply")
	WaitUntil(t, 3*time.Second, "transcript pinned to the end", func() bool { return chatGap(t, p) <= 4 })

	// Scrolling up mid-stream stops following; the reader is never yanked back.
	sendPrompt(t, p, "slow-stream again")
	waitVisible(t, p.Locator(".msg-assistant.is-streaming"), "second stream")
	time.Sleep(300 * time.Millisecond)
	// Scroll up like a reader: wheel over the transcript (an animated scroll).
	box, err := p.Locator("#chat-scroll").BoundingBox()
	if err != nil || box == nil {
		t.Fatalf("chat box: %v", err)
	}
	if err := p.Mouse().Move(box.X+box.Width/2, box.Y+box.Height/2); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		if err := p.Mouse().Wheel(0, -1500); err != nil {
			t.Fatal(err)
		}
		time.Sleep(60 * time.Millisecond)
	}
	WaitUntil(t, 8*time.Second, "second stream finished", func() bool {
		n, _ := p.Locator(".msg-assistant.is-streaming").Count()
		return n == 0
	})
	if top := toNum(evalString2(t, p, `() => document.getElementById('chat-scroll').scrollTop`)); top > 40 {
		t.Fatalf("reader scrolled to the top but was pulled back down (scrollTop=%.0f)", top)
	}
	s.AssertNoRuntimeErrors()
}

func evalString2(t *testing.T, p playwright.Page, js string) any {
	t.Helper()
	v, err := p.Evaluate(js)
	if err != nil {
		t.Fatal(err)
	}
	return v
}
