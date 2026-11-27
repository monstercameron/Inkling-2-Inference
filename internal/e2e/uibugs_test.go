package e2e

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"

	"inkling-studio/internal/domain"
)

// Regression tests for the UI bug sweep: each test pins one user-visible
// behaviour that used to be broken.

func evalString(t *testing.T, p playwright.Page, js string) string {
	t.Helper()
	v, err := p.Evaluate(js)
	if err != nil {
		t.Fatalf("evaluate %q: %v", js, err)
	}
	return fmt.Sprint(v)
}

func strconvQuote(v string) string { b, _ := json.Marshal(v); return string(b) }

func activeID(t *testing.T, p playwright.Page) string {
	return evalString(t, p, `() => document.activeElement ? document.activeElement.id : ""`)
}

func openSettingsTab(t *testing.T, p playwright.Page, tab string) {
	t.Helper()
	if n, _ := p.Locator(".dialog-settings").Count(); n == 0 {
		click(t, p.Locator("#settings-trigger"), "settings trigger")
		waitVisible(t, p.Locator(".dialog-settings"), "settings dialog")
	}
	click(t, p.Locator("#settings-tab-"+tab), tab+" tab")
	waitVisible(t, p.Locator("#settings-panel-"+tab), tab+" panel")
}

// dispatchInput sets a control's value and fires "input" without moving focus.
func dispatchInput(t *testing.T, p playwright.Page, id, value string) {
	t.Helper()
	if _, err := p.Evaluate(`([id, v]) => { const el = document.getElementById(id); el.value = v;
		el.dispatchEvent(new Event('input', {bubbles: true})); }`, []any{id, value}); err != nil {
		t.Fatalf("dispatch input on #%s: %v", id, err)
	}
}

// 1. Settings validation/save errors are shown (and dismissable) inside the modal.
func TestUIBugSettingsErrorsShownInsideDialog(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	openSettingsTab(t, p, "integrations")
	if err := p.Locator("#set-mcp").Fill("{ not json"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator(".dialog-settings .dialog-foot .btn-primary"), "save")
	alert := p.Locator(".dialog-settings [role='alert']")
	waitVisible(t, alert, "in-dialog error")
	if txt, _ := alert.InnerText(); !strings.Contains(txt, "MCP") && !strings.Contains(strings.ToLower(txt), "json") {
		t.Fatalf("unexpected error text %q", txt)
	}
	click(t, alert.GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Dismiss"}), "dismiss error")
	waitHidden(t, alert, "in-dialog error dismissed")
	if n := s.Backend.Stats().SettingsSaves; n != 0 {
		t.Fatalf("invalid MCP JSON must not be saved (saves=%d)", n)
	}
	s.AssertNoRuntimeErrors()
}

// 2. Reload really reloads the remote page; console results clear the input
// and console failures are reported instead of swallowed.
func TestUIBugBrowserReloadAndConsoleErrors(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	click(t, role(p, "button", "Shared browser"), "shared browser")
	if err := p.Locator("#browser-url").Fill("https://example.com"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator("#browser-panel form.url-bar button[type='submit']"), "open")
	waitVisible(t, p.Locator("#browser-panel img.viewport-shot"), "screenshot")

	click(t, p.Locator("#browser-panel").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Reload", Exact: playwright.Bool(true)}), "reload")
	WaitUntil(t, 4*time.Second, "browser_reload sent", func() bool {
		for _, a := range s.Backend.Stats().BrowserActions {
			if a == "browser_reload" {
				return true
			}
		}
		return false
	})

	click(t, p.Locator("#browser-tab-console"), "console tab")
	console := p.Locator("#browser-console")
	if err := console.Fill("21 * 2"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator("#browser-panel form.console-form button[type='submit']"), "run")
	waitVisible(t, p.Locator("#browser-panel .inspector pre:has-text('42')"), "eval result")
	WaitUntil(t, 3*time.Second, "console input cleared after a successful run", func() bool {
		v, _ := console.InputValue()
		return v == ""
	})

	if err := console.Fill("throw new Error('x')"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator("#browser-panel form.console-form button[type='submit']"), "run failing")
	waitVisible(t, p.Locator("#browser-panel .inspector pre:has-text('boom')"), "eval error in inspector")
	waitVisible(t, p.Locator(".workspace .banner-error:has-text('boom')"), "eval error banner")
	if v, _ := console.InputValue(); !strings.Contains(v, "throw") {
		t.Fatalf("a failed expression should stay editable, got %q", v)
	}
	// The only console error allowed is the browser's log of the expected 400.
	for _, e := range s.ConsoleErrors() {
		if !strings.Contains(e, "status of 400") {
			t.Fatalf("unexpected console error: %s", e)
		}
	}
	if pe := s.PageErrors(); len(pe) > 0 {
		t.Fatalf("uncaught page errors: %v", pe)
	}
}

// 3. Thread menus near the bottom of the list open upward instead of being clipped.
func TestUIBugThreadMenuNotClipped(t *testing.T) {
	now := time.Now().UnixMilli()
	var seeded []domain.Thread
	for i := 0; i < 16; i++ {
		seeded = append(seeded, domain.Thread{ID: fmt.Sprintf("t%02d", i), Title: fmt.Sprintf("Thread %02d", i), TitleCustom: true,
			Archived: i == 15, CreatedAt: now - int64(i)*1000, UpdatedAt: now - int64(i)*1000,
			Messages: []domain.ChatMessage{{ID: fmt.Sprintf("m%02d", i), Role: "user", Content: "hello"}}})
	}
	raw, _ := json.Marshal(seeded)
	s := NewSession(t)
	p := s.Page
	if err := p.SetViewportSize(1280, 640); err != nil {
		t.Fatal(err)
	}
	// Seed before the app boots: on reload the running app flushes its own
	// threads on pagehide, so a plain localStorage write would be overwritten.
	if err := p.AddInitScript(playwright.Script{Content: playwright.String(
		`if (!sessionStorage.getItem('seeded')) { sessionStorage.setItem('seeded', '1'); localStorage.setItem('inkling-studio-gwc-threads-v1', ` +
			strconvQuote(string(raw)) + `); }`)}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator("#sidebar .thread-title-text:has-text('Thread 14')"), "seeded threads")

	assertInside := func(menuSel, clipSel, desc string) {
		t.Helper()
		menu := p.Locator(menuSel)
		waitVisible(t, menu, desc+" menu")
		// Measure the settled menu, not a frame of its pop-in animation.
		if _, err := p.Evaluate(`() => document.getAnimations().forEach(a => { try { a.finish(); } catch (e) {} })`); err != nil {
			t.Fatal(err)
		}
		time.Sleep(120 * time.Millisecond) // the reveal runs after the flip commits
		mb, err := menu.BoundingBox()
		if err != nil || mb == nil {
			t.Fatalf("%s menu box: %v", desc, err)
		}
		cb, err := p.Locator(clipSel).BoundingBox()
		if err != nil || cb == nil {
			t.Fatalf("%s clip box: %v", desc, err)
		}
		if mb.Y < cb.Y-1 || mb.Y+mb.Height > cb.Y+cb.Height+1 {
			t.Fatalf("%s menu %.0f..%.0f is clipped by %s %.0f..%.0f", desc, mb.Y, mb.Y+mb.Height, clipSel, cb.Y, cb.Y+cb.Height)
		}
	}
	// Like a person: scroll to the end of the list (rows may still be growing
	// as their metadata renders, so repeat until the last row sits at the end),
	// then open the last menu.
	lastHeight := ""
	WaitUntil(t, 4*time.Second, "thread list settled and scrolled to its end", func() bool {
		v := evalString(t, p, `() => { const n = document.querySelector('#sidebar nav.threads'); n.scrollTop = n.scrollHeight;
			const last = [...n.querySelectorAll('li.thread')].pop();
			return (Math.abs(last.getBoundingClientRect().bottom - n.getBoundingClientRect().bottom) < 3) + ':' + n.scrollHeight; }`)
		stable := v == lastHeight // same height on two polls: nothing is still rendering in
		lastHeight = v
		return stable && strings.HasPrefix(v, "true:")
	})
	last := p.Locator("#sidebar nav.threads li.thread", playwright.PageLocatorOptions{HasText: "Thread 14"})
	click(t, last.Locator("button.menu-trigger"), "last thread menu")
	assertInside("#sidebar nav.threads .menu", "#sidebar nav.threads", "last thread")
	if cls, _ := p.Locator("#sidebar nav.threads .menu").GetAttribute("class"); !strings.Contains(cls, "opens-up") {
		t.Fatalf("bottom menu should open upward, class=%q", cls)
	}
	press(t, p.Locator("#sidebar nav.threads .menu .menu-item").First(), "Escape")

	first := p.Locator("#sidebar nav.threads li.thread", playwright.PageLocatorOptions{HasText: "Thread 00"})
	if err := first.ScrollIntoViewIfNeeded(); err != nil {
		t.Fatal(err)
	}
	click(t, first.Locator("button.menu-trigger"), "first thread menu")
	if cls, _ := p.Locator("#sidebar nav.threads .menu").GetAttribute("class"); strings.Contains(cls, "opens-up") {
		t.Fatalf("a menu with room below should open downward, class=%q", cls)
	}
	press(t, p.Locator("#sidebar nav.threads .menu .menu-item").First(), "Escape")

	// A mid-list row in a short list fits neither way: the list scrolls to show the menu.
	mid := p.Locator("#sidebar nav.threads li.thread", playwright.PageLocatorOptions{HasText: "Thread 07"})
	click(t, mid.Locator("button.menu-trigger"), "mid thread menu")
	WaitUntil(t, 3*time.Second, "mid menu fully visible", func() bool {
		mb, _ := p.Locator("#sidebar nav.threads .menu").BoundingBox()
		cb, _ := p.Locator("#sidebar nav.threads").BoundingBox()
		return mb != nil && cb != nil && mb.Y >= cb.Y-1 && mb.Y+mb.Height <= cb.Y+cb.Height+1
	})
	press(t, p.Locator("#sidebar nav.threads .menu .menu-item").First(), "Escape")

	click(t, p.Locator(".archived button.disclosure"), "archived disclosure")
	click(t, p.Locator("#archived-list li.thread button.menu-trigger").First(), "archived menu")
	assertInside("#archived-list .menu", "#sidebar", "archived thread")
	s.AssertNoRuntimeErrors()
}

// 4. Copy never claims success when the clipboard is unavailable (plain-HTTP
// LAN origins) and falls back to execCommand when it can.
func TestUIBugCopyReportsClipboardFailure(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	// Simulate an insecure LAN origin: no async Clipboard API, controllable execCommand.
	if err := p.AddInitScript(playwright.Script{Content: playwright.String(`
		Object.defineProperty(window, 'isSecureContext', {get: () => false});
		window.__execOK = false; window.__execCalls = 0;
		document.execCommand = (cmd) => { if (cmd === 'copy') window.__execCalls++; return window.__execOK; };`)}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	box := p.Locator("#composer-input")
	waitVisible(t, box, "composer")
	if err := box.PressSequentially("hello there"); err != nil {
		t.Fatal(err)
	}
	press(t, box, "Enter")
	copyBtn := p.Locator(".msg-assistant").Last().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Copy message"})
	waitVisible(t, copyBtn, "copy button")
	WaitUntil(t, 8*time.Second, "reply finished", func() bool {
		n, _ := p.Locator(".msg-assistant .pulse-dot, .msg-assistant .is-streaming").Count()
		return n == 0
	})

	click(t, copyBtn, "copy (clipboard blocked)")
	waitVisible(t, p.Locator(".toast:has-text(\"Couldn't copy\")"), "copy failure toast")
	if n, _ := p.Locator(".msg-assistant").Last().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Copied"}).Count(); n != 0 {
		t.Fatal("copy must not report success when the clipboard is unavailable")
	}

	if _, err := p.Evaluate(`() => { window.__execOK = true; }`); err != nil {
		t.Fatal(err)
	}
	click(t, copyBtn, "copy (execCommand fallback)")
	waitVisible(t, p.Locator(".msg-assistant").Last().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Copied"}), "copied feedback")
	if calls := evalString(t, p, `() => window.__execCalls`); calls != "2" {
		t.Fatalf("expected the execCommand fallback to run twice, got %s", calls)
	}
	s.AssertNoRuntimeErrors()
}

// 5. The speed slider edits the selected engine's speed.
func TestUIBugVoiceSpeedFollowsEngine(t *testing.T) {
	s := NewSession(t, func(m *MockBackend) {
		m.settings.Voice.TTSEngine = "kokoro"
		m.settings.Voice.KokoroSpeed = 1.0
		m.settings.Voice.MagpieSpeed = 1.4
	})
	p := s.Page
	openSettingsTab(t, p, "voice")
	waitVisible(t, p.Locator("#set-kokoro-speed"), "kokoro speed slider")
	if n, _ := p.Locator("#set-magpie-speed").Count(); n != 0 {
		t.Fatal("magpie slider must not be shown while kokoro is selected")
	}
	if lbl, _ := p.Locator("label[for='set-kokoro-speed']").InnerText(); !strings.Contains(lbl, "Kokoro") {
		t.Fatalf("speed label should name the engine, got %q", lbl)
	}
	dispatchInput(t, p, "set-kokoro-speed", "1.5")
	click(t, p.Locator(".dialog-settings .dialog-foot .btn-primary"), "save")
	WaitUntil(t, 4*time.Second, "settings saved", func() bool { return s.Backend.Stats().SettingsSaves > 0 })
	v := s.Backend.Stats().Settings.Voice
	if math.Abs(v.KokoroSpeed-1.5) > 1e-9 || math.Abs(v.MagpieSpeed-1.4) > 1e-9 {
		t.Fatalf("saved speeds kokoro=%v magpie=%v; want 1.5 / 1.4", v.KokoroSpeed, v.MagpieSpeed)
	}
	s.AssertNoRuntimeErrors()
}

// 6 + 7. Narrow layouts use one grid area, and the model chip keeps its state label.
func TestUIBugNarrowGridAndModelChipLabel(t *testing.T) {
	s := NewSession(t, func(m *MockBackend) { m.modelState = "unloaded" })
	p := s.Page
	if err := p.SetViewportSize(800, 800); err != nil {
		t.Fatal(err)
	}
	if areas := evalString(t, p, `() => getComputedStyle(document.getElementById('app-shell')).gridTemplateAreas`); areas != `"workspace"` {
		t.Fatalf("narrow grid areas = %s; want \"workspace\"", areas)
	}
	if w := evalString(t, p, `() => Math.round(document.querySelector('.workspace').getBoundingClientRect().width)`); w != "800" {
		t.Fatalf("workspace should span the viewport, width=%s", w)
	}
	if err := p.SetViewportSize(600, 800); err != nil {
		t.Fatal(err)
	}
	chip := p.Locator(".topbar .model-chip").First()
	WaitUntil(t, 4*time.Second, "chip says Asleep", func() bool {
		txt, _ := chip.InnerText()
		return strings.Contains(txt, "Asleep")
	})
	s.AssertNoRuntimeErrors()
}

// 8. Controlled values stay in sync: Escape clears the filter's live value, and
// numeric fields keep partial edits across re-renders.
func TestUIBugControlledValuesStaySynced(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	filter := p.Locator("#thread-filter")
	if err := filter.Fill("abc"); err != nil {
		t.Fatal(err)
	}
	press(t, filter, "Escape")
	WaitUntil(t, 3*time.Second, "filter input cleared", func() bool {
		v, _ := filter.InputValue()
		return v == ""
	})

	openSettingsTab(t, p, "model")
	ctx := p.Locator("#set-context")
	if err := ctx.Fill(""); err != nil {
		t.Fatal(err)
	}
	if err := ctx.PressSequentially("81"); err != nil {
		t.Fatal(err)
	}
	// Re-render the panel from another field without moving focus.
	dispatchInput(t, p, "set-model-path", "models/inkling-test")
	time.Sleep(300 * time.Millisecond)
	if v, _ := ctx.InputValue(); v != "81" {
		t.Fatalf("partial edit snapped back to %q", v)
	}
	if err := ctx.PressSequentially("92"); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator(".dialog-settings .dialog-foot .btn-primary"), "save")
	WaitUntil(t, 4*time.Second, "settings saved", func() bool { return s.Backend.Stats().SettingsSaves > 0 })
	if got := s.Backend.Stats().Settings.Load.ContextLength; got != 8192 {
		t.Fatalf("saved context length %d; want 8192", got)
	}
	s.AssertNoRuntimeErrors()
}

// 9. Closing settings discards unsaved edits, with an Undo that restores them.
func TestUIBugSettingsDiscardOnClose(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	openSettingsTab(t, p, "generation")
	sys := p.Locator("#set-system")
	orig, _ := sys.InputValue()
	if err := sys.Fill("Talk like a pirate."); err != nil {
		t.Fatal(err)
	}
	press(t, sys, "Escape")
	waitHidden(t, p.Locator(".dialog-settings"), "settings closed")
	toast := p.Locator(".toast:has-text('Unsaved changes discarded')")
	waitVisible(t, toast, "discarded toast")

	openSettingsTab(t, p, "generation")
	if v, _ := p.Locator("#set-system").InputValue(); v != orig {
		t.Fatalf("reopened settings kept the discarded edit: %q", v)
	}
	press(t, p.Locator("#set-system"), "Escape")
	waitHidden(t, p.Locator(".dialog-settings"), "settings closed again")

	click(t, toast.Locator("button.toast-action"), "undo discard")
	waitVisible(t, p.Locator(".dialog-settings"), "settings reopened by undo")
	click(t, p.Locator("#settings-tab-generation"), "generation tab")
	WaitUntil(t, 3*time.Second, "edit restored", func() bool {
		v, _ := p.Locator("#set-system").InputValue()
		return v == "Talk like a pirate."
	})
	if n := s.Backend.Stats().SettingsSaves; n != 0 {
		t.Fatalf("nothing should have been saved (saves=%d)", n)
	}
	s.AssertNoRuntimeErrors()
}

// 10 + 11. The overlaid browser panel closes on Escape and its scrim, and
// arrow keys move focus along its tabs.
func TestUIBugBrowserOverlayDismissAndTabFocus(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if err := p.SetViewportSize(1000, 800); err != nil {
		t.Fatal(err)
	}
	toggle := role(p, "button", "Shared browser")
	panel := p.Locator("#browser-panel")

	click(t, toggle, "open browser")
	waitVisible(t, panel, "browser panel")
	waitVisible(t, p.Locator(".browser-scrim"), "browser scrim")
	if err := p.Keyboard().Press("Escape"); err != nil {
		t.Fatal(err)
	}
	waitHidden(t, panel, "panel closed by Escape")

	click(t, toggle, "reopen browser")
	waitVisible(t, panel, "browser panel again")
	time.Sleep(450 * time.Millisecond) // past the click-through guard
	if err := p.Mouse().Click(60, 500); err != nil {
		t.Fatal(err)
	}
	waitHidden(t, panel, "panel closed by scrim")

	click(t, toggle, "open browser for tabs")
	tab := p.Locator("#browser-tab-page")
	if err := tab.Focus(); err != nil {
		t.Fatal(err)
	}
	press(t, tab, "ArrowRight")
	WaitUntil(t, 3*time.Second, "focus on DOM tab", func() bool { return activeID(t, p) == "browser-tab-dom" })
	press(t, p.Locator("#browser-tab-dom"), "ArrowRight")
	WaitUntil(t, 3*time.Second, "focus on Console tab", func() bool { return activeID(t, p) == "browser-tab-console" })
	press(t, p.Locator("#browser-tab-console"), "ArrowLeft")
	WaitUntil(t, 3*time.Second, "focus back on DOM tab", func() bool { return activeID(t, p) == "browser-tab-dom" })

	// Wide layouts dock the panel: no scrim, and Escape leaves it open.
	if err := p.SetViewportSize(1440, 900); err != nil {
		t.Fatal(err)
	}
	if vis, _ := p.Locator(".browser-scrim").IsVisible(); vis {
		t.Fatal("docked panel must not show a scrim")
	}
	s.AssertNoRuntimeErrors()
}

// 12. Typing retries a failed model load (throttled).
func TestUIBugAutoLoadRetriesAfterError(t *testing.T) {
	s := NewSession(t, func(m *MockBackend) {
		m.modelState = "error"
		m.modelError = "CUDA out of memory"
	})
	p := s.Page
	waitVisible(t, p.Locator(".banner-error:has-text('CUDA out of memory'), .callout:has-text('CUDA out of memory'), .model-chip.state-error").First(), "error state")
	box := p.Locator("#composer-input")
	if err := box.PressSequentially("hi"); err != nil {
		t.Fatal(err)
	}
	WaitUntil(t, 4*time.Second, "load retried from error", func() bool { return s.Backend.Stats().LoadCalls == 1 })
	if err := box.PressSequentially(" there"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(500 * time.Millisecond)
	if n := s.Backend.Stats().LoadCalls; n != 1 {
		t.Fatalf("typing must not spam load requests (calls=%d)", n)
	}
	s.AssertNoRuntimeErrors()
}
