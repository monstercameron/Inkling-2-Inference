package e2e

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

// End-to-end checks for the accessible, localized redesign. They drive the
// real WASM app through roles, labels and the keyboard (the way assistive
// technology does) and save screenshots under test-artifacts/ for review.

func shot(t *testing.T, p playwright.Page, name string) {
	t.Helper()
	dir := filepath.Join("..", "..", "test-artifacts")
	_ = os.MkdirAll(dir, 0o755)
	if _, err := p.Screenshot(playwright.PageScreenshotOptions{Path: playwright.String(filepath.Join(dir, name+".png"))}); err != nil {
		t.Logf("screenshot %s: %v", name, err)
	}
}

func role(p playwright.Page, r, name string) playwright.Locator {
	return p.GetByRole(playwright.AriaRole(r), playwright.PageGetByRoleOptions{Name: name}).First()
}

func htmlAttr(t *testing.T, p playwright.Page, name string) string {
	t.Helper()
	v, err := p.Locator("html").GetAttribute(name)
	if err != nil {
		t.Fatalf("read html[%s]: %v", name, err)
	}
	return v
}

func click(t *testing.T, loc playwright.Locator, desc string) {
	t.Helper()
	if err := loc.Click(); err != nil {
		t.Fatalf("click %s: %v", desc, err)
	}
}

func press(t *testing.T, loc playwright.Locator, key string) {
	t.Helper()
	if err := loc.Press(key); err != nil {
		t.Fatalf("press %s: %v", key, err)
	}
}

func TestRedesignBootLandmarksAndWelcome(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if v := htmlAttr(t, p, "lang"); v != "en" {
		t.Fatalf("html lang = %q, want en", v)
	}
	if v := htmlAttr(t, p, "dir"); v != "ltr" {
		t.Fatalf("html dir = %q, want ltr", v)
	}
	waitVisible(t, p.Locator("main#main"), "main landmark")
	waitVisible(t, p.Locator("aside#sidebar[aria-label='Conversations']"), "conversation sidebar")
	waitVisible(t, p.Locator("h2.greeting"), "greeting")
	waitVisible(t, p.Locator(".mascot.mascot-xl img[alt*='octopus']"), "described mascot")
	waitVisible(t, p.Locator(".model-chip:has-text('Ready')"), "ready model chip")
	if n, _ := p.Locator(".starters .starter-btn").Count(); n != 4 {
		t.Fatalf("expected 4 starter cards, got %d", n)
	}
	// The skip link is the first keyboard stop and targets the composer.
	press(t, p.Locator("body"), "Tab")
	focused, _ := p.Evaluate("document.activeElement && document.activeElement.className")
	if focused != "skip-link" {
		t.Fatalf("first Tab stop = %v, want skip-link", focused)
	}
	shot(t, p, "redesign-1-welcome-dark")

	// Starter cards fill the composer (they never auto-send) and focus it.
	click(t, p.Locator(".starter-btn").First(), "first starter")
	WaitUntil(t, 3*time.Second, "starter fills composer", func() bool {
		v, _ := p.Locator("#composer-input").InputValue()
		return strings.Contains(v, "idea")
	})
	if calls := len(s.Backend.Stats().ChatPrompts); calls != 0 {
		t.Fatalf("starter must not send automatically, got %d chat calls", calls)
	}
	s.AssertNoRuntimeErrors()
}

func TestRedesignComposerKeyboardAndRichReply(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	box := p.Locator("#composer-input")
	if err := box.Focus(); err != nil {
		t.Fatal(err)
	}
	// Shift+Enter inserts a newline instead of sending.
	if err := box.PressSequentially("line one"); err != nil {
		t.Fatal(err)
	}
	press(t, box, "Shift+Enter")
	if err := box.PressSequentially("line two"); err != nil {
		t.Fatal(err)
	}
	if v, _ := box.InputValue(); v != "line one\nline two" {
		t.Fatalf("Shift+Enter should insert a newline, got %q", v)
	}
	if n := len(s.Backend.Stats().ChatPrompts); n != 0 {
		t.Fatalf("Shift+Enter must not send (calls=%d)", n)
	}
	// Clear and retype like a person (select-all + delete, then keystrokes).
	press(t, box, "Control+a")
	press(t, box, "Delete")
	if err := box.PressSequentially("markdown-showcase"); err != nil {
		t.Fatal(err)
	}
	press(t, box, "Enter")
	// The effort select must keep its value across the send re-render.
	WaitUntil(t, 3*time.Second, "effort select keeps its value", func() bool {
		v, _ := p.Locator("#effort-select").InputValue()
		return v == "low"
	})

	waitVisible(t, p.Locator(".msg-user .user-text:has-text('markdown-showcase')"), "user bubble")
	waitVisible(t, p.Locator(".msg-assistant .md .md-h1:has-text('Studio Showcase')"), "markdown heading")
	waitVisible(t, p.Locator(".md-table .block-label:has-text('2 columns × 2 rows')"), "localized table summary")
	waitVisible(t, p.Locator(".code-block .block-label:has-text('GO')"), "code block")
	waitVisible(t, p.Locator("details.reasoning summary:has-text('Thought for')"), "reasoning disclosure")
	waitVisible(t, p.Locator(".metrics:has-text('tokens/s')"), "metrics")
	waitVisible(t, p.Locator("iframe.applet-frame[sandbox='allow-scripts']"), "sandboxed applet")

	// Message actions are named buttons; copying gives visible feedback.
	copyBtn := p.Locator(".msg-assistant").Last().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Copy message"})
	click(t, copyBtn, "copy message")
	waitVisible(t, p.Locator(".msg-assistant").Last().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Copied"}), "copied feedback")

	// Up arrow recalls history in an empty composer.
	if err := box.Focus(); err != nil {
		t.Fatal(err)
	}
	press(t, box, "ArrowUp")
	if v, _ := box.InputValue(); v != "markdown-showcase" {
		t.Fatalf("ArrowUp history = %q", v)
	}
	press(t, box, "ArrowDown")
	if v, _ := box.InputValue(); v != "" {
		t.Fatalf("ArrowDown should restore the empty draft, got %q", v)
	}
	shot(t, p, "redesign-2-chat-dark")
	s.AssertNoRuntimeErrors()
}

func TestRedesignSettingsDialogLocaleRTLAndTheme(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	settingsBtn := role(p, "button", "Settings")
	click(t, settingsBtn, "settings")
	dialog := p.Locator("[role='dialog'][aria-labelledby='settings-title']")
	waitVisible(t, dialog, "settings dialog")
	waitVisible(t, dialog.Locator("[role='tab'][aria-selected='true']"), "selected tab")

	// Keyboard tab navigation inside the dialog's tablist.
	if err := dialog.Locator("#settings-tab-appearance").Focus(); err != nil {
		t.Fatal(err)
	}
	press(t, dialog.Locator("#settings-tab-appearance"), "ArrowDown")
	waitVisible(t, dialog.Locator("#settings-tab-model[aria-selected='true']"), "arrow moves to next tab")
	click(t, dialog.Locator("#settings-tab-appearance"), "appearance tab")

	// Light theme applies immediately.
	click(t, dialog.Locator("label[for='pref-theme-light']"), "light theme")
	WaitUntil(t, 3*time.Second, "light theme on <html>", func() bool { return htmlAttr(t, p, "data-theme") == "light" })
	shot(t, p, "redesign-3-settings-light")

	// Switching to Arabic flips direction and translates the dialog.
	click(t, dialog.Locator("label[for='pref-locale-ar']"), "Arabic")
	WaitUntil(t, 3*time.Second, "rtl document", func() bool { return htmlAttr(t, p, "dir") == "rtl" && htmlAttr(t, p, "lang") == "ar" })
	waitVisible(t, p.Locator("#settings-title:has-text('الإعدادات')"), "translated dialog title")
	shot(t, p, "redesign-4-settings-arabic-rtl")

	// Escape closes the modal and returns focus to the trigger.
	press(t, p.Locator("#settings-tab-appearance"), "Escape")
	waitHidden(t, dialog, "settings dialog")
	WaitUntil(t, 3*time.Second, "focus restored to settings trigger", func() bool {
		v, _ := p.Evaluate("document.activeElement && document.activeElement.getAttribute('aria-label')")
		return v == "الإعدادات"
	})
	waitVisible(t, p.Locator("h2.greeting"), "greeting in Arabic layout")
	shot(t, p, "redesign-5-welcome-arabic-light")
	s.AssertNoRuntimeErrors()
}

func TestRedesignThreadMenuKeyboardDeleteUndo(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	click(t, role(p, "button", "New conversation"), "new conversation")
	WaitUntil(t, 3*time.Second, "two threads", func() bool {
		n, _ := p.Locator("#sidebar .thread-list > li").Count()
		return n == 2
	})
	trigger := p.Locator("#sidebar .thread.is-active .menu-trigger")
	if err := trigger.Focus(); err != nil {
		t.Fatal(err)
	}
	press(t, trigger, "ArrowDown")
	menu := p.Locator("[role='menu']")
	waitVisible(t, menu, "thread menu")
	if exp, _ := trigger.GetAttribute("aria-expanded"); exp != "true" {
		t.Fatalf("trigger aria-expanded = %q", exp)
	}
	shot(t, p, "redesign-6-thread-menu")
	// Escape closes and returns focus to the trigger.
	press(t, p.Locator("[role='menuitem']").First(), "Escape")
	waitHidden(t, menu, "thread menu")
	click(t, trigger, "reopen menu")
	click(t, p.Locator("[role='menuitem']:has-text('Delete')"), "delete")
	waitVisible(t, p.Locator(".toast:has-text('Conversation deleted')"), "deleted toast")
	WaitUntil(t, 3*time.Second, "one thread left", func() bool {
		n, _ := p.Locator("#sidebar .thread-list > li").Count()
		return n == 1
	})
	click(t, p.Locator(".toast").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Undo"}), "undo")
	WaitUntil(t, 3*time.Second, "thread restored", func() bool {
		n, _ := p.Locator("#sidebar .thread-list > li").Count()
		return n == 2
	})
	s.AssertNoRuntimeErrors()
}

func TestRedesignAsleepModelCalloutWakes(t *testing.T) {
	s := NewSession(t, func(mb *MockBackend) { mb.SetModelState("unloaded") })
	p := s.Page
	waitVisible(t, p.Locator(".callout:has-text('Inkling is asleep')"), "asleep callout")
	waitVisible(t, p.Locator(".mascot.is-asleep"), "sleeping mascot")
	shot(t, p, "redesign-7-asleep")
	click(t, p.Locator(".callout").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Wake Inkling"}), "wake")
	WaitUntil(t, 5*time.Second, "load requested", func() bool { return s.Backend.Stats().LoadCalls >= 1 })
	waitVisible(t, p.Locator(".model-chip:has-text('Ready')"), "ready after wake")
	s.AssertNoRuntimeErrors()
}

func TestRedesignToolsPopoverAndNarrowLayout(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	toolsBtn := p.Locator("#tools-trigger")
	click(t, toolsBtn, "tools")
	panel := p.Locator("#tools-panel[role='dialog']")
	waitVisible(t, panel, "tools popover")
	search := panel.Locator("#tool-search")
	before, _ := search.IsChecked()
	click(t, panel.Locator("label[for='tool-search']"), "toggle web search")
	WaitUntil(t, 3*time.Second, "web search toggled", func() bool { v, _ := search.IsChecked(); return v != before })
	shot(t, p, "redesign-8-tools-popover")
	press(t, search, "Escape")
	waitHidden(t, panel, "tools popover")

	// Phone-width layout: the sidebar is a modal off-canvas drawer.
	if err := p.SetViewportSize(390, 844); err != nil {
		t.Fatal(err)
	}
	drawerX := func() float64 {
		v, _ := p.Evaluate("document.getElementById('sidebar').getBoundingClientRect().right")
		f, _ := v.(float64)
		return f
	}
	waitVisible(t, p.Locator(".sidebar-scrim"), "scrim behind open drawer")
	click(t, p.Locator("#sidebar .sidebar-close"), "drawer close button")
	WaitUntil(t, 3*time.Second, "drawer slides off-canvas", func() bool { return drawerX() <= 0 })
	click(t, p.Locator("header button[aria-controls='sidebar']"), "header menu button")
	WaitUntil(t, 3*time.Second, "drawer slides in", func() bool { return drawerX() > 200 })
	time.Sleep(450 * time.Millisecond) // let the slide transition settle for the screenshot
	shot(t, p, "redesign-9-mobile-drawer")
	press(t, p.Locator("body"), "Escape")
	WaitUntil(t, 3*time.Second, "Escape closes the drawer", func() bool { return drawerX() <= 0 })
	shot(t, p, "redesign-10-mobile-chat")
	s.AssertNoRuntimeErrors()
}

// The settings dialog keeps one size across tabs (the panel scrolls), so
// switching sections never makes the modal jump or grow.
func TestRedesignSettingsDialogStableSize(t *testing.T) {
	for _, vp := range [][2]int{{1280, 900}, {390, 780}} {
		// Fresh load per viewport: narrow boots with the drawer closed.
		s := NewSession(t)
		p := s.Page
		if err := p.SetViewportSize(vp[0], vp[1]); err != nil {
			t.Fatalf("viewport: %v", err)
		}
		if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
			t.Fatalf("reload: %v", err)
		}
		waitVisible(t, p.Locator("#settings-trigger"), "settings trigger")
		if err := p.Locator("#settings-trigger").Click(); err != nil {
			t.Fatalf("open settings: %v", err)
		}
		waitVisible(t, p.Locator(".dialog-settings"), "settings dialog")
		first := -1.0
		for _, tab := range []string{"appearance", "model", "generation", "voice", "search", "integrations", "memory", "appearance"} {
			if err := p.Locator("#settings-tab-" + tab).Click(); err != nil {
				t.Fatalf("click tab %s: %v", tab, err)
			}
			WaitUntil(t, 3*time.Second, "tab "+tab+" active", func() bool {
				sel, _ := p.Locator("#settings-tab-" + tab).GetAttribute("aria-selected")
				return sel == "true"
			})
			box, err := p.Locator(".dialog-settings").BoundingBox()
			if err != nil || box == nil {
				t.Fatalf("dialog box: %v", err)
			}
			if first < 0 {
				first = box.Height
			} else if math.Abs(box.Height-first) > 1 {
				t.Fatalf("%dx%d: dialog height changed on %s tab: %.1f -> %.1f", vp[0], vp[1], tab, first, box.Height)
			}
			if box.Y+box.Height > float64(vp[1])+1 {
				t.Fatalf("%dx%d: dialog overflows viewport on %s tab", vp[0], vp[1], tab)
			}
		}
		if err := p.Keyboard().Press("Escape"); err != nil {
			t.Fatalf("close settings: %v", err)
		}
		WaitUntil(t, 3*time.Second, "settings closed", func() bool {
			n, _ := p.Locator(".dialog-settings").Count()
			return n == 0
		})
		s.AssertNoRuntimeErrors()
	}
}
