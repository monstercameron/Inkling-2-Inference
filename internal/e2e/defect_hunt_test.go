package e2e

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

func toNum(v any) float64 {
	switch x := v.(type) {
	case int:
		return float64(x)
	case int64:
		return float64(x)
	case float64:
		return x
	case float32:
		return float64(x)
	default:
		return -9999
	}
}

// TestDefectHuntAudit runs an adversarial UI defect hunt across geometry,
// responsive/RTL layouts, state sync, keyboard/focus, streaming, voice, and
// error recovery. Every confirmed defect is logged in one complete pass.
func TestDefectHuntAudit(t *testing.T) {
	findings := []string{}
	record := func(area, detail string) {
		msg := fmt.Sprintf("[%s] %s", area, detail)
		findings = append(findings, msg)
		t.Logf("DEFECT FOUND: %s", msg)
	}

	tinyPNG := []byte{
		0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
		0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
		0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08, 0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
		0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
		0x44, 0xae, 0x42, 0x60, 0x82,
	}

	// --- 1. Responsive, Mobile, TopBar, Popover, Archived Menu & RTL Geometry ---
	t.Run("ResponsiveGeometryPopoversAndMenus", func(t *testing.T) {
		s := NewSession(t, func(mb *MockBackend) { mb.SetModelState("unloaded") })
		p := s.Page
		waitVisible(t, p.Locator(".model-chip.state-unloaded"), "asleep chip")

		// A. Mobile 390x844 with model ASLEEP (topbar has Wake button + chip + browser + settings!)
		_ = p.SetViewportSize(390, 844)
		time.Sleep(250 * time.Millisecond)
		if vis, _ := p.Locator("#sidebar .sidebar-close").IsVisible(); vis {
			_ = p.Locator("#sidebar .sidebar-close").Click()
			time.Sleep(450 * time.Millisecond)
		}
		geom, _ := p.Evaluate(`() => {
			const ws = document.querySelector('.workspace').getBoundingClientRect();
			const tb = document.querySelector('.topbar');
			const tbRect = tb.getBoundingClientRect();
			const settingsBtn = document.getElementById('settings-trigger').getBoundingClientRect();
			const chip = document.querySelector('.model-chip');
			const chipSpans = [...chip.querySelectorAll(':scope > span')].map(el => ({
				cls: el.className,
				txt: el.textContent,
				disp: getComputedStyle(el).display
			}));
			return {
				winW: window.innerWidth,
				scrollW: document.documentElement.scrollWidth,
				tbScrollW: tb.scrollWidth,
				tbClientW: tb.clientWidth,
				settingsRight: Math.round(settingsBtn.right),
				wsLeft: Math.round(ws.left),
				wsWidth: Math.round(ws.width),
				chipTextVisible: chipSpans.some(s => s.cls === '' && s.disp !== 'none' && s.txt.trim() !== ''),
				chipSpans,
				tbRight: Math.round(tbRect.right)
			};
		}`)
		t.Logf("mobile 390px asleep geom: %+v", geom)
		if m, ok := geom.(map[string]any); ok {
			if sw := toNum(m["scrollW"]); sw > 391 {
				record("mobile-390", fmt.Sprintf("horizontal overflow scrollWidth=%v > 390", sw))
			}
			if sr := toNum(m["settingsRight"]); sr > 391 {
				record("topbar-390", fmt.Sprintf("TopBar overflows 390px viewport when Wake button is shown: #settings-trigger right=%v > 390 (tbScrollW=%v)", sr, m["tbScrollW"]))
			}
			if vis, _ := m["chipTextVisible"].(bool); !vis {
				record("mobile-640", fmt.Sprintf(".model-chip hides status label ('Asleep') at <=640px: %+v", m["chipSpans"]))
			}
		}

		// B. Composer popovers at 390px
		_ = p.Locator("#tools-trigger").Click()
		time.Sleep(150 * time.Millisecond)
		toolsRect, _ := p.Evaluate(`() => {
			const r = document.getElementById('tools-panel')?.getBoundingClientRect();
			return r ? {left: Math.round(r.left), right: Math.round(r.right), top: Math.round(r.top), bottom: Math.round(r.bottom)} : null;
		}`)
		if m, ok := toolsRect.(map[string]any); ok {
			if l, r := toNum(m["left"]), toNum(m["right"]); l < 0 || r > 390 {
				record("popover-390", fmt.Sprintf("#tools-panel clips outside 390px viewport: left=%v right=%v", l, r))
			}
		}
		_ = p.Keyboard().Press("Escape")
		time.Sleep(100 * time.Millisecond)

		if vis, _ := p.Locator("#voice-trigger").IsVisible(); vis {
			_ = p.Locator("#voice-trigger").Click()
			time.Sleep(150 * time.Millisecond)
			voiceRect, _ := p.Evaluate(`() => {
				const r = document.getElementById('voice-panel')?.getBoundingClientRect();
				return r ? {left: Math.round(r.left), right: Math.round(r.right), top: Math.round(r.top), bottom: Math.round(r.bottom)} : null;
			}`)
			if m, ok := voiceRect.(map[string]any); ok {
				if l, r := toNum(m["left"]), toNum(m["right"]); l < 0 || r > 390 {
					record("popover-390", fmt.Sprintf("#voice-panel clips outside 390px viewport: left=%v right=%v", l, r))
				}
			}
			_ = p.Keyboard().Press("Escape")
			time.Sleep(100 * time.Millisecond)
		}

		// C. Settings dialog geometry at 390x844
		_ = p.Locator("#settings-trigger").Click()
		waitVisible(t, p.Locator("[role='dialog']"), "settings at 390px")
		setGeom, _ := p.Evaluate(`() => {
			const dlg = document.querySelector('[role="dialog"]').getBoundingClientRect();
			const save = [...document.querySelectorAll('[role="dialog"] button')].find(b => b.textContent.includes('Save'))?.getBoundingClientRect();
			const panel = document.querySelector('[role="tabpanel"]');
			return {
				dlgLeft: Math.round(dlg.left),
				dlgRight: Math.round(dlg.right),
				dlgBottom: Math.round(dlg.bottom),
				saveRight: save ? Math.round(save.right) : -1,
				saveBottom: save ? Math.round(save.bottom) : -1,
				panelScrollW: panel ? panel.scrollWidth : 0,
				panelClientW: panel ? panel.clientWidth : 0
			};
		}`)
		t.Logf("mobile 390px settings geom: %+v", setGeom)
		if m, ok := setGeom.(map[string]any); ok {
			if psw, pcw := toNum(m["panelScrollW"]), toNum(m["panelClientW"]); psw > pcw+2 {
				record("settings-390", fmt.Sprintf("Settings tabpanel overflows horizontally at 390px: scrollW=%v > clientW=%v", psw, pcw))
			}
		}
		_ = p.Keyboard().Press("Escape")
		time.Sleep(200 * time.Millisecond)

		// D. Archived thread menu clipping at bottom of sidebar (desktop 1280x800)
		_ = p.SetViewportSize(1280, 800)
		time.Sleep(200 * time.Millisecond)
		if vis, _ := p.Locator("button[aria-label='Show conversations']").IsVisible(); vis {
			_ = p.Locator("button[aria-label='Show conversations']").Click()
			time.Sleep(250 * time.Millisecond)
		}
		// Archive one thread and expand Archived disclosure at bottom of sidebar
		_ = p.Locator("#sidebar button.btn-new").Click()
		time.Sleep(150 * time.Millisecond)
		_ = p.Locator("#sidebar nav.threads li.thread").First().Locator("button.menu-trigger").Click()
		time.Sleep(120 * time.Millisecond)
		_ = p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Archive"}).Click()
		waitVisible(t, p.Locator(".archived button.disclosure"), "archived disclosure")
		_ = p.Locator(".archived button.disclosure").Click()
		waitVisible(t, p.Locator("#archived-list li.thread"), "archived row")
		_ = p.Locator("#archived-list li.thread button.menu-trigger").First().Click()
		time.Sleep(200 * time.Millisecond)
		archMenu, _ := p.Evaluate(`() => {
			const sb = document.getElementById('sidebar').getBoundingClientRect();
			const menu = document.querySelector('#archived-list .menu')?.getBoundingClientRect();
			if (!menu) return null;
			return {menuBottom: Math.round(menu.bottom), sbBottom: Math.round(sb.bottom), winH: window.innerHeight};
		}`)
		t.Logf("archived menu geom: %+v", archMenu)
		if m, ok := archMenu.(map[string]any); ok {
			if mb, sb := toNum(m["menuBottom"]), toNum(m["sbBottom"]); mb > sb+2 {
				record("archived-menu", fmt.Sprintf("archived thread dropdown menu clipped below sidebar bottom: menuBottom=%v > sidebarBottom=%v (overflow:hidden)", mb, sb))
			}
		}
		_ = p.Keyboard().Press("Escape")

		// E. RTL Arabic desktop 1280px: check Tools & Voice popovers
		_ = p.Locator("#settings-trigger").Click()
		waitVisible(t, p.Locator("[role='dialog']"), "settings for RTL")
		_ = p.Locator("label[for='pref-locale-ar']").Click()
		time.Sleep(200 * time.Millisecond)
		_ = p.Keyboard().Press("Escape")
		time.Sleep(200 * time.Millisecond)
		_ = p.Locator("#tools-trigger").Click()
		time.Sleep(150 * time.Millisecond)
		rtlTools, _ := p.Evaluate(`() => {
			const r = document.getElementById('tools-panel')?.getBoundingClientRect();
			return r ? {left: Math.round(r.left), right: Math.round(r.right), winW: window.innerWidth} : null;
		}`)
		t.Logf("RTL 1280px tools-panel: %+v", rtlTools)
		if m, ok := rtlTools.(map[string]any); ok {
			if l, r := toNum(m["left"]), toNum(m["right"]); l < 0 || r > 1280 {
				record("rtl-popover", fmt.Sprintf("RTL #tools-panel overflows viewport: %+v", m))
			}
		}
		_ = p.Keyboard().Press("Escape")

		if errs := append(s.ConsoleErrors(), s.PageErrors()...); len(errs) > 0 {
			record("geom-runtime", fmt.Sprintf("runtime errors: %v", errs))
		}
	})

	// --- 2. Interactive Edge Cases: Fork, Image-Only Send, 12-Image Limit, Rename+Switch, Retry after Error ---
	t.Run("InteractiveEdgeCases", func(t *testing.T) {
		s := NewSession(t)
		p := s.Page
		waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")

		// A. Image-only send (no text) by clicking Send button directly
		_ = p.Locator("#gwc-file-picker").SetInputFiles([]playwright.InputFile{
			{Name: "only.png", MimeType: "image/png", Buffer: tinyPNG},
		})
		waitVisible(t, p.Locator("ul.attachments li.att-chip:has-text('only.png')"), "only.png chip")
		_ = p.Locator("button.send-btn").Click()
		if err := p.Locator(".msg-user img").First().WaitFor(playwright.LocatorWaitForOptions{
			State:   playwright.WaitForSelectorStateVisible,
			Timeout: playwright.Float(4000),
		}); err != nil {
			record("image-only-send", "clicking Send with image attachment and empty text did not send the message")
		}
		waitVisible(t, p.Locator(".msg-assistant .msg-actions"), "reply actions after image-only send")

		// B. Fork button ('Start a new conversation from here') on assistant message
		beforeThreads, _ := p.Locator("#sidebar nav.threads li.thread").Count()
		forkBtn := p.Locator(".msg-assistant").First().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Start a new conversation from here"})
		if vis, _ := forkBtn.IsVisible(); !vis {
			record("fork", "Fork button not visible on completed assistant message")
		} else {
			_ = forkBtn.Click()
			time.Sleep(300 * time.Millisecond)
			afterThreads, _ := p.Locator("#sidebar nav.threads li.thread").Count()
			if afterThreads != beforeThreads+1 {
				record("fork", fmt.Sprintf("Fork did not create a new thread: before=%d after=%d", beforeThreads, afterThreads))
			}
		}

		// C. Upload 12 images -> verify MaxImageAttachments=10 cap + toast
		twelve := make([]playwright.InputFile, 12)
		for i := range twelve {
			twelve[i] = playwright.InputFile{Name: fmt.Sprintf("pic%d.png", i), MimeType: "image/png", Buffer: tinyPNG}
		}
		_ = p.Locator("#gwc-file-picker").SetInputFiles(twelve)
		time.Sleep(450 * time.Millisecond)
		chipCnt, _ := p.Locator("ul.attachments li.att-chip").Count()
		limitToast, _ := p.Locator(".toast:has-text('Image limit reached')").Count()
		t.Logf("12-image upload: chips=%d limitToast=%d", chipCnt, limitToast)
		if chipCnt != 10 {
			record("attachments-cap", fmt.Sprintf("expected 10 image chips after uploading 12, got %d", chipCnt))
		}
		if limitToast == 0 {
			record("attachments-cap", "uploading 12 images did not show 'Image limit reached' toast")
		}
		// Clear attachments by switching to a fresh thread? WAIT: check if attachments clear when switching threads!
		_ = p.Locator("#sidebar button.btn-new").Click()
		time.Sleep(200 * time.Millisecond)
		if leakedAtts, _ := p.Locator("ul.attachments li.att-chip").Count(); leakedAtts > 0 {
			record("thread-switch-draft", fmt.Sprintf("creating/switching to a new thread kept %d pending attachments from the previous thread!", leakedAtts))
		}

		// D. Check if switching threads while composer has typed draft keeps or clears draft unexpectedly, AND rename+switch!
		_ = p.Locator("#sidebar nav.threads li.thread").First().Locator("button.menu-trigger").Click()
		time.Sleep(120 * time.Millisecond)
		_ = p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Rename"}).Click()
		waitVisible(t, p.Locator("#sidebar input.rename-input"), "rename input")
		// Click a different thread while rename input is open
		_ = p.Locator("#sidebar nav.threads li.thread").Nth(1).Locator("button.thread-link").Click()
		time.Sleep(250 * time.Millisecond)
		if stillRenaming, _ := p.Locator("#sidebar input.rename-input").IsVisible(); stillRenaming {
			record("rename-switch", "switching threads while inline rename was open left rename input open")
		}

		// E. Voice engine switch in Settings Voice tab -> check Composer quick-voice #voice-engine & #voice-name DOM value sync!
		_ = p.Locator("#settings-trigger").Click()
		waitVisible(t, p.Locator("[role='dialog']"), "settings for voice sync")
		_ = p.Locator("#settings-tab-voice").Click()
		waitVisible(t, p.Locator(".voice-engine:has-text('Kokoro')"), "Kokoro engine card")
		_ = p.Locator(".voice-engine:has-text('Kokoro') button.chip:has-text('af_bella')").Click()
		time.Sleep(350 * time.Millisecond)
		_ = p.Keyboard().Press("Escape")
		time.Sleep(200 * time.Millisecond)
		_ = p.Locator("#voice-trigger").Click()
		waitVisible(t, p.Locator("#voice-panel"), "quick voice panel after Settings switch")
		engVal, _ := p.Locator("#voice-engine").InputValue()
		voiceVal, _ := p.Locator("#voice-name").InputValue()
		t.Logf("quick-voice selects after switching to kokoro/af_bella: engine=%q voice=%q", engVal, voiceVal)
		if engVal != "kokoro" {
			record("voice-select-sync", fmt.Sprintf("Composer #voice-engine DOM value=%q expected 'kokoro' after switching in Settings", engVal))
		}
		if voiceVal != "af_bella" {
			record("voice-select-sync", fmt.Sprintf("Composer #voice-name DOM value=%q expected 'af_bella' after switching in Settings", voiceVal))
		}
		_ = p.Keyboard().Press("Escape")
		time.Sleep(150 * time.Millisecond)

		// F. Skip link '#composer-input' actually moves focus
		_ = p.Locator("a.skip-link[href='#composer-input']").Focus()
		_ = p.Keyboard().Press("Enter")
		time.Sleep(150 * time.Millisecond)
		activeSkip, _ := p.Evaluate(`document.activeElement?.id || ''`)
		if activeSkip != "composer-input" {
			record("skip-link", fmt.Sprintf("activating skip-to-composer link left focus on %q instead of 'composer-input'", activeSkip))
		}

		// G. Error message Retry button
		_ = p.Locator("#composer-input").Fill("error-chat fail once")
		_ = p.Locator("#composer-input").Press("Enter")
		waitVisible(t, p.Locator(".msg-assistant.is-error"), "error bubble")
		// Check if user bubble has Retry button (or only assistant bubble has Retry)
		asstRetry := p.Locator(".msg-assistant.is-error").Last().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Try again"})
		if vis, _ := asstRetry.IsVisible(); !vis {
			// Check what label chat.retry has
			btns, _ := p.Locator(".msg-assistant.is-error .msg-actions button").EvaluateAll(`els => els.map(e => e.getAttribute('aria-label'))`)
			t.Logf("error assistant action buttons: %+v", btns)
		}

		// H. Check console/page errors (excluding our intentional 500 from error-chat)
		for _, ce := range s.ConsoleErrors() {
			if !strings.Contains(ce, "status of 500") {
				record("interactive-console", ce)
			}
		}
		for _, pe := range s.PageErrors() {
			record("interactive-pageerr", pe)
		}
	})

	// --- 3. Multi-round Tool Turn + Auto-Speak Highlight & Rapid Read-Aloud Toggle ---
	t.Run("VoiceMultiRoundAndToggle", func(t *testing.T) {
		s := NewSession(t)
		p := s.Page
		waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")

		// Enable Auto-speak
		_ = p.Locator("#voice-trigger").Click()
		waitVisible(t, p.Locator("#voice-panel"), "voice panel")
		_ = p.Locator("label[for='voice-autospeak']").Click()
		_ = p.Keyboard().Press("Escape")

		// Trigger multi-round tool turn -> check if .msg-assistant gets .is-speaking at any point
		_ = p.Locator("#composer-input").Fill("trigger-tool with autospeak")
		_ = p.Locator("#composer-input").Press("Enter")
		sawSpeaking := false
		deadline := time.Now().Add(4 * time.Second)
		for time.Now().Before(deadline) {
			if cnt, _ := p.Locator(".msg-assistant.is-speaking").Count(); cnt > 0 {
				sawSpeaking = true
				break
			}
			if done, _ := p.Locator(".msg-assistant .md:has-text('All set!')").IsVisible(); done && s.Backend.Stats().TTSCalls > 0 {
				time.Sleep(150 * time.Millisecond)
				if cnt, _ := p.Locator(".msg-assistant.is-speaking").Count(); cnt > 0 {
					sawSpeaking = true
				}
				break
			}
			time.Sleep(40 * time.Millisecond)
		}
		t.Logf("multi-round auto-speak: ttsCalls=%d sawSpeakingHighlight=%v", s.Backend.Stats().TTSCalls, sawSpeaking)
		if s.Backend.Stats().TTSCalls > 0 && !sawSpeaking {
			record("voice-multiround-highlight", "multi-round tool turn spoke via TTS (speech.msgID switched to round-2 msg ID) so collapsed turn anchor never received .is-speaking highlight or Stop button")
		}

		// Also check if TTS metric renders on the collapsed multi-round bubble after speech finishes!
		time.Sleep(800 * time.Millisecond)
		if ttsMetric, _ := p.Locator(".msg-assistant .metrics:has-text('Speech ')").Count(); s.Backend.Stats().TTSCalls > 0 && ttsMetric == 0 {
			record("voice-multiround-metrics", "multi-round tool turn TTS metric was written to round-2 message instead of collapsed anchor or dropped")
		}

		if errs := append(s.ConsoleErrors(), s.PageErrors()...); len(errs) > 0 {
			record("voice-runtime", fmt.Sprintf("runtime errors: %v", errs))
		}
	})

	t.Logf("=== ROUND 2 DEFECT HUNT SUMMARY (%d defects confirmed live) ===", len(findings))
	for i, f := range findings {
		t.Logf("  %d. %s", i+1, f)
	}
}
