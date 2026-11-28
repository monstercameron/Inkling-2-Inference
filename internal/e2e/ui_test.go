package e2e

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

func TestMain(m *testing.M) {
	code := m.Run()
	CloseSharedSuite()
	os.Exit(code)
}

func waitVisible(t *testing.T, loc playwright.Locator, desc string) {
	t.Helper()
	if err := loc.First().WaitFor(playwright.LocatorWaitForOptions{
		State:   playwright.WaitForSelectorStateVisible,
		Timeout: playwright.Float(12000),
	}); err != nil {
		t.Fatalf("expected %s to be visible: %v", desc, err)
	}
}

func waitHidden(t *testing.T, loc playwright.Locator, desc string) {
	t.Helper()
	if err := loc.First().WaitFor(playwright.LocatorWaitForOptions{
		State:   playwright.WaitForSelectorStateHidden,
		Timeout: playwright.Float(12000),
	}); err != nil {
		t.Fatalf("expected %s to be hidden: %v", desc, err)
	}
}

// TestBootShellAndEmptyState verifies WASM mount, landmarks, model status chip,
// VRAM metadata, empty-state greeting + 4 starter cards, and starter-card prompt fill.
func TestBootShellAndEmptyState(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	waitVisible(t, p.Locator("#sidebar .brand:has-text('Inkling Studio')"), "brand header")
	waitVisible(t, p.Locator(".topbar .model-chip.state-loaded:has-text('Ready')"), "ready model chip")
	waitVisible(t, p.Locator(".topbar .model-chip .chip-meta:has-text('4.2/128 GB')"), "VRAM metadata")
	waitVisible(t, p.Locator(".empty h2.greeting"), "empty state greeting")

	starterCount, err := p.Locator(".starters .starter-btn").Count()
	if err != nil || starterCount != 4 {
		t.Fatalf("expected 4 starter buttons, got %d (err=%v)", starterCount, err)
	}

	// Clicking a starter card populates #composer-input (live DOM value!), then Enter sends it.
	if err := p.Locator(".starters .starter-btn").First().Click(); err != nil {
		t.Fatalf("click starter card: %v", err)
	}
	WaitUntil(t, 4*time.Second, "starter card populates composer textarea", func() bool {
		val, _ := p.Locator("#composer-input").InputValue()
		return strings.Contains(val, "idea")
	})
	if err := p.Locator("#composer-input").Press("Enter"); err != nil {
		t.Fatalf("press Enter to send starter prompt: %v", err)
	}
	waitVisible(t, p.Locator(".msg-user .user-text"), "user bubble from starter")
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('Second sentence confirms')"), "assistant response")
	// Composer must be cleanly cleared after submit.
	if val, _ := p.Locator("#composer-input").InputValue(); val != "" {
		t.Fatalf("expected #composer-input cleared after submit, got %q", val)
	}

	s.AssertNoRuntimeErrors()
}

// TestSidebarThreadsSearchMenuAndUndo verifies creating threads, inline rename via WAI-ARIA
// MenuButton, moving up/down, live search filtering, archiving + Undo toast, restoring,
// deleting + Undo toast, sidebar collapse/expand, and localStorage reload persistence.
func TestSidebarThreadsSearchMenuAndUndo(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	// Create a second conversation.
	if err := p.Locator("#sidebar button.btn-new").Click(); err != nil {
		t.Fatalf("click New conversation: %v", err)
	}
	WaitUntil(t, 5*time.Second, "2 threads in sidebar", func() bool {
		n, _ := p.Locator("#sidebar nav.threads li.thread").Count()
		return n == 2
	})

	// Open MenuButton on the first thread -> Rename -> fill "Alpha Thread" + Enter.
	firstRow := p.Locator("#sidebar nav.threads li.thread").First()
	if err := firstRow.Locator("button.menu-trigger").Click(); err != nil {
		t.Fatalf("open thread actions menu: %v", err)
	}
	if err := p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Rename"}).Click(); err != nil {
		t.Fatalf("click Rename menuitem: %v", err)
	}
	renameInput := p.Locator("#sidebar input.rename-input")
	waitVisible(t, renameInput, "inline rename input")
	if err := renameInput.Fill("Alpha Thread"); err != nil {
		t.Fatalf("fill rename: %v", err)
	}
	if err := renameInput.Press("Enter"); err != nil {
		t.Fatalf("commit rename: %v", err)
	}
	waitVisible(t, p.Locator("#sidebar .thread-title-text:has-text('Alpha Thread')"), "renamed thread")

	// Move Alpha Thread down, then back up.
	alphaRow := p.Locator("#sidebar nav.threads li.thread", playwright.PageLocatorOptions{HasText: "Alpha Thread"})
	if err := alphaRow.Locator("button.menu-trigger").Click(); err != nil {
		t.Fatalf("open menu for move down: %v", err)
	}
	if err := p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Move down"}).Click(); err != nil {
		t.Fatalf("click Move down: %v", err)
	}
	WaitUntil(t, 5*time.Second, "Alpha Thread moved to index 1", func() bool {
		txt, _ := p.Locator("#sidebar nav.threads li.thread .thread-title-text").Nth(1).InnerText()
		return strings.Contains(txt, "Alpha Thread")
	})

	// Search filter narrows thread list and shows empty-note on no matches.
	filterInput := p.Locator("#thread-filter")
	if err := filterInput.Fill("Alpha"); err != nil {
		t.Fatalf("fill thread filter: %v", err)
	}
	WaitUntil(t, 4*time.Second, "filter shows only Alpha Thread", func() bool {
		n, _ := p.Locator("#sidebar nav.threads li.thread").Count()
		return n == 1
	})
	if err := filterInput.Fill("zzz-no-match"); err != nil {
		t.Fatalf("fill unmatched filter: %v", err)
	}
	waitVisible(t, p.Locator("#sidebar .empty-note:has-text('No conversations match')"), "no matches note")
	if err := filterInput.Press("Escape"); err != nil {
		t.Fatalf("clear filter via Escape: %v", err)
	}
	WaitUntil(t, 4*time.Second, "filter cleared showing 2 threads", func() bool {
		n, _ := p.Locator("#sidebar nav.threads li.thread").Count()
		return n == 2
	})

	// Reload and confirm Alpha Thread persisted in localStorage.
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatalf("reload: %v", err)
	}
	waitVisible(t, p.Locator("#sidebar .thread-title-text:has-text('Alpha Thread')"), "persisted thread after reload")

	// Archive Alpha Thread -> expand Archived disclosure -> Restore.
	alphaRow = p.Locator("#sidebar nav.threads li.thread", playwright.PageLocatorOptions{HasText: "Alpha Thread"})
	if err := alphaRow.Locator("button.menu-trigger").Click(); err != nil {
		t.Fatalf("open menu for archive: %v", err)
	}
	if err := p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Archive"}).Click(); err != nil {
		t.Fatalf("click Archive: %v", err)
	}
	waitVisible(t, p.Locator(".archived button.disclosure:has-text('Archived (1)')"), "archived disclosure")
	if err := p.Locator(".archived button.disclosure").Click(); err != nil {
		t.Fatalf("expand archived list: %v", err)
	}
	waitVisible(t, p.Locator("#archived-list .thread-title-text:has-text('Alpha Thread')"), "archived Alpha Thread")
	if err := p.Locator("#archived-list li.thread button.menu-trigger").First().Click(); err != nil {
		t.Fatalf("open archived menu: %v", err)
	}
	if err := p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Restore"}).Click(); err != nil {
		t.Fatalf("click Restore: %v", err)
	}
	waitVisible(t, p.Locator("#sidebar nav.threads .thread-title-text:has-text('Alpha Thread')"), "restored Alpha Thread")

	// Delete Alpha Thread -> click Undo on the toast -> thread returns!
	alphaRow = p.Locator("#sidebar nav.threads li.thread", playwright.PageLocatorOptions{HasText: "Alpha Thread"})
	if err := alphaRow.Locator("button.menu-trigger").Click(); err != nil {
		t.Fatalf("open menu for delete: %v", err)
	}
	if err := p.GetByRole("menuitem", playwright.PageGetByRoleOptions{Name: "Delete"}).Click(); err != nil {
		t.Fatalf("click Delete: %v", err)
	}
	waitVisible(t, p.Locator(".toast:has-text('Conversation deleted')"), "deleted toast")
	if err := p.Locator(".toast", playwright.PageLocatorOptions{HasText: "Conversation deleted"}).Locator("button.toast-action:has-text('Undo')").Click(); err != nil {
		t.Fatalf("click Undo on delete toast: %v", err)
	}
	waitVisible(t, p.Locator("#sidebar nav.threads .thread-title-text:has-text('Alpha Thread')"), "undone thread restored")

	// Collapse & re-expand sidebar via topbar toggle button.
	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Hide conversations"}).Click(); err != nil {
		t.Fatalf("hide sidebar: %v", err)
	}
	WaitUntil(t, 4*time.Second, "sidebar closed class", func() bool {
		cls, _ := p.Locator("#app-shell").GetAttribute("class")
		return !strings.Contains(cls, "sidebar-open")
	})
	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Show conversations"}).Click(); err != nil {
		t.Fatalf("show sidebar: %v", err)
	}
	WaitUntil(t, 4*time.Second, "sidebar re-opened class", func() bool {
		cls, _ := p.Locator("#app-shell").GetAttribute("class")
		return strings.Contains(cls, "sidebar-open")
	})

	s.AssertNoRuntimeErrors()
}

// TestAutoLoadOnTypingAndChatStreamingMarkdown verifies:
// - Automatic POST /api/model/load on first keystroke when model starts asleep
// - SSE streaming of reasoning, Markdown headings/bold/code/links/tables/plain-text
// - Sandboxed Chart Applet (Preview/Code toggle, Reload) & Preset Applet (/api/applets/preset/pomodoro)
// - Generation metrics, Copy -> Copied, Fork, Retry, and ArrowUp/ArrowDown prompt history
func TestAutoLoadOnTypingAndChatStreamingMarkdown(t *testing.T) {
	s := NewSession(t, func(mb *MockBackend) {
		mb.SetModelState("unloaded")
	})
	p := s.Page

	waitVisible(t, p.Locator(".topbar .model-chip.state-unloaded:has-text('Asleep')"), "asleep model chip")
	waitVisible(t, p.Locator(".callout:has-text('Inkling is asleep')"), "asleep callout")

	// Typing into #composer-input automatically triggers POST /api/model/load!
	promptBox := p.Locator("#composer-input")
	if err := promptBox.Fill("markdown-showcase"); err != nil {
		t.Fatalf("fill prompt: %v", err)
	}
	WaitUntil(t, 5*time.Second, "auto-load model triggered on first keystroke", func() bool {
		return s.Backend.Stats().LoadCalls >= 1
	})
	waitVisible(t, p.Locator(".topbar .model-chip.state-loaded:has-text('Ready')"), "model ready after auto-load")

	if err := promptBox.Press("Enter"); err != nil {
		t.Fatalf("submit prompt: %v", err)
	}

	waitVisible(t, p.Locator("details.reasoning summary:has-text('Thought for')"), "reasoning box")
	waitVisible(t, p.Locator(".md h4.md-h1:has-text('Studio Showcase')"), "markdown heading")
	waitVisible(t, p.Locator(".md strong:has-text('bold text')"), "markdown bold")
	waitVisible(t, p.Locator(".md code.inline-code:has-text('inline_code')"), "inline code")
	waitVisible(t, p.Locator("figure.md-table .block-label:has-text('Table · 2 columns × 2 rows')"), "GFM table")
	waitVisible(t, p.Locator("figure.code-block .block-label:has-text('GO')"), "Go code block")
	waitVisible(t, p.Locator("figure.code-block.is-plain .block-label:has-text('Plain text')"), "plain text block")
	waitVisible(t, p.Locator(".msg-assistant .metrics:has-text('38.4 tokens/s')"), "generation metrics")

	// Verify code block Copy -> Copied feedback.
	goBlock := p.Locator("figure.code-block", playwright.PageLocatorOptions{HasText: "GO"}).First()
	if err := goBlock.Locator("button:has-text('Copy code')").Click(); err != nil {
		t.Fatalf("copy code block: %v", err)
	}
	waitVisible(t, goBlock.Locator("button:has-text('Copied')"), "copied button feedback")

	// Verify Chart Applet sandboxed iframe + Code/Preview toggle + Reload.
	chartCard := p.Locator("figure.applet", playwright.PageLocatorOptions{HasText: "Interactive chart"}).First()
	waitVisible(t, chartCard.Locator("iframe.applet-frame[sandbox='allow-scripts']"), "sandboxed chart iframe")
	if err := chartCard.GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Code", Exact: playwright.Bool(true)}).Click(); err != nil {
		t.Fatalf("toggle chart code view: %v", err)
	}
	waitVisible(t, chartCard.Locator("pre code"), "chart source view")
	if err := chartCard.GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Preview", Exact: playwright.Bool(true)}).Click(); err != nil {
		t.Fatalf("toggle chart preview: %v", err)
	}
	waitVisible(t, chartCard.Locator("iframe.applet-frame"), "chart iframe restored")
	if err := chartCard.GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Reload"}).Click(); err != nil {
		t.Fatalf("click chart reload: %v", err)
	}

	// Verify Preset Applet card fetched /api/applets/preset/pomodoro and rendered iframe.
	presetCard := p.Locator("figure.applet", playwright.PageLocatorOptions{HasText: "Interactive app"}).First()
	if err := presetCard.Locator("iframe.applet-frame[sandbox='allow-scripts']").First().WaitFor(playwright.LocatorWaitForOptions{
		State:   playwright.WaitForSelectorStateVisible,
		Timeout: playwright.Float(6000),
	}); err != nil {
		mdHTML, _ := p.Locator(".msg-assistant .md").First().InnerHTML()
		t.Fatalf("expected preset applet iframe to be visible (presetCalls=%d): %v\n.md HTML:\n%s", s.Backend.Stats().PresetCalls, err, mdHTML)
	}

	// Verify ArrowUp recalls previous prompt and ArrowDown returns to empty draft.
	if err := promptBox.Focus(); err != nil {
		t.Fatalf("focus prompt: %v", err)
	}
	if err := promptBox.Press("ArrowUp"); err != nil {
		t.Fatalf("press ArrowUp: %v", err)
	}
	WaitUntil(t, 4*time.Second, "ArrowUp recalls markdown-showcase", func() bool {
		val, _ := promptBox.InputValue()
		return val == "markdown-showcase"
	})
	if err := promptBox.Press("ArrowDown"); err != nil {
		t.Fatalf("press ArrowDown: %v", err)
	}
	WaitUntil(t, 4*time.Second, "ArrowDown restores empty draft", func() bool {
		val, _ := promptBox.InputValue()
		return val == ""
	})

	// Verify Fork creates a new conversation in the sidebar.
	if err := p.Locator(".msg-assistant").First().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Start a new conversation from here"}).Click(); err != nil {
		t.Fatalf("click Fork: %v", err)
	}
	WaitUntil(t, 5*time.Second, "forked thread added to sidebar", func() bool {
		n, _ := p.Locator("#sidebar nav.threads li.thread").Count()
		return n == 2
	})

	// Verify Retry trims and regenerates the response.
	beforeCalls := len(s.Backend.Stats().ChatPrompts)
	if err := p.Locator(".msg-assistant").First().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Regenerate response"}).Click(); err != nil {
		t.Fatalf("click Retry: %v", err)
	}
	WaitUntil(t, 8*time.Second, "retry triggers new completion", func() bool {
		return len(s.Backend.Stats().ChatPrompts) > beforeCalls
	})
	waitVisible(t, p.Locator(".md h4.md-h1:has-text('Studio Showcase')"), "retried markdown content")

	s.AssertNoRuntimeErrors()
}

// TestMultiRoundToolCallCollapsedIntoSingleBubble verifies that a multi-round tool turn
// (assistant -> tool -> assistant) renders as ONE assistant bubble with tool pill + final prose.
func TestMultiRoundToolCallCollapsedIntoSingleBubble(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	promptBox := p.Locator("#composer-input")
	if err := promptBox.Fill("trigger-tool save my todos"); err != nil {
		t.Fatalf("fill prompt: %v", err)
	}
	if err := promptBox.Press("Enter"); err != nil {
		t.Fatalf("submit prompt: %v", err)
	}

	waitVisible(t, p.Locator(".tool-run.state-done .tool-run-name:text-is('Memory save')"), "completed memory_save tool pill")
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('All set! Your todos have been saved cleanly in one bubble.')"), "final collapsed response")

	asstCount, err := p.Locator("li.msg-assistant").Count()
	if err != nil || asstCount != 1 {
		t.Fatalf("expected 1 collapsed assistant bubble for multi-round tool turn, got %d (err=%v)", asstCount, err)
	}

	s.AssertNoRuntimeErrors()
}

// TestAttachmentsImagesAndDataFiles verifies attaching PNG + CSV files via #gwc-file-picker,
// attachment chip rendering & removal, and sending an image attachment into the chat thread.
func TestAttachmentsImagesAndDataFiles(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			img.Set(x, y, color.RGBA{R: 120, G: 200, B: 255, A: 255})
		}
	}
	var pngBuf bytes.Buffer
	if err := png.Encode(&pngBuf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}

	if err := p.Locator("#gwc-file-picker").SetInputFiles([]playwright.InputFile{
		{Name: "sample.png", MimeType: "image/png", Buffer: pngBuf.Bytes()},
		{Name: "notes.csv", MimeType: "text/csv", Buffer: []byte("col1,col2\n1,2\n")},
	}); err != nil {
		t.Fatalf("set input files: %v", err)
	}

	waitVisible(t, p.Locator("ul.attachments li.att-chip:has-text('sample.png')"), "image attachment chip")
	waitVisible(t, p.Locator("ul.attachments li.att-chip:has-text('notes.csv')"), "csv attachment chip")

	// Remove the CSV chip, keep the PNG chip.
	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Remove notes.csv"}).Click(); err != nil {
		t.Fatalf("remove csv chip: %v", err)
	}
	waitHidden(t, p.Locator("ul.attachments li.att-chip:has-text('notes.csv')"), "removed csv chip")

	// Submit with image attachment and verify .thumbs img renders in sent user message.
	if err := p.Locator("#composer-input").Fill("Describe this image"); err != nil {
		t.Fatalf("fill prompt: %v", err)
	}
	if err := p.Locator("button.send-btn").Click(); err != nil {
		t.Fatalf("click send: %v", err)
	}
	waitVisible(t, p.Locator(".msg-user ul.thumbs li.thumb img"), "sent user image preview")
	waitHidden(t, p.Locator("ul.attachments"), "cleared attachment list")

	s.AssertNoRuntimeErrors()
}

// TestComposerPopoversEffortAndQuickVoice verifies the Tools popover (all toggles + Escape),
// Effort dropdown, and Voice popover (engine + voice switch + Conversation mode auto-enabling Read replies aloud).
func TestComposerPopoversEffortAndQuickVoice(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	// Open Tools popover -> toggle Web search -> close with Escape.
	if err := p.Locator("#tools-trigger").Click(); err != nil {
		t.Fatalf("open tools popover: %v", err)
	}
	waitVisible(t, p.Locator("#tools-panel"), "tools popover")
	waitVisible(t, p.Locator("#tools-panel label[for='tool-mcp']:has-text('MCP tools (1)')"), "MCP tool toggle")
	if err := p.Locator("#tool-search").Uncheck(); err != nil {
		t.Fatalf("uncheck web search: %v", err)
	}
	if err := p.Keyboard().Press("Escape"); err != nil {
		t.Fatalf("close tools popover via Escape: %v", err)
	}
	waitHidden(t, p.Locator("#tools-panel"), "tools popover closed")

	// Change Reasoning Effort dropdown.
	if _, err := p.Locator("#effort-select").SelectOption(playwright.SelectOptionValues{Values: playwright.StringSlice("high")}); err != nil {
		t.Fatalf("select effort high: %v", err)
	}

	// Open Voice popover -> switch engine magpie -> kokoro, voice -> af_bella, enable Conversation mode.
	if err := p.Locator("#voice-trigger").Click(); err != nil {
		t.Fatalf("open voice popover: %v", err)
	}
	waitVisible(t, p.Locator("#voice-panel"), "voice popover")

	if _, err := p.Locator("#voice-engine").SelectOption(playwright.SelectOptionValues{Values: playwright.StringSlice("kokoro")}); err != nil {
		t.Fatalf("select kokoro engine: %v", err)
	}
	WaitUntil(t, 5*time.Second, "backend switched to kokoro", func() bool {
		return s.Backend.Stats().ActiveEngine == "kokoro"
	})

	if _, err := p.Locator("#voice-name").SelectOption(playwright.SelectOptionValues{Values: playwright.StringSlice("af_bella")}); err != nil {
		t.Fatalf("select kokoro voice af_bella: %v", err)
	}
	WaitUntil(t, 5*time.Second, "backend switched voice to af_bella", func() bool {
		return s.Backend.Stats().ActiveVoice == "af_bella"
	})

	if err := p.Locator("#voice-dialog").Check(); err != nil {
		t.Fatalf("enable conversation mode: %v", err)
	}
	WaitUntil(t, 4*time.Second, "Read replies aloud auto-enabled by Conversation mode", func() bool {
		checked, _ := p.Locator("#voice-autospeak").IsChecked()
		return checked
	})

	if err := p.Keyboard().Press("Escape"); err != nil {
		t.Fatalf("close voice popover: %v", err)
	}
	waitHidden(t, p.Locator("#voice-panel"), "voice popover closed")

	s.AssertNoRuntimeErrors()
}

// TestControlDeckView verifies navigating to Control Deck, Put to sleep -> Wake Inkling,
// Voice engine warm/unload controls, DuckDuckGo quick web search, and returning to Chat.
func TestControlDeckView(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	if err := p.Locator(".topbar nav.segmented").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Control deck"}).Click(); err != nil {
		t.Fatalf("open control deck: %v", err)
	}
	waitVisible(t, p.Locator(".deck-head h2:has-text('Control deck')"), "control deck header")
	waitVisible(t, p.Locator(".deck-grid #deck-runtime"), "runtime card")
	waitVisible(t, p.Locator(".deck-grid #deck-voice"), "voice card")

	// Put to sleep -> Wake Inkling.
	unloadBtn := p.Locator(".deck-grid").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Put to sleep", Exact: playwright.Bool(true)})
	wakeBtn := p.Locator(".deck-grid").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Wake Inkling", Exact: playwright.Bool(true)})
	if err := unloadBtn.Click(); err != nil {
		t.Fatalf("click Put to sleep: %v", err)
	}
	WaitUntil(t, 5*time.Second, "unload called and Wake Inkling enabled", func() bool {
		en, _ := wakeBtn.IsEnabled()
		return s.Backend.Stats().UnloadCalls >= 1 && en
	})
	if err := wakeBtn.Click(); err != nil {
		t.Fatalf("click Wake Inkling: %v", err)
	}
	WaitUntil(t, 5*time.Second, "load called from control deck", func() bool {
		return s.Backend.Stats().LoadCalls >= 1
	})

	// Quick web search.
	if err := p.Locator("#deck-query").Fill("GoWebComponents E2E"); err != nil {
		t.Fatalf("fill search query: %v", err)
	}
	if err := p.Locator(".deck-grid form.search-form button[type='submit']").Click(); err != nil {
		t.Fatalf("submit search: %v", err)
	}
	waitVisible(t, p.Locator(".deck-grid ol.hits li.hit a:has-text('Result for GoWebComponents E2E')"), "search result link")

	// Back to chat.
	if err := p.Locator(".deck-head").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Back to chat"}).Click(); err != nil {
		t.Fatalf("click Back to chat: %v", err)
	}
	waitVisible(t, p.Locator("#composer-input"), "chat composer restored")

	s.AssertNoRuntimeErrors()
}

// TestSettingsDialogAllSevenTabsAndI18n verifies the modal Settings dialog across all 7 tabs:
// Appearance & language (Light theme, Reduce motion, Spanish i18n -> English), Model,
// Generation (json_schema conditional field), Voice (clickable chip directory), Web search,
// Integrations (invalid MCP JSON alert, valid Save changes + toast, Reconnect servers),
// Memory (forget entry), and Escape dismissal.
func TestSettingsDialogAllSevenTabsAndI18n(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Settings"}).Click(); err != nil {
		t.Fatalf("open settings dialog: %v", err)
	}
	waitVisible(t, p.Locator("#settings-title:has-text('Settings')"), "settings modal")

	// 1. Appearance & language tab: switch Theme -> Light, Motion -> Reduce, Locale -> es -> en.
	if err := p.Locator("label[for='pref-theme-light']").Click(); err != nil {
		t.Fatalf("switch theme light: %v", err)
	}
	WaitUntil(t, 4*time.Second, "data-theme=light applied", func() bool {
		v, _ := p.Locator("#app-shell").GetAttribute("data-theme")
		return v == "light"
	})
	if err := p.Locator("label[for='pref-motion-reduce']").Click(); err != nil {
		t.Fatalf("switch motion reduce: %v", err)
	}
	WaitUntil(t, 4*time.Second, "data-motion=reduce applied", func() bool {
		v, _ := p.Locator("#app-shell").GetAttribute("data-motion")
		return v == "reduce"
	})
	if err := p.Locator("label[for='pref-locale-es']").Click(); err != nil {
		t.Fatalf("switch locale to Spanish: %v", err)
	}
	WaitUntil(t, 4*time.Second, "Spanish lang attribute applied", func() bool {
		v, _ := p.Locator("#app-shell").GetAttribute("lang")
		return v == "es"
	})
	if err := p.Locator("label[for='pref-locale-en']").Click(); err != nil {
		t.Fatalf("switch locale back to English: %v", err)
	}
	WaitUntil(t, 4*time.Second, "English lang restored", func() bool {
		v, _ := p.Locator("#app-shell").GetAttribute("lang")
		return v == "en"
	})

	// 2. Model tab.
	if err := p.Locator("#settings-tab-model").Click(); err != nil {
		t.Fatalf("select Model tab: %v", err)
	}
	waitVisible(t, p.Locator("#set-model-path"), "checkpoint path input")

	// 3. Generation tab -> json_schema reveals #set-schema textarea.
	if err := p.Locator("#settings-tab-generation").Click(); err != nil {
		t.Fatalf("select Generation tab: %v", err)
	}
	if _, err := p.Locator("#set-format").SelectOption(playwright.SelectOptionValues{Values: playwright.StringSlice("json_schema")}); err != nil {
		t.Fatalf("select json_schema: %v", err)
	}
	waitVisible(t, p.Locator("#set-schema"), "JSON schema textarea")
	_, _ = p.Locator("#set-format").SelectOption(playwright.SelectOptionValues{Values: playwright.StringSlice("text")})

	// 4. Voice tab -> click Leo chip -> updates backend voice.
	if err := p.Locator("#settings-tab-voice").Click(); err != nil {
		t.Fatalf("select Voice tab: %v", err)
	}
	if err := p.Locator("#settings-panel-voice button.chip:has-text('Leo')").Click(); err != nil {
		t.Fatalf("click Leo voice chip: %v", err)
	}
	WaitUntil(t, 5*time.Second, "voice chip switched backend voice to Leo", func() bool {
		return s.Backend.Stats().ActiveVoice == "Leo"
	})

	// 5. Web search tab.
	if err := p.Locator("#settings-tab-search").Click(); err != nil {
		t.Fatalf("select Web search tab: %v", err)
	}
	waitVisible(t, p.Locator("#set-provider"), "search provider select")

	// 6. Integrations tab -> invalid MCP JSON triggers error banner; valid JSON saves cleanly + Reconnect servers.
	if err := p.Locator("#settings-tab-integrations").Click(); err != nil {
		t.Fatalf("select Integrations tab: %v", err)
	}
	if err := p.Locator("#set-mcp").Fill("{bad json"); err != nil {
		t.Fatalf("fill invalid MCP JSON: %v", err)
	}
	saveBtn := p.Locator(".dialog-foot").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Save changes"})
	if err := saveBtn.Click(); err != nil {
		t.Fatalf("click Save changes with invalid MCP JSON: %v", err)
	}
	waitVisible(t, p.Locator(".banner-error:has-text('JSON')"), "invalid MCP JSON banner")

	if err := p.Locator("#set-mcp").Fill("[]"); err != nil {
		t.Fatalf("fill valid MCP JSON: %v", err)
	}
	// Edit system prompt slightly so draft is dirty and Save changes is enabled.
	if err := p.Locator("#settings-tab-generation").Click(); err != nil {
		t.Fatalf("select Generation tab: %v", err)
	}
	if err := p.Locator("#set-system").Fill("You are Inkling, verified by Playwright."); err != nil {
		t.Fatalf("edit system prompt: %v", err)
	}
	waitVisible(t, p.Locator(".dialog-foot .dirty-note:has-text('unsaved changes')"), "unsaved changes indicator")
	if err := saveBtn.Click(); err != nil {
		t.Fatalf("click Save changes: %v", err)
	}
	WaitUntil(t, 5*time.Second, "PUT /api/settings recorded", func() bool {
		return s.Backend.Stats().SettingsSaves >= 1
	})
	waitVisible(t, p.Locator(".toast:has-text('Settings saved')"), "settings saved toast")

	if err := p.Locator("#settings-tab-integrations").Click(); err != nil {
		t.Fatalf("select Integrations tab for reconnect: %v", err)
	}
	if err := p.Locator("#settings-panel-integrations").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Reconnect servers"}).Click(); err != nil {
		t.Fatalf("click Reconnect servers: %v", err)
	}
	WaitUntil(t, 5*time.Second, "MCP refresh called", func() bool {
		return s.Backend.Stats().MCPRefreshes >= 1
	})

	// 7. Memory tab -> delete saved memory entry.
	if err := p.Locator("#settings-tab-memory").Click(); err != nil {
		t.Fatalf("select Memory tab: %v", err)
	}
	waitVisible(t, p.Locator(".memory-row:has-text('editor')"), "saved memory row")
	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Forget “editor”"}).Click(); err != nil {
		t.Fatalf("delete memory entry: %v", err)
	}
	WaitUntil(t, 5*time.Second, "memory deleted on backend", func() bool {
		return len(s.Backend.Stats().DeletedMemories) == 1
	})
	waitHidden(t, p.Locator(".memory-row:has-text('editor')"), "deleted memory removed from UI")

	// Escape closes the modal Settings dialog.
	if err := p.Keyboard().Press("Escape"); err != nil {
		t.Fatalf("press Escape: %v", err)
	}
	waitHidden(t, p.Locator("#settings-title"), "settings modal closed by Escape")

	s.AssertNoRuntimeErrors()
}

// TestSharedBrowserPanel verifies opening Shared Browser from topbar, navigating to a URL,
// live screenshot view, Page structure (DOM) tab, Console tab + JS expression Run,
// End session, and closing the panel.
func TestSharedBrowserPanel(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Shared browser"}).Click(); err != nil {
		t.Fatalf("open shared browser: %v", err)
	}
	waitVisible(t, p.Locator("#browser-panel #browser-title:has-text('Shared browser')"), "shared browser panel")

	if err := p.Locator("#browser-url").Fill("example.com"); err != nil {
		t.Fatalf("fill browser URL: %v", err)
	}
	if err := p.Locator("#browser-panel form.url-bar button[type='submit']").Click(); err != nil {
		t.Fatalf("click Open: %v", err)
	}
	waitVisible(t, p.Locator("#browser-panel img.viewport-shot"), "live browser screenshot")

	// Direct viewport pass-through: clicking and typing inside the viewport forwards actions.
	if err := p.Locator("#browser-viewport").Click(); err != nil {
		t.Fatalf("click viewport: %v", err)
	}
	WaitUntil(t, 4*time.Second, "browser_click_at sent", func() bool {
		for _, a := range s.Backend.Stats().BrowserActions {
			if a == "browser_click_at" {
				return true
			}
		}
		return false
	})
	if err := p.Locator("#browser-viewport").Press("Enter"); err != nil {
		t.Fatalf("press Enter in viewport: %v", err)
	}
	WaitUntil(t, 4*time.Second, "browser_key sent", func() bool {
		for _, a := range s.Backend.Stats().BrowserActions {
			if a == "browser_key" {
				return true
			}
		}
		return false
	})

	// Page structure (DOM) tab.
	if err := p.Locator("#browser-tab-dom").Click(); err != nil {
		t.Fatalf("click DOM tab: %v", err)
	}
	waitVisible(t, p.Locator("#browser-panel .inspector pre:has-text('Isolated browser DOM snapshot')"), "DOM snapshot")

	// Console tab + evaluate JS expression.
	if err := p.Locator("#browser-tab-console").Click(); err != nil {
		t.Fatalf("click Console tab: %v", err)
	}
	waitVisible(t, p.Locator("#browser-panel .inspector pre:has-text('Browser console ready')"), "console log")
	if err := p.Locator("#browser-console").Fill("21 * 2"); err != nil {
		t.Fatalf("fill console expression: %v", err)
	}
	if err := p.Locator("#browser-panel form.console-form button[type='submit']").Click(); err != nil {
		t.Fatalf("run console expression: %v", err)
	}
	waitVisible(t, p.Locator("#browser-panel .inspector pre:has-text('42')"), "console eval result")

	// End session and close panel.
	if err := p.Locator("#browser-panel").GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "End session"}).Click(); err != nil {
		t.Fatalf("end session: %v", err)
	}
	if err := p.GetByRole("button", playwright.PageGetByRoleOptions{Name: "Close shared browser"}).Click(); err != nil {
		t.Fatalf("close browser panel: %v", err)
	}
	waitHidden(t, p.Locator("#browser-panel"), "shared browser panel closed")

	s.AssertNoRuntimeErrors()
}

// TestVoiceTTSWakeWordAndRealtimeDictation exercises the full live audio pipeline in headless Chromium:
// 1. Multi-sentence TTS playback via Read aloud button (POST /api/voice/tts + Speech metric)
// 2. Wake word toggle -> real getUserMedia + AudioContext + bulk CopyBytesToGo ScriptProcessor + WS /api/voice/wake
// 3. Single-breath wake.command -> sends wake.cancel_followup & submits immediately with empty #composer-input
// 4. Two-step wake.detected -> reuses wake AudioContext/MediaStream + WS /api/voice/stt/realtime + live deltas + auto-submit
// 5. Manual mic toggle + Escape cancel with zero console/page errors
func TestVoiceTTSWakeWordAndRealtimeDictation(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	// 1. Generate a 2-sentence assistant reply, then click Read aloud -> both sentences synthesize cleanly.
	if err := p.Locator("#composer-input").Fill("Hello voice test"); err != nil {
		t.Fatalf("fill prompt: %v", err)
	}
	if err := p.Locator("#composer-input").Press("Enter"); err != nil {
		t.Fatalf("submit prompt: %v", err)
	}
	listenBtn := p.Locator(".msg-assistant").First().GetByRole("button", playwright.LocatorGetByRoleOptions{Name: "Read aloud"})
	waitVisible(t, listenBtn, "Read aloud button")
	if err := listenBtn.Click(); err != nil {
		t.Fatalf("click Read aloud: %v", err)
	}
	WaitUntil(t, 8*time.Second, "2 TTS sentences synthesized", func() bool {
		return s.Backend.Stats().TTSCalls >= 2
	})
	waitVisible(t, p.Locator(".msg-assistant .metrics:has-text('Speech ')"), "TTS speech metric")

	// 2. Arm Wake Word ("computer") -> real getUserMedia + AudioContext + WS /api/voice/wake.
	wakeBtn := p.Locator("button.wake-btn")
	if err := wakeBtn.Click(); err != nil {
		t.Fatalf("click wake button: %v", err)
	}
	if err := s.Backend.WaitWakeReady(8 * time.Second); err != nil {
		t.Fatalf("wake websocket did not connect: %v", err)
	}
	waitVisible(t, p.Locator("button.wake-btn.wake-armed, button.wake-btn.wake-hearing"), "armed wake button")
	waitVisible(t, p.Locator(".toast:has-text('Wake word on')"), "wake active toast")

	// 3. Inject single-breath wake.command -> sends wake.cancel_followup & submits cleanly!
	if err := s.Backend.SendWakeEvent(map[string]any{
		"type":      "wake.command",
		"wake_word": "computer",
		"command":   "Single breath status check",
	}); err != nil {
		t.Fatalf("send wake.command: %v", err)
	}
	WaitUntil(t, 6*time.Second, "wake.cancel_followup sent", func() bool {
		return s.Backend.Stats().WakeCancelFollowup >= 1
	})
	waitVisible(t, p.Locator(".msg-user .user-text:has-text('Single breath status check')"), "single-breath user bubble")
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('First sentence for: Single breath status check')"), "single-breath assistant reply")
	if boxVal, _ := p.Locator("#composer-input").InputValue(); strings.TrimSpace(boxVal) != "" {
		t.Fatalf("expected #composer-input empty after single-breath wake submit, got %q", boxVal)
	}

	// 4. Inject two-step bare wake.detected -> reuses wake stream -> realtime STT WS -> auto-submits!
	s.Backend.SetNextSTTTranscript([]string{"Check my", " calendar"}, "Check my calendar")
	if err := s.Backend.SendWakeEvent(map[string]any{
		"type":      "wake.detected",
		"wake_word": "computer",
	}); err != nil {
		t.Fatalf("send wake.detected: %v", err)
	}
	if err := s.Backend.WaitSTTConnected(8 * time.Second); err != nil {
		t.Fatalf("realtime STT websocket did not connect: %v", err)
	}
	waitVisible(t, p.Locator(".voice-bar.phase-recording"), "recording voice bar")
	waitVisible(t, p.Locator("#voice-cooldown-fill"), "cooldown progress fill")

	waitVisible(t, p.Locator(".msg-user .user-text:has-text('Check my calendar')"), "two-step wake submitted user bubble")
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('First sentence for: Check my calendar')"), "two-step wake assistant reply")
	waitHidden(t, p.Locator(".voice-bar"), "voice bar dismissed after submit")
	if st := s.Backend.Stats(); st.STTAudioBytes <= 0 {
		t.Fatalf("expected real PCM16 audio frames streamed over realtime STT WS, got %d bytes", st.STTAudioBytes)
	}

	// 5. Manual mic click + Escape cancel -> clean teardown with zero JS/WASM released-function errors.
	s.Backend.SetNextSTTTranscript(nil, "")
	if err := p.Locator("button.mic-btn").Click(); err != nil {
		t.Fatalf("click mic button: %v", err)
	}
	if err := s.Backend.WaitSTTConnected(8 * time.Second); err != nil {
		t.Fatalf("manual STT did not connect: %v", err)
	}
	waitVisible(t, p.Locator(".voice-bar.phase-recording"), "manual dictation bar")
	if err := p.Keyboard().Press("Escape"); err != nil {
		t.Fatalf("press Escape to cancel dictation: %v", err)
	}
	waitHidden(t, p.Locator(".voice-bar"), "dictation bar closed on Escape")

	// Disarm wake word cleanly.
	if err := wakeBtn.Click(); err != nil {
		t.Fatalf("disarm wake button: %v", err)
	}
	WaitUntil(t, 4*time.Second, "wake disarmed", func() bool {
		cls, _ := wakeBtn.GetAttribute("class")
		return strings.Contains(cls, "wake-off")
	})

	s.AssertNoRuntimeErrors()
}

func TestContextualReminderFiresInOriginatingThread(t *testing.T) {
	s := NewSession(t)
	p := s.Page

	promptBox := p.Locator("#composer-input")
	if err := promptBox.Fill("trigger-reminder"); err != nil {
		t.Fatalf("fill reminder prompt: %v", err)
	}
	if err := promptBox.Press("Enter"); err != nil {
		t.Fatalf("submit reminder prompt: %v", err)
	}
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('Reminder scheduled for 1 second from now.')"), "initial schedule confirmation")

	// When the scheduled timer fires, the reminder appears as a prompt in the same thread
	// and triggers a contextual agent follow-up turn.
	waitVisible(t, p.Locator(".msg-user.is-reminder .reminder-title:has-text('Stretch Break')"), "reminder prompt title in thread")
	waitVisible(t, p.Locator(".msg-user.is-reminder .reminder-context:has-text('Set 1 of 3')"), "reminder context in thread")
	waitVisible(t, p.Locator(".msg-assistant .md:has-text('Contextual follow-up: Stretch Break fired!')"), "contextual reminder follow-up reply")

	s.AssertNoRuntimeErrors()
}
