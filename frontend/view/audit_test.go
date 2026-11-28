package view

import (
	"fmt"
	"strings"
	"testing"

	"github.com/monstercameron/GoWebComponents/v8/i18n"
	"github.com/monstercameron/GoWebComponents/v8/ui"
	"golang.org/x/net/html"

	"inkling-studio/internal/domain"
	"inkling-studio/internal/l10n"
)

func TestFormatViewportKey(t *testing.T) {
	good := []struct {
		in   KeyInfo
		want string
	}{
		{KeyInfo{Key: "a"}, "a"},
		{KeyInfo{Key: " "}, "Space"},
		{KeyInfo{Key: "Enter"}, "Enter"},
		{KeyInfo{Key: "ArrowDown"}, "ArrowDown"},
		{KeyInfo{Key: "A", Ctrl: true}, "Control+a"},
		{KeyInfo{Key: "Tab", Shift: true}, "Shift+Tab"},
		{KeyInfo{Key: "ArrowLeft", Alt: true}, "Alt+ArrowLeft"},
	}
	for _, tc := range good {
		got, ok := formatViewportKey(tc.in)
		if !ok || got != tc.want {
			t.Errorf("formatViewportKey(%+v) = (%q, %v), want (%q, true)", tc.in, got, ok, tc.want)
		}
	}
	bad := []KeyInfo{
		{},
		{Key: "Control"},
		{Key: "Shift"},
		{Key: "a", Composing: true},
		{Key: "F12"},
		{Key: "!", Ctrl: true},
	}
	for _, tc := range bad {
		if got, ok := formatViewportKey(tc); ok {
			t.Errorf("formatViewportKey(%+v) = (%q, true), want false", tc, got)
		}
	}
}

func noop()             {}
func noopS(string)      {}
func noopB(bool)        {}
func noopI(string, int) {}

func pct(v float64) *float64 { return &v }

func fixtureStatus() domain.StudioStatus {
	st := domain.StudioStatus{State: ModelLoaded}
	st.Voice.TTS.Available = true
	st.Voice.TTS.Engine = "magpie"
	st.Voice.TTS.State = "loaded"
	st.Voice.STT.Available = true
	st.Voice.STT.State = "loaded"
	st.Voice.Wake.Available = true
	st.Voice.Wake.WakeWord = "computer"
	st.Voice.TTS.Engines = map[string]domain.EngineInfo{
		"magpie": {Available: true, Label: "Magpie", Voices: []string{"Aria", "Leo"}},
		"kokoro": {Available: false, Label: "Kokoro", Voices: []string{"af_heart"}},
	}
	st.Search.Provider = "duckduckgo"
	errText := "connection refused"
	st.MCP.Servers = []domain.McpServerState{{Name: "files", Transport: "stdio", Connected: true, ToolCount: 3}, {Name: "remote", Transport: "http", Error: &errText}}
	st.MCP.ToolCount = 3
	return st
}

func fixtureMessages() []domain.ChatMessage {
	return []domain.ChatMessage{
		{ID: "u1", Role: "user", Content: "Compare two options", Images: []string{"data:image/png;base64,AA==", "data:image/png;base64,AB=="}, DataNames: []string{"notes.csv"}},
		{ID: "a1", Role: "assistant", Reasoning: "weighing", ReasoningMs: 3200,
			ToolRuns: []domain.ToolRunInfo{{Name: "web_search", State: "done", Summary: "5 results"}, {Name: "fs_read_file", State: "error"}},
			Content:  "# Result\n\nHere is **bold** and a [link](https://example.com).\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```go\nfmt.Println(1)\n```\n\n```\nplain\n```\n\n- one\n- two",
			Metrics:  &domain.GenerationMetrics{TTFT: 1.2, TPS: 27.4, TTSRenderSeconds: 0.8, TTSEngine: "magpie"}},
		{ID: "u2", Role: "user", Content: "Reminder: Stretch break — Stand up and drink water",
			Reminder: &domain.ReminderMeta{ID: "rem_1", Title: "Stretch break", Message: "Stand up and drink water", Context: "Set 2 of 4"}},
		{ID: "a2", Role: "assistant", Content: ""},
	}
}

func fixtureShell(variant string) ShellProps {
	st := fixtureStatus()
	model := ModelVM{State: ModelLoaded, HasGPU: true, GPUUsedGiB: 19.3, GPUTotalGiB: 96, HasSystemRAM: true, RAMAvailGiB: 12.5, CommitGiB: 70}
	msgs := fixtureMessages()
	running := true
	view := "chat"
	browserOpen := true
	toasts := []ToastVM{
		{ID: "t1", Tone: "success", Title: Msg("toast.threadDeleted"), ActionLabel: Msg("common.undo"), OnAction: noop},
		{ID: "t2", Tone: "info", Title: Msg("toast.imageLimit"), Message: Msg("toast.imageLimitBody", Args{"max": 10, "skipped": 2})},
	}
	errMsg := Msg("errors.micDenied", Args{"error": "NotAllowedError"})
	switch variant {
	case "empty-asleep":
		model = ModelVM{State: ModelUnloaded}
		msgs, running, browserOpen, toasts, errMsg = nil, false, false, nil, Txt{}
	case "empty-loading":
		model = ModelVM{State: ModelLoading, Stage: "Reading weights", Percent: pct(42)}
		msgs, running = nil, false
	case "deck":
		view = "deck"
		model = ModelVM{State: ModelLoading, Percent: pct(10)}
	case "browser-console":
		running = false
	}
	voice := VoiceVM{Phase: "recording", Label: Msg("voice.ph.wakeListening", Args{"word": "computer"}),
		Detail: Msg("voice.dt.sendIn", Args{"seconds": "1.2"}), ElapsedSec: 5, CooldownActive: true, CooldownProgress: 0.4, WakeMode: "hearing"}
	browserTab := "page"
	if variant == "browser-console" {
		browserTab = "console"
	}
	threads := []ThreadVM{
		{ID: "t-a", Title: "Trip planning", UpdatedAt: 1700000000000, Active: true, Running: running},
		{ID: "t-b", Title: "Recipe ideas", UpdatedAt: 1690000000000},
	}
	return ShellProps{
		Prefs: Preferences{Locale: "en", Theme: "system", Motion: "system"},
		View:  view,
		Header: HeaderProps{Title: "Trip planning", SidebarOpen: true, View: view, BrowserOpen: browserOpen,
			Busy: Msg("busy.saving"), Model: model, OnToggleSidebar: noop, OnShowChat: noop, OnShowDeck: noop,
			OnToggleBrowser: noop, OnLoadModel: noop, OnOpenSettings: noop},
		Sidebar: SidebarProps{Open: true, Threads: threads, Archived: []ThreadVM{{ID: "t-z", Title: "Old notes", Archived: true}},
			ArchivedOpen: true, Now: 1700000500000, RenamingID: "t-b", RenameText: "Recipes",
			OnNewThread: noop, OnSelect: noopS, OnStartRename: noopS, OnRenameInput: noopS, OnRenameCommit: noop,
			OnRenameCancel: noop, OnMove: noopI, OnArchive: noopS, OnRestore: noopS, OnDelete: noopS,
			OnToggleArch: noop, OnFilter: noopS, OnClose: noop},
		Chat: ChatProps{Turns: domain.GroupMessagesForRender(msgs), Running: running, Model: model, Voice: voice, TTSAvailable: true, Greeting: "evening",
			OnQuickStart: noopS, OnLoadModel: noop, OnCopy: func(string) bool { return true }, OnRetry: noopS, OnFork: noopS, OnSpeak: noopS,
			LoadPreset: func(string, func(string, error)) {}},
		Composer: ComposerProps{Text: "draft", Running: running, Options: domain.ComposerOptions{ReasoningEffort: "low", SearchEnabled: true, FSEnabled: true, AppsEnabled: true, MCPEnabled: true},
			Attachments:  []domain.Attachment{{ID: "att1", Kind: "image", Name: "photo.png", DataURL: "data:image/png;base64,AA=="}, {ID: "att2", Kind: "data", Name: "data.csv"}},
			MCPToolCount: 3, TTSAvailable: true, STTAvailable: true, WakeAvailable: true, WakeWord: "computer",
			Engines: []string{"magpie", "kokoro"}, ActiveEngine: "magpie", Voices: []string{"Aria", "Leo"}, ActiveVoice: "Aria",
			Voice: voice, ModelState: model.State,
			OnInput: noopS, OnSubmit: noop, OnStop: noop, OnHistory: func(int) bool { return false }, OnAttach: noop,
			OnRemoveAttach: noopS, OnOptions: func(domain.ComposerOptions) {}, OnEngine: noopS, OnVoice: noopS,
			OnMic: noop, OnWake: noop, OnCancelVoice: noop},
		Settings: SettingsProps{Open: false},
		Browser: BrowserProps{Open: browserOpen, State: domain.BrowserState{Open: true, Title: "Example", URL: "https://example.com", Message: "Example Domain"},
			URLInput: "https://example.com", ActiveTab: browserTab, InspectorText: "<html>…", ConsoleExpr: "1+1",
			OnClose: noop, OnURLInput: noopS, OnOpenURL: noop, OnBack: noop, OnReload: noop, OnEndSession: noop,
			OnToggleChat: noopB, OnSelectTab: noopS, OnConsoleInput: noopS, OnRunConsole: noop},
		Deck: DeckProps{Model: model, Status: st, Runtime: domain.RuntimeInfo{Mode: "desktop", BackendURL: "http://127.0.0.1:8297", MCPURL: "http://127.0.0.1:8297/mcp", LANURLs: []string{"http://192.0.2.10:8298"}},
			SearchQuery: "go", SearchHits: []domain.SearchHit{{Title: "Go", URL: "https://go.dev", Snippet: "The Go language"}},
			OnBack: noop, OnLoadModel: noop, OnUnloadModel: noop, OnWarmSTT: noop, OnWarmTTS: noop, OnUnloadVoice: noop,
			OnSearchInput: noopS, OnRunSearch: noop},
		Error: errMsg, ErrorActionKey: "common.tryAgain", OnErrorAction: noop, OnDismissError: noop,
		Toasts: toasts, OnDismissToast: noopS,
	}
}

func fixtureSettings(tab string) SettingsProps {
	st := fixtureStatus()
	return SettingsProps{
		Open: true, Tab: tab, Prefs: Preferences{Locale: "ar", Theme: "dark", Motion: "reduce"},
		Model:  ModelVM{State: ModelLoading, Percent: pct(55), HasGPU: true, GPUUsedGiB: 12, GPUTotalGiB: 96, HasSystemRAM: true, RAMAvailGiB: 9, CommitGiB: 60, Error: "out of memory"},
		Status: st,
		Draft: domain.Settings{
			Load:       domain.LoadSettings{ModelPath: `C:\models\inkling`, ContextLength: 65536, GPUMemoryFraction: 0.9, SpeculativeDecoding: true, TurboMode: "off"},
			Generation: domain.GenerationSettings{Temperature: 0.7, TopP: 0.95, MaxTokens: 4096, ReasoningEffort: "low", ResponseFormat: "json_schema", JSONSchema: "{}", SystemPrompt: "Be kind"},
			Voice:      domain.VoiceSettings{TTSEngine: "magpie", MagpieVoice: "Aria", MagpieSpeed: 1.2, WakeWord: "computer", ThinkingFillers: true},
			Search:     domain.SearchSettings{Provider: "brave", MaxResults: 5, SafeSearch: "moderate"},
		},
		Dirty: true, MCPText: "[]",
		Memories: []domain.MemoryItem{{ID: "m1", Category: "preference", Key: "tea", Content: "Likes green tea"}},
		OnClose:  noop, OnTab: noopS, OnPrefs: func(Preferences) {}, OnDraftChange: func(domain.Settings) {},
		OnMCPTextChange: noopS, OnSave: noop, OnLoadModel: noop, OnUnloadModel: noop, OnWarmSTT: noop,
		OnWarmTTS: noop, OnUnloadVoice: noop, OnQuickVoice: func(string, string) {}, OnDeleteMemory: noopS, OnReconnectMCP: noop,
	}
}

type probeProps struct {
	Locale string
	Render func() ui.Node
}

func localeRoot(p probeProps) ui.Node {
	l := i18n.UseLocale(i18n.LocaleOptions{InitialLocale: p.Locale, SupportedLocales: l10n.Codes(), FallbackLocale: l10n.SourceLocale})
	return i18n.Provider(i18n.ProviderProps{Locale: l, Bundle: Bundle(), Child: ui.CreateElement(func(probeProps) ui.Node { return p.Render() }, p)})
}

func renderIn(t *testing.T, locale string, render func() ui.Node) string {
	t.Helper()
	out, err := ui.RenderToString(ui.CreateElement(localeRoot, probeProps{Locale: locale, Render: render}))
	if err != nil {
		t.Fatalf("%s: render: %v", locale, err)
	}
	return out
}

// ---------------------------------------------------------------------------
// Audit

type auditCtx struct {
	ids      map[string]int
	labelFor map[string]bool
	problems []string
}

func attr(n *html.Node, key string) (string, bool) {
	for _, a := range n.Attr {
		if a.Key == key {
			return a.Val, true
		}
	}
	return "", false
}

func hiddenFromAT(n *html.Node) bool {
	for p := n; p != nil; p = p.Parent {
		if v, _ := attr(p, "aria-hidden"); v == "true" {
			return true
		}
	}
	return false
}

func textContent(n *html.Node) string {
	var b strings.Builder
	var walk func(*html.Node)
	walk = func(c *html.Node) {
		if c.Type == html.ElementNode {
			if v, _ := attr(c, "aria-hidden"); v == "true" {
				return
			}
			if c.Data == "img" {
				if alt, ok := attr(c, "alt"); ok {
					b.WriteString(alt)
				}
			}
		}
		if c.Type == html.TextNode {
			b.WriteString(c.Data)
		}
		for k := c.FirstChild; k != nil; k = k.NextSibling {
			walk(k)
		}
	}
	walk(n)
	return strings.TrimSpace(b.String())
}

func hasName(n *html.Node) bool {
	if v, _ := attr(n, "aria-label"); strings.TrimSpace(v) != "" {
		return true
	}
	if _, ok := attr(n, "aria-labelledby"); ok {
		return true
	}
	return textContent(n) != ""
}

func insideLabel(n *html.Node) bool {
	for p := n.Parent; p != nil; p = p.Parent {
		if p.Type == html.ElementNode && p.Data == "label" {
			return true
		}
	}
	return false
}

func audit(t *testing.T, name, out, locale string, wantLandmarks bool) {
	t.Helper()
	doc, err := html.Parse(strings.NewReader(out))
	if err != nil {
		t.Fatalf("%s: parse: %v", name, err)
	}
	ctx := &auditCtx{ids: map[string]int{}, labelFor: map[string]bool{}}
	var all []*html.Node
	var collect func(*html.Node)
	collect = func(n *html.Node) {
		if n.Type == html.ElementNode {
			all = append(all, n)
			if id, ok := attr(n, "id"); ok {
				ctx.ids[id]++
			}
			if n.Data == "label" {
				if f, ok := attr(n, "for"); ok {
					ctx.labelFor[f] = true
				}
			}
		}
		for c := n.FirstChild; c != nil; c = c.NextSibling {
			collect(c)
		}
	}
	collect(doc)
	fail := func(n *html.Node, msg string) {
		var b strings.Builder
		_ = html.Render(&b, n)
		snippet := b.String()
		if len(snippet) > 160 {
			snippet = snippet[:160] + "…"
		}
		ctx.problems = append(ctx.problems, fmt.Sprintf("%s: %s\n      %s", name, msg, snippet))
	}

	if strings.Contains(out, MissingMarker) {
		i := strings.Index(out, MissingMarker)
		ctx.problems = append(ctx.problems, fmt.Sprintf("%s: untranslated key near %q", name, out[i:min(len(out), i+60)]))
	}
	for id, n := range ctx.ids {
		if n > 1 {
			ctx.problems = append(ctx.problems, fmt.Sprintf("%s: duplicate id %q (%d)", name, id, n))
		}
	}
	counts := map[string]int{}
	for _, n := range all {
		counts[n.Data]++
		if role, ok := attr(n, "role"); ok {
			counts["role="+role]++
		}
		if ti, ok := attr(n, "tabindex"); ok && ti != "0" && ti != "-1" {
			fail(n, "positive tabindex "+ti)
		}
		for _, key := range []string{"aria-labelledby", "aria-describedby", "aria-controls"} {
			if v, ok := attr(n, key); ok {
				for _, ref := range strings.Fields(v) {
					if ctx.ids[ref] == 0 {
						fail(n, key+" references missing id "+ref)
					}
				}
			}
		}
		switch n.Data {
		case "button":
			if !hiddenFromAT(n) && !hasName(n) {
				fail(n, "button without accessible name")
			}
		case "a":
			if _, ok := attr(n, "href"); !ok {
				fail(n, "link without href")
			}
			if !hasName(n) {
				fail(n, "link without accessible name")
			}
		case "img":
			if _, ok := attr(n, "alt"); !ok {
				fail(n, "img without alt")
			}
		case "svg":
			if v, _ := attr(n, "aria-hidden"); v != "true" {
				if _, ok := attr(n, "aria-label"); !ok {
					fail(n, "svg neither hidden nor labelled")
				}
			}
		case "iframe":
			if v, _ := attr(n, "title"); v == "" {
				fail(n, "iframe without title")
			}
		case "input", "select", "textarea":
			typ, _ := attr(n, "type")
			if typ == "hidden" || typ == "submit" || typ == "button" {
				break
			}
			id, _ := attr(n, "id")
			_, aria := attr(n, "aria-label")
			_, ariaBy := attr(n, "aria-labelledby")
			if !aria && !ariaBy && !(id != "" && ctx.labelFor[id]) && !insideLabel(n) {
				fail(n, n.Data+" without label")
			}
		case "fieldset":
			if n.FirstChild == nil || firstElement(n) == nil || firstElement(n).Data != "legend" {
				fail(n, "fieldset without leading legend")
			}
		}
		if role, _ := attr(n, "role"); role == "tab" {
			if _, ok := attr(n, "aria-selected"); !ok {
				fail(n, "tab without aria-selected")
			}
			if p := n.Parent; p == nil || func() string { r, _ := attr(p, "role"); return r }() != "tablist" {
				fail(n, "tab outside tablist")
			}
		}
		if role, _ := attr(n, "role"); role == "dialog" || role == "menu" || role == "region" || role == "tabpanel" || role == "progressbar" {
			if !hasLabelAttr(n) {
				fail(n, "role="+role+" without accessible name")
			}
		}
	}
	if wantLandmarks {
		root := firstWithID(all, AppShellID)
		if root == nil {
			ctx.problems = append(ctx.problems, name+": missing app shell")
		} else {
			lang, _ := attr(root, "lang")
			dir, _ := attr(root, "dir")
			if lang != locale {
				ctx.problems = append(ctx.problems, fmt.Sprintf("%s: lang=%q want %q", name, lang, locale))
			}
			wantDir := string(i18n.DirectionForLocale(locale))
			if dir != wantDir {
				ctx.problems = append(ctx.problems, fmt.Sprintf("%s: dir=%q want %q", name, dir, wantDir))
			}
		}
		if counts["main"] != 1 {
			ctx.problems = append(ctx.problems, fmt.Sprintf("%s: %d <main> landmarks", name, counts["main"]))
		}
		if counts["h1"] != 1 {
			ctx.problems = append(ctx.problems, fmt.Sprintf("%s: %d <h1> headings", name, counts["h1"]))
		}
		if counts["header"] < 1 || counts["nav"] < 1 || counts["aside"] < 1 {
			ctx.problems = append(ctx.problems, fmt.Sprintf("%s: missing landmarks (header %d, nav %d, aside %d)", name, counts["header"], counts["nav"], counts["aside"]))
		}
		if !strings.Contains(out, `class="skip-link"`) {
			ctx.problems = append(ctx.problems, name+": missing skip link")
		}
	}
	for _, p := range ctx.problems {
		t.Error(p)
	}
}

func hasLabelAttr(n *html.Node) bool {
	if v, _ := attr(n, "aria-label"); v != "" {
		return true
	}
	_, ok := attr(n, "aria-labelledby")
	return ok
}

func firstElement(n *html.Node) *html.Node {
	for c := n.FirstChild; c != nil; c = c.NextSibling {
		if c.Type == html.ElementNode {
			return c
		}
	}
	return nil
}

func firstWithID(all []*html.Node, id string) *html.Node {
	for _, n := range all {
		if v, _ := attr(n, "id"); v == id {
			return n
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Tests

func TestShellAccessibleInEveryLocale(t *testing.T) {
	for _, loc := range l10n.Codes() {
		for _, variant := range []string{"full", "empty-asleep", "empty-loading", "deck", "browser-console"} {
			props := fixtureShell(variant)
			props.Prefs.Locale = loc
			out := renderIn(t, loc, func() ui.Node { return ui.CreateElement(Shell, props) })
			audit(t, loc+"/"+variant, out, loc, true)
		}
	}
}

func TestSettingsAccessibleInEveryLocale(t *testing.T) {
	for _, loc := range l10n.Codes() {
		for _, tab := range SettingsTabs {
			props := fixtureSettings(tab.ID)
			out := renderIn(t, loc, func() ui.Node { return ui.CreateElement(SettingsBody, props) })
			audit(t, loc+"/settings/"+tab.ID, out, loc, false)
			if !strings.Contains(out, `role="tablist"`) || !strings.Contains(out, `aria-selected="true"`) {
				t.Errorf("%s/settings/%s: tablist semantics missing", loc, tab.ID)
			}
		}
	}
}

func TestOpenWidgetsAccessible(t *testing.T) {
	// Menu and popover panels only render when open; exercise their open markup.
	for _, loc := range l10n.Codes() {
		out := renderIn(t, loc, func() ui.Node {
			tr := UseTr()
			return ui.Fragment(
				menuMarkup(tr),
				ui.CreateElement(VoiceBar, voiceBarProps{Voice: VoiceVM{Phase: "finishing", Label: Msg("voice.ph.finishing"), Detail: Msg("voice.dt.committing")}, OnCancel: noop}),
			)
		})
		audit(t, loc+"/widgets", out, loc, false)
	}
}

// menuMarkup mirrors MenuButton's open state for auditing (state hooks cannot be
// driven from a static render).
func menuMarkup(tr Loc) ui.Node {
	items := []MenuItem{{Key: "rename", Icon: "pencil", Label: tr.T("sidebar.rename")}, {Key: "delete", Icon: "trash", Label: tr.T("sidebar.delete"), Danger: true}}
	return ui.CreateElement(openMenuProbe, MenuButtonProps{ID: "probe", Label: tr.T("sidebar.actionsFor", Args{"title": "X"}), Items: items})
}

func openMenuProbe(p MenuButtonProps) ui.Node {
	return MenuButton(p)
}

func TestIconsExist(t *testing.T) {
	for _, name := range []string{"send", "stop", "mic", "settings", "globe", "gauge", "power", "spinner", "more", "trash", "archive", "undo", "copy", "check", "retry", "fork", "volume", "close", "clip", "tools", "bulb", "radio", "shield", "play"} {
		if !HasIcon(name) {
			t.Errorf("missing icon %q", name)
		}
	}
}

func TestRTLLocaleMirrors(t *testing.T) {
	props := fixtureShell("full")
	out := renderIn(t, "ar", func() ui.Node { return ui.CreateElement(Shell, props) })
	if !strings.Contains(out, `dir="rtl"`) || !strings.Contains(out, `lang="ar"`) {
		t.Fatal("Arabic shell is not marked rtl")
	}
	// URLs and code stay left-to-right inside an RTL page.
	if !strings.Contains(out, `id="browser-url"`) || !strings.Contains(out, `dir="ltr"`) {
		t.Fatal("LTR islands missing in RTL layout")
	}
}

func TestPluralsAndNumbersLocalized(t *testing.T) {
	out := renderIn(t, "de", func() ui.Node {
		tr := UseTr()
		return ui.Fragment(ui.Text(tr.T("composer.attachmentsLabel", Args{"count": 1})), ui.Text("|"), ui.Text(tr.T("composer.attachmentsLabel", Args{"count": 3})), ui.Text("|"), ui.Text(tr.Num(1234.5, 1)))
	})
	if !strings.Contains(out, "1 Anhang|3 Anhänge|1.234,5") {
		t.Fatalf("unexpected German plural/number output: %s", out)
	}
}
