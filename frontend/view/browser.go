package view

import (
	"fmt"
	"strings"
	"unicode/utf8"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

var browserNamedKeys = map[string]bool{
	"Enter": true, "Backspace": true, "Delete": true, "Tab": true,
	"Escape": true, "Space": true,
	"ArrowUp": true, "ArrowDown": true, "ArrowLeft": true, "ArrowRight": true,
	"PageUp": true, "PageDown": true, "Home": true, "End": true,
}

// formatViewportKey converts a DOM keydown KeyInfo into the key string accepted
// by /api/browser/action (browser_key), returning false for lone modifiers or IME.
func formatViewportKey(k KeyInfo) (string, bool) {
	if k.Composing || k.Key == "" {
		return "", false
	}
	switch k.Key {
	case "Control", "Shift", "Alt", "Meta", "CapsLock", "NumLock", "ScrollLock", "Dead", "Process", "Unidentified":
		return "", false
	}
	key := k.Key
	if key == " " {
		key = "Space"
	}
	if k.Ctrl || k.Alt || k.Meta {
		var mods []string
		if k.Ctrl {
			mods = append(mods, "Control")
		}
		if k.Alt {
			mods = append(mods, "Alt")
		}
		if k.Meta {
			mods = append(mods, "Meta")
		}
		if k.Shift {
			mods = append(mods, "Shift")
		}
		if browserNamedKeys[key] {
			return strings.Join(append(mods, key), "+"), true
		}
		if len(key) == 1 && ((key[0] >= 'a' && key[0] <= 'z') || (key[0] >= 'A' && key[0] <= 'Z') || (key[0] >= '0' && key[0] <= '9')) {
			return strings.Join(append(mods, strings.ToLower(key)), "+"), true
		}
		return "", false
	}
	if k.Shift && key == "Tab" && !k.Ctrl && !k.Alt && !k.Meta {
		return "Shift+Tab", true
	}
	if browserNamedKeys[key] {
		return key, true
	}
	if utf8.RuneCountInString(key) == 1 {
		r, _ := utf8.DecodeRuneInString(key)
		if r >= 32 {
			return key, true
		}
	}
	return "", false
}

type browserTab struct{ ID, Icon, Key string }

var browserTabs = []browserTab{{"page", "eye", "browser.page"}, {"dom", "code", "browser.dom"}, {"console", "terminal", "browser.console"}}

type browserTabRow struct {
	Tab      browserTab
	Index    int
	Selected bool
	OnSelect func(string)
}

// BrowserPanel renders the isolated shared-browser side panel. The shell
// mounts it with If(p.Browser.Open, ...), so it never early-returns and its
// hook slots stay stable; p.OnClose is the single close path.
func BrowserPanel(p BrowserProps) ui.Node {
	tr := UseTr()
	focus := ui.UseFocusManager()
	lastTab := ui.UseRef("")
	// Roving tabindex: when the selected tab changes (arrow keys), focus follows it.
	ui.UseEffect(func() func() {
		if lastTab.Get() != "" && lastTab.Get() != p.ActiveTab {
			focus.FocusByID("browser-tab-" + p.ActiveTab)
		}
		lastTab.Set(p.ActiveTab)
		return nil
	}, p.ActiveTab)
	rows := make([]browserTabRow, 0, len(browserTabs))
	for i, t := range browserTabs {
		rows = append(rows, browserTabRow{Tab: t, Index: i, Selected: p.ActiveTab == t.ID, OnSelect: p.OnSelectTab})
	}
	var body ui.Node
	switch {
	case p.ActiveTab == "page" && p.State.Open:
		body = Div(
			ID("browser-viewport"),
			ClassStr("viewport is-interactive"),
			TabIndex(0),
			Role("application"),
			AriaLabel(tr.T("browser.viewportLabel")),
			OnClick(func(e ui.Event) {
				if p.OnViewportClick == nil {
					return
				}
				if x, y, ok := viewportPoint(e); ok {
					p.OnViewportClick(x, y, "left", 1)
				}
			}),
			OnDoubleClick(func(e ui.Event) {
				if p.OnViewportClick == nil {
					return
				}
				if x, y, ok := viewportPoint(e); ok {
					p.OnViewportClick(x, y, "left", 2)
				}
			}),
			OnContextMenu(func(e ui.Event) {
				if p.OnViewportClick == nil {
					return
				}
				e.PreventDefault()
				if x, y, ok := viewportPoint(e); ok {
					p.OnViewportClick(x, y, "right", 1)
				}
			}),
			OnWheel(func(e ui.Event) {
				if p.OnViewportScroll == nil {
					return
				}
				if dy, ok := wheelDeltaY(e); ok {
					p.OnViewportScroll(dy)
				}
			}),
			OnKeyDown(func(e ui.Event) {
				if p.OnViewportKey == nil {
					return
				}
				if key, ok := formatViewportKey(keyInfo(e)); ok {
					e.PreventDefault()
					p.OnViewportKey(key)
				}
			}),
			Img(ClassStr("viewport-shot"), Attr("draggable", "false"),
				Src(fmt.Sprintf("/api/browser/screenshot?v=%d", p.ScreenshotRev)),
				altText(tr.T("browser.shotAlt", Args{"title": p.State.Title}))),
		)
	case p.ActiveTab == "page":
		body = Div(ClassStr("viewport is-empty"), Icon("globe"), P(tr.T("browser.empty")))
	default:
		body = Div(ClassStr("inspector"),
			Pre(TabIndex(0), AriaLabel(tr.T("browser."+p.ActiveTab)), p.InspectorText),
			If(p.ActiveTab == "console", ui.CreateElement(consoleForm, p)))
	}
	return Aside(
		ID(BrowserPanelID),
		ClassStr("browser-panel"),
		AriaLabelledBy("browser-title"),
		Header(ClassStr("panel-head"),
			Div(H2(ID("browser-title"), tr.T("browser.title")), P(ClassStr("muted"), tr.T("browser.subtitle"))),
			IconButton("close", tr.T("browser.close"), p.OnClose),
		),
		Form(ClassStr("url-bar"), OnSubmit(func(e ui.Event) { e.PreventDefault(); p.OnOpenURL() }),
			IconButton("back", tr.T("browser.back"), p.OnBack),
			IconButton("refresh", tr.T("browser.reload"), p.OnReload),
			Label(For("browser-url"), ClassStr("sr-only"), tr.T("browser.address")),
			Input(ID("browser-url"), ClassStr("input"), Type("text"), Attr("inputmode", "url"), Attr("autocomplete", "url"), Attr("spellcheck", "false"),
				Placeholder("https://example.com"), Value(p.URLInput), Dir("ltr"),
				OnInput(func(e ui.Event) { p.OnURLInput(e.GetValue()) })),
			Button(ClassStr("btn btn-primary btn-sm"), Type("submit"), tr.T("browser.open")),
		),
		Div(ClassStr("panel-row"),
			Check(CheckRowProps{ID: "browser-allow", Label: tr.T("browser.allowChat"), Checked: p.AllowChatCtrl, OnChange: p.OnToggleChat, Switch: true}),
			Button(ClassStr("btn btn-sm btn-ghost"), Type("button"), OnClick(p.OnEndSession), Icon("logout"), Span(tr.T("browser.end"))),
		),
		If(p.State.Message != "", P(ClassStr("status-msg"), Role("status"), p.State.Message)),
		Div(ClassStr("segmented"), Role("tablist"), AriaLabel(tr.T("browser.views")),
			MapKeyedComponent(rows, func(r browserTabRow) any { return r.Tab.ID }, func(r browserTabRow) ui.Node {
				return Button(
					ID("browser-tab-"+r.Tab.ID), ClassStr(ClassNames("seg-btn", When(r.Selected, "is-active"))), Type("button"),
					Role("tab"), AriaSelected(r.Selected), AriaControls("browser-tabpanel"),
					TabIndex(pick(r.Selected, 0, -1)),
					OnClick(func() { r.OnSelect(r.Tab.ID) }),
					OnKeyDown(func(e ui.Event) {
						n := len(browserTabs)
						switch e.GetKey() {
						case "ArrowRight":
							e.PreventDefault()
							r.OnSelect(browserTabs[(r.Index+1)%n].ID)
						case "ArrowLeft":
							e.PreventDefault()
							r.OnSelect(browserTabs[(r.Index-1+n)%n].ID)
						}
					}),
					Icon(r.Tab.Icon), Span(tr.T(r.Tab.Key)),
				)
			}),
		),
		Div(ID("browser-tabpanel"), ClassStr("panel-body"), Role("tabpanel"), AriaLabelledBy("browser-tab-"+p.ActiveTab),
			body,
		),
		P(ClassStr("hint"), Icon("shield"), Span(tr.T("browser.untrusted"))),
	)
}

// consoleForm owns the console handlers so they mount only on the console tab.
func consoleForm(p BrowserProps) ui.Node {
	tr := UseTr()
	return Form(ClassStr("console-form"), OnSubmit(func(e ui.Event) { e.PreventDefault(); p.OnRunConsole() }),
		Label(For("browser-console"), ClassStr("sr-only"), tr.T("browser.consoleLabel")),
		Input(ID("browser-console"), ClassStr("input mono"), Type("text"), Attr("spellcheck", "false"),
			Placeholder(tr.T("browser.consolePlaceholder")), Value(p.ConsoleExpr),
			OnInput(func(e ui.Event) { p.OnConsoleInput(e.GetValue()) })),
		Button(ClassStr("btn btn-primary btn-sm"), Type("submit"), Icon("play"), Span(tr.T("browser.run"))),
	)
}
