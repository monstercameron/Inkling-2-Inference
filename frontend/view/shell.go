package view

import (
	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/i18n"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

// IDs shared with the WASM host (focus targets, scroll container, portal root).
const (
	ComposerInputID = "composer-input"
	ChatScrollID    = "chat-scroll"
	MainID          = "main"
	AppShellID      = "app-shell"
	OverlayRootID   = "overlay-root"
	SidebarID       = "sidebar"
	BrowserPanelID  = "browser-panel"
	// SettingsTriggerID receives focus back when the settings dialog closes.
	SettingsTriggerID = "settings-trigger"
)

// RootProps bind the locale runtime to the shell.
type RootProps struct {
	Locale i18n.LocaleState
	Shell  ShellProps
}

// Root provides translations for the whole tree.
func Root(p RootProps) ui.Node {
	return i18n.Provider(i18n.ProviderProps{
		Locale: p.Locale,
		Bundle: Bundle(),
		Child:  ui.CreateElement(Shell, p.Shell),
	})
}

// Shell lays out the application landmarks. It owns no handlers itself; every
// interactive region is a child component, so its hook order never changes.
// Regions are keyed: optional siblings (the drawer scrim, the error banner)
// come and go before them, and positional matching would otherwise rebuild
// the workspace, and with it the transcript, losing its scroll position, open
// applets and expanded reasoning.
func Shell(p ShellProps) ui.Node {
	tr := UseTr()
	return Div(
		ID(AppShellID),
		ClassStr(ClassNames("app", When(p.Sidebar.Open, "sidebar-open"), When(p.Browser.Open, "browser-open"))),
		Lang(tr.Locale()),
		Dir(tr.Dir()),
		Data("theme", p.Prefs.Theme),
		Data("motion", p.Prefs.Motion),
		A(ClassStr("skip-link"), Href("#"+ComposerInputID), tr.T("a11y.skipToComposer")),
		A(ClassStr("skip-link"), Href("#"+MainID), tr.T("a11y.skipToMain")),
		p.Announcer,
		WithKey(ui.CreateElement(Sidebar, p.Sidebar), "sidebar"),
		If(p.Sidebar.Open, WithKey(ui.CreateElement(scrim, scrimProps{OnClose: p.Sidebar.OnClose}), "sidebar-scrim")),
		WithKey(Div(
			ClassStr("workspace"),
			WithKey(ui.CreateElement(TopBar, p.Header), "topbar"),
			ui.If(!p.Error.IsZero(), func() ui.Node {
				return WithKey(ui.CreateElement(ErrorBanner, ErrorBannerProps{
					Message: p.Error, ActionKey: p.ErrorActionKey, OnAction: p.OnErrorAction, OnClose: p.OnDismissError,
				}), "error-banner")
			}),
			WithKey(Div(
				ClassStr("workspace-body"),
				Main(ID(MainID), ClassStr("main"), TabIndex(-1), AriaLabel(tr.T("a11y.mainRegion")),
					IfElse(p.View == "deck",
						ui.CreateElement(Deck, p.Deck),
						Div(ClassStr("chat-layout"),
							// Both keyed: the transcript's key changes per thread, and an
							// unkeyed sibling let the new transcript land after the composer.
							WithKey(ui.CreateElement(Chat, p.Chat), "chat-"+p.Chat.ThreadID),
							WithKey(ui.CreateElement(Composer, p.Composer), "composer"),
						),
					),
				),
				// The scrim only shows (CSS) where the panel overlays the chat.
				If(p.Browser.Open, ui.CreateElement(scrim, scrimProps{Class: "browser-scrim", OnClose: p.Browser.OnClose})),
				ui.If(p.Browser.Open, func() ui.Node { return ui.CreateElement(BrowserPanel, p.Browser) }),
			), "workspace-body"),
		), "workspace"),
		WithKey(ui.CreateElement(SettingsDialog, p.Settings), "settings"),
		WithKey(ui.CreateElement(Toasts, ToastsProps{Items: p.Toasts, OnClose: p.OnDismissToast}), "toasts"),
	)
}

type scrimProps struct {
	Class   string // defaults to the sidebar drawer's scrim
	OnClose func()
}

// scrim dims the workspace behind an overlaid drawer or panel; tapping it closes.
func scrim(p scrimProps) ui.Node {
	return Div(ClassStr(ClassNames("scrim", pick(p.Class == "", "sidebar-scrim", p.Class))), AriaHidden(true), OnClick(func() {
		if p.OnClose != nil {
			p.OnClose()
		}
	}))
}

// ErrorBannerProps describe an assertive, dismissible alert.
type ErrorBannerProps struct {
	Message   Txt
	ActionKey string // optional catalog key for a recovery action
	OnAction  func()
	OnClose   func()
}

// ErrorBanner is an assertive alert with an optional recovery action.
func ErrorBanner(p ErrorBannerProps) ui.Node {
	tr := UseTr()
	hasAction := p.ActionKey != "" && p.OnAction != nil
	return Div(
		ClassStr("banner banner-error"),
		Role("alert"),
		Icon("alert", "banner-icon"),
		P(ClassStr("banner-text"), tr.Text(p.Message)),
		If(hasAction, ui.CreateElement(textButton, textButtonProps{Class: "btn btn-sm", Label: tr.T(p.ActionKey), OnClick: p.OnAction})),
		IconButton("close", tr.T("common.dismiss"), p.OnClose, ClassStr("icon-btn icon-btn-sm")),
	)
}

type textButtonProps struct {
	Class   string
	Label   string
	Icon    string
	OnClick func()
}

// textButton is a labelled button component for conditionally shown actions.
func textButton(p textButtonProps) ui.Node {
	return Button(ClassStr(p.Class), Type("button"), OnClick(p.OnClick),
		If(p.Icon != "", Icon(p.Icon)), Span(p.Label))
}

// ToastsProps drive the polite notification stack.
type ToastsProps struct {
	Items   []ToastVM
	OnClose func(id string)
}

// Toasts renders the notification stack; each toast is a keyed component.
func Toasts(p ToastsProps) ui.Node {
	tr := UseTr()
	return Section(
		ClassStr("toasts"),
		AriaLabel(tr.T("a11y.notifications")),
		AriaLive("polite"),
		Ol(ClassStr("toast-list"), Role("list"),
			MapKeyedComponent(p.Items, func(t ToastVM) any { return t.ID }, func(t ToastVM) ui.Node {
				return toastItem(tr, t, p.OnClose)
			}),
		),
	)
}

func toastItem(tr Loc, t ToastVM, onClose func(string)) ui.Node {
	icon := "info"
	switch t.Tone {
	case "success":
		icon = "check"
	case "error":
		icon = "alert"
	}
	hasAction := t.OnAction != nil && !t.ActionLabel.IsZero()
	return Li(
		ClassStr(ClassNames("toast", "tone-"+t.Tone, When(hasAction, "has-action"))),
		Icon(icon, "toast-icon"),
		Div(ClassStr("toast-copy"),
			Strong(ClassStr("toast-title"), tr.Text(t.Title)),
			If(!t.Message.IsZero(), P(ClassStr("toast-msg"), tr.Text(t.Message))),
		),
		If(hasAction, ui.CreateElement(textButton, textButtonProps{
			Class: "btn btn-sm btn-ghost toast-action", Label: tr.Text(t.ActionLabel),
			OnClick: func() {
				t.OnAction()
				onClose(t.ID)
			},
		})),
		IconButton("close", tr.T("common.dismiss"), func() { onClose(t.ID) }, ClassStr("icon-btn icon-btn-sm")),
		Span(ClassStr("toast-timer"), AriaHidden(true)),
	)
}
