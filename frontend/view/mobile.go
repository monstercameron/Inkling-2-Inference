package view

import (
	"strings"
	"time"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/i18n"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/frontend/internal/draft"
	"inkling-studio/internal/domain"
	"inkling-studio/internal/l10n"
)

// Inkling Remote: the standalone phone app. It keeps its own state (threads,
// drafts, preferences) on the phone and talks to the laptop through the
// Inkling Remote gateway. The transcript, Markdown, mascot and toasts are the
// Studio components; the screens, navigation and composer are phone-first.

// Phone screens.
const (
	ScreenPair     = "pair"
	ScreenChats    = "chats"
	ScreenChat     = "chat"
	ScreenSettings = "settings"
)

// ConnVM is the phone's link to the laptop.
type ConnVM struct {
	State      domain.ConnState
	RetryInSec int  // seconds until the next automatic retry (unreachable/offline)
	Waking     bool // a wake request for the Studio server is in flight
}

// MobileThreadVM is one row of the chats list.
type MobileThreadVM struct {
	ID        string
	Title     string
	Preview   string
	UpdatedAt int64
	Running   bool
}

// PairVM drives the sign-in screen.
type PairVM struct {
	Code     string
	Error    Txt
	Busy     bool
	OnInput  func(string)
	OnSubmit func()
}

// MobileComposerVM drives the phone composer.
type MobileComposerVM struct {
	Text           string
	Attachments    []domain.Attachment
	Running        bool
	CanSend        bool // the connection allows sending
	STTAvailable   bool
	ModelState     string
	Voice          VoiceVM
	OnInput        func(string)
	OnSubmit       func()
	OnStop         func()
	OnMic          func()
	OnAttach       func() // any file
	OnTakePhoto    func() // camera
	OnPickPhotos   func() // photo library
	OnRemoveAttach func(id string)
}

// MobileSettingsVM drives the settings screen.
type MobileSettingsVM struct {
	Model         ModelVM
	Origin        string
	Version       string
	AutoSpeak     bool
	TTSAvailable  bool
	WakeAvailable bool
	WakeOn        bool
	WakeWord      string
	OnAutoSpeak   func(bool)
	OnWake        func()
	OnLoadModel   func()
	OnUnloadModel func()
	OnSignOut     func()
	OnTheme       func(string)
	OnLocale      func(string)
}

// MobileProps drive the whole phone app.
type MobileProps struct {
	Screen      string
	Prefs       Preferences
	Conn        ConnVM
	Announcer   ui.Node
	Pair        PairVM
	Threads     []MobileThreadVM
	Now         int64
	ChatTitle   string
	Chat        ChatProps
	Composer    MobileComposerVM
	Settings    MobileSettingsVM
	FilePicker  ui.Node
	Toasts      []ToastVM
	OnNav       func(screen string)
	OnBack      func()
	OnOpen      func(id string)
	OnNewChat   func()
	OnDelete    func(id string)
	OnRetry     func()
	OnWake      func()
	OnDismissTo func(id string)
}

// MobileRootProps bind the locale runtime to the phone app.
type MobileRootProps struct {
	Locale i18n.LocaleState
	App    MobileProps
}

// MobileRoot provides translations for the phone app.
func MobileRoot(p MobileRootProps) ui.Node {
	return i18n.Provider(i18n.ProviderProps{Locale: p.Locale, Bundle: Bundle(), Child: ui.CreateElement(MobileApp, p.App)})
}

// MobileApp lays out the current screen. Each screen is a keyed component,
// so moving between screens remounts it with fresh hooks.
func MobileApp(p MobileProps) ui.Node {
	tr := UseTr()
	showNav := p.Screen == ScreenChats || p.Screen == ScreenSettings
	var screen ui.Node
	switch p.Screen {
	case ScreenPair:
		screen = WithKey(ui.CreateElement(pairScreen, p.Pair), ScreenPair)
	case ScreenChat:
		screen = WithKey(ui.CreateElement(chatScreen, p), ScreenChat)
	case ScreenSettings:
		screen = WithKey(ui.CreateElement(settingsScreen, p), ScreenSettings)
	default:
		screen = WithKey(ui.CreateElement(chatsScreen, p), ScreenChats)
	}
	return Div(
		ID(AppShellID),
		ClassStr(ClassNames("m-app", "m-screen-"+p.Screen, When(showNav, "has-nav"))),
		Lang(tr.Locale()), Dir(tr.Dir()),
		Data("theme", p.Prefs.Theme), Data("motion", p.Prefs.Motion),
		p.Announcer,
		// Keyed: the banner comes and goes before the screen, which must not be
		// rebuilt (and lose its scroll position) when the connection changes.
		If(p.Screen != ScreenPair && p.Conn.State != domain.ConnOnline && p.Conn.State != domain.ConnChecking,
			WithKey(ui.CreateElement(connBanner, connBannerProps{Conn: p.Conn, OnRetry: p.OnRetry, OnWake: p.OnWake}), "conn-banner")),
		screen,
		If(showNav, ui.CreateElement(bottomNav, p)),
		p.FilePicker,
		ui.CreateElement(Toasts, ToastsProps{Items: p.Toasts, OnClose: p.OnDismissTo}),
	)
}

// ---- Connection -------------------------------------------------------------

type connBannerProps struct {
	Conn    ConnVM
	OnRetry func()
	OnWake  func()
}

func connBanner(p connBannerProps) ui.Node {
	tr := UseTr()
	var title, body, icon string
	var action ui.Node
	switch p.Conn.State {
	case domain.ConnOffline:
		icon, title, body = "radio", tr.T("mobile.conn.offline"), tr.T("mobile.conn.offlineBody")
	case domain.ConnLaptopOffline:
		icon, title, body = "power", tr.T("mobile.conn.laptopOffline"), tr.T("mobile.conn.laptopOfflineBody")
		label := pick(p.Conn.Waking, tr.T("mobile.conn.waking"), tr.T("mobile.conn.wake"))
		action = ui.CreateElement(bannerAction, bannerActionProps{Label: label, Busy: p.Conn.Waking, OnClick: p.OnWake})
	case domain.ConnSignedOut:
		icon, title, body = "shield", tr.T("mobile.conn.signedOut"), ""
	default:
		icon, title = "alert", tr.T("mobile.conn.unreachable")
		if p.Conn.RetryInSec > 0 {
			body = tr.T("mobile.conn.retryIn", Args{"seconds": p.Conn.RetryInSec})
		}
		action = ui.CreateElement(bannerAction, bannerActionProps{Label: tr.T("mobile.conn.retryNow"), OnClick: p.OnRetry})
	}
	return Div(ID("m-conn-banner"), ClassStr(ClassNames("m-conn", "is-"+string(p.Conn.State))), Role("status"),
		Icon(icon, "m-conn-icon"),
		Div(ClassStr("m-conn-copy"), Strong(title), If(body != "", Span(body))),
		action,
	)
}

type bannerActionProps struct {
	Label   string
	Busy    bool
	OnClick func()
}

func bannerAction(p bannerActionProps) ui.Node {
	return Button(ClassStr("m-btn m-btn-sm"), Type("button"), Disabled(p.Busy), AriaBusy(p.Busy), OnClick(p.OnClick),
		If(p.Busy, Icon("spinner", "spin")), Span(p.Label))
}

// connDot is the small status light in app bars.
func connDot(tr Loc, s domain.ConnState) ui.Node {
	key := map[domain.ConnState]string{
		domain.ConnOnline: "mobile.conn.online", domain.ConnChecking: "mobile.conn.checking",
		domain.ConnOffline: "mobile.conn.offline", domain.ConnLaptopOffline: "mobile.conn.laptopOffline",
		domain.ConnSignedOut: "mobile.conn.signedOut",
	}[s]
	if key == "" {
		key = "mobile.conn.unreachable"
	}
	return Span(ClassStr(ClassNames("m-dot", "is-"+string(s))), Role("img"), AriaLabel(tr.T(key)), Title(tr.T(key)))
}

// ---- Pairing ----------------------------------------------------------------

func pairScreen(p PairVM) ui.Node {
	tr := UseTr()
	focus := ui.UseFocusManager()
	ui.UseEffect(func() func() {
		focus.FocusByID("m-pair-code")
		return nil
	}, true)
	valid := domain.ValidPairingCode(domain.NormalizePairingCode(p.Code))
	useSyncedValue("m-pair-code", p.Code)
	return Main(ID(MainID), ClassStr("m-pair"),
		Mascot(tr, "ready", "xl", true),
		H1(ClassStr("m-pair-title"), tr.T("mobile.pair.title")),
		P(ClassStr("m-pair-body"), tr.T("mobile.pair.body")),
		Form(ClassStr("m-pair-form"), Attr("novalidate", true),
			OnSubmit(func(e ui.Event) {
				e.PreventDefault()
				if !p.Busy {
					p.OnSubmit()
				}
			}),
			Label(For("m-pair-code"), ClassStr("m-label"), tr.T("mobile.pair.codeLabel")),
			Input(ID("m-pair-code"), ClassStr("m-input m-code"), Type("text"), Value(p.Code),
				Attr("inputmode", "numeric"), Attr("autocomplete", "one-time-code"), Attr("maxlength", "11"),
				Attr("enterkeyhint", "go"), Attr("spellcheck", "false"),
				AttrIf(!p.Error.IsZero(), "aria-invalid", "true"),
				AttrIf(!p.Error.IsZero(), "aria-describedby", "m-pair-error"),
				OnInput(func(e ui.Event) { p.OnInput(e.GetValue()) })),
			If(!p.Error.IsZero(), P(ID("m-pair-error"), ClassStr("m-error"), Role("alert"), tr.Text(p.Error))),
			Button(ClassStr("m-btn m-btn-primary m-btn-block"), Type("submit"), Disabled(p.Busy || !valid), AriaBusy(p.Busy),
				If(p.Busy, Icon("spinner", "spin")),
				Span(pick(p.Busy, tr.T("mobile.pair.connecting"), tr.T("mobile.pair.connect")))),
		),
		P(ClassStr("m-hint"), Icon("info"), Span(tr.T("mobile.pair.hint"))),
	)
}

// ---- Chats list -------------------------------------------------------------

func chatsScreen(p MobileProps) ui.Node {
	tr := UseTr()
	return ui.Fragment(
		Header(ClassStr("m-appbar"),
			Img(ClassStr("m-brand-mark"), Src("/icon-192.png"), altText(""), Attr("width", "32"), Attr("height", "32")),
			H1(ClassStr("m-appbar-title"), tr.T("mobile.chats.title")),
			connDot(tr, p.Conn.State),
		),
		Main(ID(MainID), ClassStr("m-main m-chats"), TabIndex(-1),
			IfElse(len(p.Threads) == 0,
				Div(ClassStr("m-empty"),
					Mascot(tr, "ready", "xl", true),
					H2(tr.T("mobile.chats.empty")),
					P(tr.T("mobile.chats.emptyBody")),
				),
				Ul(ClassStr("m-thread-list"), Role("list"), AriaLabel(tr.T("mobile.chats.title")),
					MapKeyedComponent(p.Threads, func(t MobileThreadVM) any { return t.ID }, func(t MobileThreadVM) ui.Node {
						return threadRow(tr, t, p)
					}),
				),
			),
		),
		ui.CreateElement(fab, fabProps{Label: tr.T("mobile.chats.new"), OnClick: p.OnNewChat}),
	)
}

func threadRow(tr Loc, t MobileThreadVM, p MobileProps) ui.Node {
	preview := t.Preview
	if preview == "" {
		preview = tr.T("mobile.chats.noMessages")
	}
	return Li(ClassStr(ClassNames("m-thread", When(t.Running, "is-running"))),
		Button(ID("m-open-"+t.ID), ClassStr("m-thread-open"), Type("button"), OnClick(func() { p.OnOpen(t.ID) }),
			Span(ClassStr("m-thread-title"), t.Title),
			Span(ClassStr("m-thread-preview"), preview),
			Span(ClassStr("m-thread-time"), If(t.Running, Span(ClassStr("pulse-dot"), AriaHidden(true))), tr.Ago(t.UpdatedAt, time.UnixMilli(p.Now))),
		),
		ui.CreateElement(MenuButton, MenuButtonProps{
			ID: "m-thread-" + t.ID, Label: tr.T("mobile.chats.options", Args{"title": t.Title}), Align: "end",
			Items: []MenuItem{{Key: "delete", Icon: "trash", Label: tr.T("mobile.chats.delete"), Danger: true, OnSelect: func() { p.OnDelete(t.ID) }}},
		}),
	)
}

type fabProps struct {
	Label   string
	OnClick func()
}

func fab(p fabProps) ui.Node {
	return Button(ID("m-new-chat"), ClassStr("m-fab"), Type("button"), OnClick(p.OnClick), Icon("chat-new"), Span(p.Label))
}

// ---- Bottom navigation ------------------------------------------------------

func bottomNav(p MobileProps) ui.Node {
	tr := UseTr()
	item := func(screen, icon, key string) ui.Node {
		on := p.Screen == screen
		return Button(ID("m-nav-"+screen), ClassStr(ClassNames("m-nav-item", When(on, "is-active"))), Type("button"),
			AttrIf(on, "aria-current", "page"), OnClick(func() { p.OnNav(screen) }),
			Icon(icon), Span(tr.T(key)))
	}
	return Nav(ClassStr("m-nav"), AriaLabel(tr.T("mobile.nav.label")),
		item(ScreenChats, "chat-new", "mobile.nav.chats"),
		item(ScreenSettings, "settings", "mobile.nav.settings"),
	)
}

// ---- Chat -------------------------------------------------------------------

func chatScreen(p MobileProps) ui.Node {
	tr := UseTr()
	return ui.Fragment(
		Header(ClassStr("m-appbar m-appbar-chat"),
			IconButton("back", tr.T("mobile.chat.back"), p.OnBack, ID("m-back"), ClassStr("icon-btn m-back")),
			H1(ClassStr("m-appbar-title"), p.ChatTitle),
			connDot(tr, p.Conn.State),
		),
		Main(ID(MainID), ClassStr("m-main m-chat"), TabIndex(-1),
			WithKey(ui.CreateElement(Chat, p.Chat), "chat-"+p.Chat.ThreadID),
		),
		ui.CreateElement(mobileComposer, p.Composer),
	)
}

func mobileComposer(p MobileComposerVM) ui.Node {
	tr := UseTr()
	prompt := draft.UseCurrent()
	value := useComposerValue(prompt, p.Text, true)
	listening := p.Voice.Phase != "" && p.Voice.Phase != "idle"
	placeholder := tr.T("composer.placeholder")
	if p.ModelState == ModelUnloaded || p.ModelState == ModelError {
		placeholder = tr.T("composer.placeholderAsleep")
	}
	shiftBreak := ui.UseRef(false) // the last Enter was Shift+Enter: keep its line break
	sendFromKey := func(text string) {
		if !p.Running && p.CanSend && (strings.TrimSpace(text) != "" || len(p.Attachments) > 0) {
			p.OnSubmit()
		}
	}
	return Section(ClassStr(ClassNames("m-composer", When(listening, "is-listening"))), AriaLabel(tr.T("composer.region")),
		ui.If(len(p.Attachments) > 0, func() ui.Node {
			return Ul(ClassStr("attachments m-attachments"), Role("list"),
				MapKeyedComponent(p.Attachments, func(a domain.Attachment) any { return a.ID }, func(a domain.Attachment) ui.Node {
					isPhoto := a.Kind == "image" && a.DataURL != ""
					return Li(ClassStr(ClassNames("att-chip", When(isPhoto, "has-thumb"))),
						IfElse(isPhoto,
							Img(ClassStr("att-thumb"), Src(a.DataURL), altText(""), Attr("decoding", "async")),
							Icon(pick(a.Kind == "image", "image", "file"))),
						Span(ClassStr("att-name"), a.Name),
						IconButton("close", tr.T("composer.removeAttachment", Args{"name": a.Name}), func() { p.OnRemoveAttach(a.ID) }, ClassStr("icon-btn icon-btn-sm")))
				}))
		}),
		ui.If(listening, func() ui.Node {
			return P(ClassStr("m-voice-status"), Role("status"), Icon("wave"), Span(tr.Text(p.Voice.Label)))
		}),
		Form(ClassStr("m-composer-row"), Attr("novalidate", true),
			OnSubmit(func(e ui.Event) {
				e.PreventDefault()
				text := p.Text
				if prompt != nil {
					text = prompt.Get()
				}
				if p.Running {
					p.OnStop()
				} else if (text != "" || len(p.Attachments) > 0) && p.CanSend {
					p.OnSubmit()
				}
			}),
			// Attach menu: take a photo, choose from the library, or any file.
			// Items run inside the tap, so the browser lets them open pickers.
			ui.CreateElement(MenuButton, MenuButtonProps{
				ID: "m-attach", Label: tr.T("composer.attach"), Icon: "plus",
				Items: []MenuItem{
					{Key: "camera", Icon: "camera", Label: tr.T("mobile.attach.camera"), OnSelect: p.OnTakePhoto},
					{Key: "photos", Icon: "image", Label: tr.T("mobile.attach.photos"), OnSelect: p.OnPickPhotos},
					{Key: "file", Icon: "file", Label: tr.T("mobile.attach.file"), OnSelect: p.OnAttach},
				},
			}),
			Label(For(ComposerInputID), ClassStr("sr-only"), tr.T("composer.inputLabel")),
			// The keyboard shows a Send key (enterkeyhint), so Enter sends;
			// Shift+Enter (hardware keyboards) still starts a new line.
			Textarea(ID(ComposerInputID), ClassStr("m-input m-textarea"), Attr("rows", "1"), Attr("placeholder", placeholder),
				Attr("enterkeyhint", "send"), Attr("maxlength", "32000"), value,
				OnKeyDown(func(e ui.Event) {
					k := keyInfo(e)
					shiftBreak.Set(k.Key == "Enter" && k.Shift)
					if k.Key != "Enter" || k.Composing || k.Shift || k.Alt {
						return
					}
					e.PreventDefault()
					sendFromKey(e.GetValue())
				}),
				OnInput(func(e ui.Event) {
					// Some Android keyboards report their action key only as an
					// inserted line break: take it back out and send instead.
					if !shiftBreak.Get() {
						if v, ok := takeInsertedLineBreak(e); ok {
							p.OnInput(v)
							sendFromKey(v)
							return
						}
					}
					shiftBreak.Set(false)
					p.OnInput(e.GetValue())
				})),
			// Keyed by role: stop, send and mic own different handlers.
			prompt.Action(p.Text, func(text string) ui.Node {
				props := p
				props.Text = text
				return WithKey(ui.CreateElement(composerAction, props), composerActionKind(props))
			}),
		),
	)
}

func composerActionKind(p MobileComposerVM) string {
	switch {
	case p.Running:
		return "stop"
	case p.Text != "" || len(p.Attachments) > 0:
		return "send"
	}
	return "mic"
}

// composerAction is the trailing round button: stop while replying, send
// when there is something to send, otherwise the microphone.
func composerAction(p MobileComposerVM) ui.Node {
	tr := UseTr()
	listening := p.Voice.Phase != "" && p.Voice.Phase != "idle"
	switch composerActionKind(p) {
	case "stop":
		return Button(ID("m-stop"), ClassStr("m-round m-round-stop"), Type("submit"), AriaLabel(tr.T("composer.stop")), Icon("stop"))
	case "send":
		return Button(ID("m-send"), ClassStr("m-round m-round-send"), Type("submit"), AriaLabel(tr.T("composer.send")),
			Disabled(!p.CanSend), Icon("send"))
	default:
		return Button(ID("m-mic"), ClassStr(ClassNames("m-round m-round-mic", When(listening, "is-active"))), Type("button"),
			AriaLabel(pick(listening, tr.T("composer.stopDictation"), tr.T("composer.dictate"))), AriaPressed(listening),
			Disabled(!p.STTAvailable || !p.CanSend), OnClick(p.OnMic), Icon("mic"))
	}
}

// ---- Settings ---------------------------------------------------------------

func settingsScreen(p MobileProps) ui.Node {
	tr := UseTr()
	s := p.Settings
	modelLabel := map[string]string{ModelLoaded: "model.ready", ModelLoading: "model.loading", ModelUnloaded: "model.asleep", ModelError: "model.error"}[s.Model.State]
	online := p.Conn.State == domain.ConnOnline
	if modelLabel == "" || !online {
		modelLabel = "model.checking" // the last known state may be stale
	}
	return ui.Fragment(
		Header(ClassStr("m-appbar"), H1(ClassStr("m-appbar-title"), tr.T("settings.title")), connDot(tr, p.Conn.State)),
		Main(ID(MainID), ClassStr("m-main m-settings"), TabIndex(-1),
			section(tr.T("mobile.settings.laptop"),
				row(tr.T("mobile.settings.connection"), Span(ID("m-conn-state"), connLabel(tr, p.Conn.State))),
				row(tr.T("mobile.settings.model"), Span(ID("m-model-state"), tr.T(modelLabel))),
				If(s.Origin != "", row(tr.T("mobile.settings.address"), Span(ClassStr("m-mono"), s.Origin))),
				If(online, ui.CreateElement(modelButton, s)),
			),
			section(tr.T("settings.tab.voice"),
				If(s.TTSAvailable, Check(CheckRowProps{ID: "m-autospeak", Icon: "volume", Switch: true, Checked: s.AutoSpeak,
					Label: tr.T("mobile.settings.autoSpeak"), Desc: tr.T("mobile.settings.autoSpeakDesc"), OnChange: s.OnAutoSpeak})),
				If(s.WakeAvailable, Check(CheckRowProps{ID: "m-wake", Icon: "radio", Switch: true, Checked: s.WakeOn,
					Label: tr.T("mobile.settings.wake"), Desc: tr.T("mobile.settings.wakeDesc", Args{"word": s.WakeWord}),
					OnChange: func(bool) { s.OnWake() }})),
				If(!s.TTSAvailable && !s.WakeAvailable, P(ClassStr("m-hint"), tr.T("mobile.settings.voiceUnavailable"))),
			),
			section(tr.T("settings.tab.appearance"),
				Field("m-theme", tr.T("settings.theme"), Sel(SelectProps{ID: "m-theme", Value: p.Prefs.Theme,
					Options: []string{"system", "dark", "light"}, OnChange: s.OnTheme,
					LabelFor: func(v string) string {
						return tr.T(map[string]string{"system": "settings.themeSystem", "dark": "settings.themeDark", "light": "settings.themeLight"}[v])
					}}), ""),
				Field("m-locale", tr.T("settings.language"), Sel(SelectProps{ID: "m-locale", Value: tr.Locale(),
					Options: l10n.Codes(), OnChange: s.OnLocale, LabelFor: nativeLocaleName}), ""),
			),
			section(tr.T("mobile.settings.phone"),
				P(ClassStr("m-hint"), tr.T("mobile.settings.privacy")),
				ui.CreateElement(textButton, textButtonProps{Class: "m-btn m-btn-danger m-btn-block", Icon: "logout",
					Label: tr.T("mobile.settings.signOut"), OnClick: s.OnSignOut}),
			),
			If(s.Version != "", P(ClassStr("m-version"), tr.T("mobile.settings.version", Args{"version": s.Version}))),
		),
	)
}

func modelButton(s MobileSettingsVM) ui.Node {
	tr := UseTr()
	asleep := s.Model.State == ModelUnloaded || s.Model.State == ModelError
	return Button(ID("m-model-toggle"), ClassStr("m-btn m-btn-block"), Type("button"), Disabled(s.Model.State == ModelLoading),
		OnClick(func() {
			if asleep {
				s.OnLoadModel()
			} else {
				s.OnUnloadModel()
			}
		}),
		Icon(pick(asleep, "power", "moon")), Span(pick(asleep, tr.T("model.wake"), tr.T("model.unload"))))
}

func section(title string, children ...any) ui.Node {
	return Section(append([]any{ClassStr("m-card"), H2(ClassStr("m-card-title"), title)}, children...)...)
}

func row(label string, value ui.Node) ui.Node {
	return Div(ClassStr("m-row"), Span(ClassStr("m-row-label"), label), Span(ClassStr("m-row-value"), value))
}

func nativeLocaleName(code string) string {
	for _, l := range l10n.Locales {
		if l.Code == code {
			return l.NativeName
		}
	}
	return code
}

func connLabel(tr Loc, s domain.ConnState) string {
	switch s {
	case domain.ConnOnline:
		return tr.T("mobile.conn.online")
	case domain.ConnChecking:
		return tr.T("mobile.conn.checking")
	case domain.ConnOffline:
		return tr.T("mobile.conn.offline")
	case domain.ConnLaptopOffline:
		return tr.T("mobile.conn.laptopOffline")
	case domain.ConnSignedOut:
		return tr.T("mobile.conn.signedOut")
	}
	return tr.T("mobile.conn.unreachable")
}
