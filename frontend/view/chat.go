package view

import (
	"fmt"
	"strings"
	"time"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

// Chat renders the transcript region or the welcome state.
func Chat(p ChatProps) ui.Node {
	tr := UseTr()
	if len(p.Turns) == 0 {
		return Section(ID(ChatScrollID), ClassStr("chat-scroll"), AriaLabel(tr.T("chat.region")),
			ui.CreateElement(EmptyState, p))
	}
	type row struct {
		Turn   domain.RenderTurn
		Index  int
		IsLast bool
	}
	rows := make([]row, 0, len(p.Turns))
	for i, t := range p.Turns {
		rows = append(rows, row{Turn: t, Index: i, IsLast: i == len(p.Turns)-1})
	}
	return Section(
		ID(ChatScrollID),
		ClassStr("chat-scroll"),
		AriaLabel(tr.T("chat.region")),
		AriaBusy(p.Running),
		Ol(ClassStr("messages"), Role("list"),
			MapKeyed(rows, func(r row) any { return r.Turn.Anchor.ID }, func(r row) ui.Node {
				return ui.CreateElement(MessageItem, MessageProps{
					Turn:         r.Turn,
					Index:        r.Index,
					IsLast:       r.IsLast,
					Running:      p.Running,
					Model:        p.Model,
					Voice:        p.Voice,
					TTSAvailable: p.TTSAvailable,
					OnCopy:       p.OnCopy,
					OnRetry:      p.OnRetry,
					OnFork:       p.OnFork,
					OnSpeak:      p.OnSpeak,
					LoadPreset:   p.LoadPreset,
				})
			}),
		),
	)
}

// Mascot renders Inkling with a state-driven animation.
func Mascot(tr Loc, state, size string, decorative bool) ui.Node {
	alt := tr.T("chat.mascotAlt")
	if decorative {
		alt = ""
	}
	return Div(
		ClassStr(ClassNames("mascot", "mascot-"+size, "is-"+state)),
		Span(ClassStr("mascot-halo"), AriaHidden(true)),
		Span(ClassStr("mascot-ring"), AriaHidden(true)),
		Img(ClassStr("mascot-img"), Src("/agent-icon.png"), altText(alt), AttrIf(decorative, "aria-hidden", "true"), Attr("draggable", "false")),
		If(state == "asleep", Span(ClassStr("mascot-zz"), AriaHidden(true), "z", Span("z"), Span("z"))),
	)
}

func mascotState(m ModelVM, running bool) string {
	switch {
	case running:
		return "thinking"
	case m.State == ModelLoading:
		return "waking"
	case m.State == ModelUnloaded || m.State == ModelError:
		return "asleep"
	default:
		return "ready"
	}
}

type starter struct {
	Icon, Key string
	Index     int
}

var starters = []starter{{"sparkles", "idea", 0}, {"globe", "search", 1}, {"apps", "applet", 2}, {"file", "summarize", 3}}

// EmptyState welcomes the user and explains what to do next.
func EmptyState(p ChatProps) ui.Node {
	tr := UseTr()
	greeting := "chat.greetEvening"
	switch p.Greeting {
	case "morning":
		greeting = "chat.greetMorning"
	case "afternoon":
		greeting = "chat.greetAfternoon"
	}
	return Div(
		ClassStr("empty"),
		Mascot(tr, mascotState(p.Model, false), "xl", false),
		H2(ClassStr("greeting"), tr.T(greeting)),
		P(ClassStr("lede"), tr.T("chat.lede")),
		ui.CreateElement(ModelCallout, modelCalloutProps{Model: p.Model, OnLoad: p.OnLoadModel}),
		H3(ClassStr("sr-only"), tr.T("starters.heading")),
		Ul(ClassStr("starters"), Role("list"),
			MapKeyedComponent(starters, func(s starter) any { return s.Key }, func(s starter) ui.Node {
				prompt := tr.T("starters." + s.Key + "Prompt")
				return Li(
					ClassStr(fmt.Sprintf("starter stagger-%d", s.Index)),
					Button(
						ClassStr("starter-btn"), Type("button"),
						AriaDescribedBy("starter-"+s.Key+"-desc"),
						OnClick(func() { p.OnQuickStart(prompt) }),
						Span(ClassStr("starter-icon"), Icon(s.Icon)),
						Span(ClassStr("starter-title"), tr.T("starters."+s.Key+"Title")),
						Span(ID("starter-"+s.Key+"-desc"), ClassStr("starter-desc"), tr.T("starters."+s.Key+"Desc")),
					),
				)
			}),
		),
	)
}

type modelCalloutProps struct {
	Model  ModelVM
	OnLoad func()
}

// ModelCallout explains the model state and offers the next action.
func ModelCallout(p modelCalloutProps) ui.Node {
	tr := UseTr()
	m := p.Model
	return Switch(m.State,
		Case(ModelUnloaded, Div(ClassStr("callout"),
			Span(ClassStr("callout-icon"), Icon("power")),
			Div(ClassStr("callout-copy"), Strong(tr.T("model.asleepTitle")), P(tr.T("model.asleepBody"))),
			ui.CreateElement(wakeButton, wakeButtonProps{OnClick: p.OnLoad}),
		)),
		Case(ModelLoading, Div(ClassStr("callout is-loading"),
			Span(ClassStr("callout-icon"), Icon("spinner", "spin")),
			Div(ClassStr("callout-copy"),
				Strong(tr.T("model.wakingTitle")),
				If(m.Stage != "", P(ClassStr("callout-stage"), m.Stage)),
				LoadBar(tr, m),
			),
		)),
		Case(ModelError, Div(ClassStr("callout is-error"), Role("alert"),
			Span(ClassStr("callout-icon"), Icon("alert")),
			Div(ClassStr("callout-copy"), Strong(tr.T("model.errorTitle")), If(m.Error != "", P(m.Error))),
			ui.CreateElement(wakeButton, wakeButtonProps{Retry: true, OnClick: p.OnLoad}),
		)),
	)
}

// LoadBar is an accessible determinate/indeterminate progress bar.
func LoadBar(tr Loc, m ModelVM) ui.Node {
	pct := OrElse(m.Percent, -1)
	width := "35%"
	if pct >= 0 {
		width = fmt.Sprintf("%.1f%%", pct)
	}
	return Div(
		ClassStr(ClassNames("progress", When(m.Percent == nil, "is-indeterminate"))),
		Role("progressbar"),
		AriaLabel(tr.T("model.loadProgress")),
		Attr("aria-valuemin", "0"), Attr("aria-valuemax", "100"),
		AttrIf(pct >= 0, "aria-valuenow", fmt.Sprintf("%.0f", pct)),
		AttrIf(pct >= 0, "aria-valuetext", tr.T("model.loadingPct", Args{"pct": tr.Num(pct, 0)})),
		Span(ClassStr("progress-fill"), Style(map[string]string{"width": width})),
	)
}

// MessageProps drive one transcript entry.
type MessageProps struct {
	Turn         domain.RenderTurn
	Index        int
	IsLast       bool
	Running      bool
	Model        ModelVM
	Voice        VoiceVM
	TTSAvailable bool
	OnCopy       CopyFunc
	OnRetry      func(string)
	OnFork       func(string)
	OnSpeak      func(string)
	LoadPreset   func(name string, done func(string, error))
}

// contents wraps an optional child in a layout-neutral element so every
// message keeps the same child slots across renders.
func contents(n ui.Node) ui.Node {
	return Span(Style(map[string]string{"display": "contents"}), n)
}

// MessageItem renders one message; parsing is memoised on the content so that
// streaming tokens or status polls do not re-parse the whole transcript. It
// owns no handlers: actions and interactive markdown blocks are components.
func MessageItem(p MessageProps) ui.Node {
	tr := UseTr()
	m := p.Turn
	id := m.Anchor.ID
	isAsst := m.Role == "assistant"
	isReminder := !isAsst && m.Reminder != nil
	streaming := isAsst && p.IsLast && p.Running
	blocks := ui.UseMemoOf(domain.ParseMarkdown, m.Content)
	headingID := "msg-" + id + "-who"
	speakingNow := isAsst && p.Voice.SpeakingMsgID == id

	who := tr.T("chat.you")
	if isAsst {
		who = tr.T("chat.inkling")
	} else if isReminder {
		who = tr.T("chat.reminder")
	}

	images := If(len(m.Images) > 0, Ul(ClassStr("thumbs"), Role("list"), AriaLabel(tr.T("chat.attachments")),
		Range(len(m.Images), func(i int) ui.Node {
			return Li(ClassStr("thumb"), Img(Src(m.Images[i]), Alt(tr.T("chat.imageAlt", Args{"n": i + 1, "total": len(m.Images)})), Attr("loading", "lazy")))
		})))
	files := If(len(m.Anchor.DataNames) > 0, Ul(ClassStr("file-chips"), Role("list"), AriaLabel(tr.T("chat.attachments")),
		Map(m.Anchor.DataNames, func(n string) ui.Node { return Li(ClassStr("file-chip"), Icon("file"), Span(n)) })))

	reasoningSummary := tr.T("chat.thoughtFor", Args{"seconds": tr.Num(float64(m.ReasoningMs)/1000, 1)})
	if streaming && m.Content == "" {
		reasoningSummary = tr.T("chat.thinking")
	}
	reasoning := If(isAsst && m.Reasoning != "", Details(ClassStr("reasoning"),
		Summary(Icon("bulb"), Span(reasoningSummary), Icon("down", "chev")),
		Pre(ClassStr("reasoning-text"), m.Reasoning),
	))

	toolRuns := If(len(m.ToolRuns) > 0, Ul(ClassStr("tool-runs"), Role("list"), AriaLabel(tr.T("chat.toolsUsed")),
		Map(m.ToolRuns, func(r domain.ToolRunInfo) ui.Node {
			icon := map[string]string{"running": "spinner", "error": "alert"}[r.State]
			if icon == "" {
				icon = "check"
			}
			label := r.Name
			if r.Summary != "" {
				label += " · " + r.Summary
			}
			return Li(ClassStr("tool-run state-"+r.State),
				Icon(icon, When(r.State == "running", "spin")),
				Span(ClassStr("sr-only"), tr.T("chat.toolState."+toolState(r.State))),
				Span(label))
		})))

	var reminderBody ui.Node
	if isReminder {
		rem := m.Reminder
		reminderBody = Div(ClassStr("user-text reminder-prompt"),
			Div(ClassStr("reminder-head"),
				Icon("bell"),
				Span(ClassStr("reminder-badge"), tr.T("chat.reminderBadge")),
				Strong(ClassStr("reminder-title"), rem.Title),
			),
			If(rem.Message != "" && !strings.EqualFold(rem.Title, rem.Message),
				Div(ClassStr("reminder-body"), rem.Message)),
			If(strings.TrimSpace(rem.Context) != "",
				Div(ClassStr("reminder-context"), rem.Context)),
		)
	}

	body := Cond(
		Match(isReminder, reminderBody),
		Match(!isAsst, Div(ClassStr("user-text"), m.Content)),
		Match(m.Content == "" && streaming && p.Model.State == ModelLoading,
			Div(ClassStr("inline-load"), Span(tr.T("model.wakingTitle")), LoadBar(tr, p.Model))),
		Match(m.Content == "" && streaming,
			Div(ClassStr("typing"), Role("status"), Span(ClassStr("sr-only"), tr.T("chat.typing")),
				Span(ClassStr("dot")), Span(ClassStr("dot")), Span(ClassStr("dot")))),
		Otherwise(RenderMarkdown(tr, blocks, m.Content, p.OnCopy, p.LoadPreset)),
	)

	showActions := !streaming && strings.TrimSpace(m.Content) != ""
	metrics := metricsLine(tr, m, isAsst && !streaming)

	return Li(
		ClassStr(ClassNames("msg", "msg-"+m.Role, When(isReminder, "is-reminder"), When(streaming, "is-streaming"), When(m.Error, "is-error"),
			When(speakingNow, "is-speaking"), When(speakingNow && p.Voice.SpeakingDucked, "is-ducked"))),
		Article(
			AriaLabelledBy(headingID),
			AriaBusy(streaming),
			H3(ID(headingID), ClassStr("sr-only"), who),
			If(isAsst, Div(ClassStr("avatar"), Mascot(tr, map[bool]string{true: "thinking", false: "ready"}[streaming], "sm", true))),
			Div(ClassStr("bubble"),
				contents(images),
				contents(files),
				contents(reasoning),
				contents(toolRuns),
				body,
				contents(If(showActions || metrics != nil, Div(ClassStr("msg-foot"),
					If(showActions, ui.CreateElement(MessageActions, messageActionsProps{
						ID: id, Content: m.Content, IsAssistant: isAsst, Error: m.Error, Running: p.Running,
						TTSAvailable: p.TTSAvailable, Speaking: speakingNow,
						OnCopy: p.OnCopy, OnRetry: p.OnRetry, OnFork: p.OnFork, OnSpeak: p.OnSpeak,
					})),
					metrics,
				))),
			),
		),
	)
}

func metricsLine(tr Loc, m domain.RenderTurn, show bool) ui.Node {
	if !show || m.Metrics == nil {
		return nil
	}
	var parts []string
	if m.Metrics.TTFT > 0 {
		parts = append(parts, tr.T("chat.ttft", Args{"seconds": tr.Num(m.Metrics.TTFT, 2)}))
	}
	if m.Metrics.TPS > 0 {
		parts = append(parts, tr.T("chat.tps", Args{"rate": tr.Num(m.Metrics.TPS, 1)}))
	}
	if m.Metrics.TTSRenderSeconds > 0 {
		parts = append(parts, tr.T("chat.tts", Args{"seconds": tr.Num(m.Metrics.TTSRenderSeconds, 2), "engine": m.Metrics.TTSEngine}))
	}
	return If(len(parts) > 0, P(ClassStr("metrics"), strings.Join(parts, " · ")))
}

type messageActionsProps struct {
	ID           string
	Content      string
	IsAssistant  bool
	Error        bool // a failed reply: only copy and regenerate make sense
	Running      bool
	TTSAvailable bool
	Speaking     bool
	OnCopy       CopyFunc
	OnRetry      func(string)
	OnFork       func(string)
	OnSpeak      func(string)
}

// MessageActions renders read-aloud, copy, regenerate and fork controls; a
// failed reply offers only copy and regenerate (reading an error aloud or
// forking from it is meaningless). The
// optional ones are their own components so this component's handlers are
// fixed; the "Copied" feedback timer stops on unmount.
func MessageActions(p messageActionsProps) ui.Node {
	tr := UseTr()
	copied, flash := useFlash(1600 * time.Millisecond)
	copyLabel, copyIcon := tr.T("chat.copy"), "copy"
	if copied {
		copyLabel, copyIcon = tr.T("chat.copied"), "check"
	}
	speakLabel := tr.T("chat.listen")
	if p.Speaking {
		speakLabel = tr.T("chat.stopListening")
	}
	return Div(ClassStr("msg-actions"), Role("group"), AriaLabel(tr.T("chat.messageActions")),
		If(p.IsAssistant && p.TTSAvailable && !p.Error, ui.CreateElement(IconButtonC, IconButtonProps{
			Icon: "volume", Label: speakLabel, Pressed: ptr(p.Speaking),
			Class:   ClassNames("icon-btn icon-btn-sm", When(p.Speaking, "is-active")),
			OnClick: func() { p.OnSpeak(p.ID) },
		})),
		IconButton(copyIcon, copyLabel, func() {
			if p.OnCopy(p.Content) {
				flash()
			}
		}, ClassStr(ClassNames("icon-btn icon-btn-sm", When(copied, "is-success")))),
		If(p.IsAssistant, ui.CreateElement(retryButton, p)),
		If(!p.Error, ui.CreateElement(IconButtonC, IconButtonProps{
			Icon: "fork", Label: tr.T("chat.fork"), Class: "icon-btn icon-btn-sm",
			OnClick: func() { p.OnFork(p.ID) },
		})),
	)
}

func retryButton(p messageActionsProps) ui.Node {
	tr := UseTr()
	return IconButton("retry", tr.T("chat.retry"), func() { p.OnRetry(p.ID) }, Disabled(p.Running), ClassStr("icon-btn icon-btn-sm"))
}

func toolState(s string) string {
	switch s {
	case "running", "error":
		return s
	}
	return "done"
}
