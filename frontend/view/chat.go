package view

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

// Chat renders the transcript region or the welcome state. Both are the one
// transcript component with the same root <section>, so the first message
// patches it in place: swapping roots made GWC re-insert the new one after
// the composer, putting the composer above the conversation.
func Chat(p ChatProps) ui.Node {
	return ui.CreateElement(transcript, p)
}

// transcriptOverscan is how far beyond the viewport turns stay rendered.
func transcriptOverscan(viewport float64) float64 { return max(600, 1.5*viewport) }

// Geometry belongs to one mounted transcript. Streaming changes message
// content far more often than it changes row identity or measured pitch.
type turnLayout struct {
	ids      []string
	index    map[string]int
	heights  map[string]float64
	geometry *domain.TurnGeometry
}

func (l *turnLayout) syncIDs(turns []domain.RenderTurn) {
	start := 0
	if len(turns) >= len(l.ids) {
		same := true
		for i := range l.ids {
			if turns[i].Anchor.ID != l.ids[i] {
				same = false
				break
			}
		}
		if same {
			start = len(l.ids)
			if start == len(turns) {
				return
			}
		}
	}
	if start == 0 {
		l.ids = make([]string, 0, len(turns))
		l.index = make(map[string]int, len(turns))
	}
	for i := start; i < len(turns); i++ {
		id := turns[i].Anchor.ID
		l.ids = append(l.ids, id)
		l.index[id] = i
	}
	l.geometry = nil
}

func (l *turnLayout) updateHeights(rows map[string]float64) {
	for id, h := range rows {
		if l.heights[id] != h {
			l.heights[id] = h
			l.geometry = nil
		}
	}
}

func (l *turnLayout) currentGeometry() *domain.TurnGeometry {
	if l.geometry == nil {
		l.geometry = domain.IndexTurnPitches(domain.TurnPitches(l.ids, l.heights))
	}
	return l.geometry
}

// transcript renders the conversation. Long threads are windowed: only the
// turns near the viewport exist in the DOM and padding stands in for the rest
// (heights measured after each commit, estimated until then), so a thousand
// turns cost about as much memory as a screenful. It also reports and
// restores the reader's position (a turn plus an offset into it).
func transcript(p ChatProps) ui.Node {
	tr := UseTr()
	n := len(p.Turns)
	virtual := n > domain.VirtualizeAfterTurns
	layout := ui.UseRef[*turnLayout](nil)
	if layout.Get() == nil {
		layout.Set(&turnLayout{heights: make(map[string]float64)})
	}
	measured := layout.Get()
	var geometry *domain.TurnGeometry
	if virtual {
		measured.syncIDs(p.Turns)
		geometry = measured.currentGeometry()
	}

	// reading: the reader is positioned mid-thread (their place is kept);
	// otherwise they follow the end (the window always reaches the last turn
	// and the app pins the scroll to it).
	reading := ui.UseRef(p.Anchor.Restores())
	viewport := ui.UseRef(900.0) // corrected by the first scroll event
	overscan := transcriptOverscan(viewport.Get())
	initial := ui.UseMemo(func() domain.TurnWindow {
		if reading.Get() {
			measured.syncIDs(p.Turns)
			if k, ok := measured.index[p.Anchor.TurnID]; ok {
				initialGeometry := measured.currentGeometry()
				return initialGeometry.Window(initialGeometry.Offset(k)+p.Anchor.Offset, viewport.Get(), overscan)
			}
		}
		return domain.TurnWindow{End: -1}
	}, true)
	win := ui.UseState(initial)
	w := domain.TurnWindow{End: -1}
	switch {
	case !virtual:
	case reading.Get():
		w = geometry.Resolve(win.Get())
	default:
		w = geometry.Window(geometry.Offset(n)-viewport.Get(), viewport.Get(), overscan)
	}
	start, end := w.Span(n)

	// Keep the reader's place when our own layout moves. Changing the window
	// or the padding (estimates replaced by measurements) shifts everything
	// below it, and the browser's scroll anchoring does not cover padding. So
	// read the turn at the top right before such a commit and put it back
	// after. Read here, synchronously before the commit, so a touch fling in
	// progress is not dragged back. The first commit restores the saved
	// position the same way.
	opening := ui.UseRef(pick(p.Anchor.Restores(), p.Anchor, domain.ScrollAnchor{}))
	pending := ui.UseRef(domain.ScrollAnchor{})
	pendingTop := ui.UseRef(0.0)
	committed := ui.UseRef(domain.TurnWindow{Start: -1})
	capture := domain.ScrollAnchor{}
	if c := committed.Get(); virtual && reading.Get() && c.Start >= 0 && (c.Start != start || c.PadTop != w.PadTop) {
		capture = domTopRow(ChatScrollID)
		top, _ := domScrollInfo(ChatScrollID)
		pendingTop.Set(top)
	}
	pending.Set(capture) // only this render's capture may be applied after its commit

	// lastPlace is the reader's position as of their latest scroll; layout
	// that settles later (fonts, images, applets) must not move them off it.
	lastPlace := ui.UseRef(p.Anchor)
	lastTop := ui.UseRef(-1.0) // scroll offset when lastPlace was recorded
	ui.UseEffect(func() func() {
		return domOnContentResize(ChatScrollID, func() {
			// Only correct layout shifts: if the offset moved since lastPlace
			// was recorded, the reader is scrolling and their scroll wins.
			if top, _ := domScrollInfo(ChatScrollID); lastTop.Get() >= 0 && (top-lastTop.Get() > 1 || lastTop.Get()-top > 1) {
				return
			}
			if a := lastPlace.Get(); reading.Get() && a.Restores() {
				domScrollToRow(ChatScrollID, a.TurnID, a.Offset)
			} else if !reading.Get() {
				domScrollToEnd(ChatScrollID)
			}
		})
	}, true)

	onScroll := func() {
		a := domTopRow(ChatScrollID)
		known := a.TurnID != "" || a.AtEnd // false: only padding is on screen
		var top, vh float64
		if virtual || known {
			top, vh = domScrollInfo(ChatScrollID)
		}
		if known {
			lastPlace.Set(a)
			lastTop.Set(top)
		}
		wasReading := reading.Get()
		reading.Set(!a.AtEnd)
		if virtual {
			if vh > 0 {
				viewport.Set(vh)
			}
			vh = viewport.Get()
			fresh := measured.currentGeometry()
			next := domain.TurnWindow{End: -1}
			if !known {
				// A long jump into the padding: window around the raw offset.
				next = fresh.Window(top, vh, transcriptOverscan(vh))
			} else if k, ok := measured.index[a.TurnID]; ok && a.Restores() {
				// Position in turn terms (the turn at the top and how far into
				// it), not the raw offset: the offset is relative to padding
				// laid out from older estimates, the turn is not. So the new
				// window always contains what is on screen.
				next = fresh.Window(fresh.Offset(k)+a.Offset, vh, transcriptOverscan(vh))
			}
			if cur := win.Get(); next.Start != cur.Start || next.End != cur.End || wasReading != reading.Get() {
				win.Set(next)
			}
		}
		if p.OnAnchor != nil && known {
			p.OnAnchor(a)
		}
	}
	// One stable scroll listener per mount, always calling this render's handler.
	scrollFn := ui.UseRef(onScroll)
	scrollFn.Set(onScroll)
	ui.UseEffect(func() func() {
		return domOnScroll(ChatScrollID, func() { scrollFn.Get()() })
	}, true)
	// After every commit: learn the rendered turns' real heights, then put
	// back the reader's place if this commit could have moved it.
	ui.UseLayoutEffect(func() func() {
		measured.updateHeights(domMeasureRows(ChatScrollID))
		if a := opening.Get(); a.Restores() {
			opening.Set(domain.ScrollAnchor{})
			domScrollToRow(ChatScrollID, a.TurnID, a.Offset)
		} else if a := pending.Get(); a.Restores() {
			// Skip if the reader scrolled between this render and its commit:
			// our padding change alone never moves the offset.
			if top, _ := domScrollInfo(ChatScrollID); top-pendingTop.Get() <= 1 && pendingTop.Get()-top <= 1 {
				domScrollToRow(ChatScrollID, a.TurnID, a.Offset)
			}
		} else if virtual && !reading.Get() {
			// Following: the tail was just re-laid out; stay on the end (the
			// app's own pin only runs when the whole app commits).
			domScrollToEnd(ChatScrollID)
		}
		pending.Set(domain.ScrollAnchor{})
		committed.Set(domain.TurnWindow{Start: start, End: end, PadTop: w.PadTop})
		return nil
	})

	if n == 0 {
		return Section(ID(ChatScrollID), ClassStr("chat-scroll"), AriaLabel(tr.T("chat.region")),
			ui.CreateElement(EmptyState, p))
	}
	listStyle := map[string]string{}
	if virtual {
		listStyle["padding-block-start"] = fmt.Sprintf("%.0fpx", w.PadTop)
		listStyle["padding-block-end"] = fmt.Sprintf("%.0fpx", w.PadBottom)
	}
	return Section(
		ID(ChatScrollID),
		ClassStr(ClassNames("chat-scroll", When(virtual, "is-virtual"))),
		AriaLabel(tr.T("chat.region")),
		AriaBusy(p.Running),
		Ol(ClassStr("messages"), Role("list"), Style(listStyle),
			MapKeyedIndexed(p.Turns[start:end], func(_ int, turn domain.RenderTurn) any { return turn.Anchor.ID }, func(offset int, turn domain.RenderTurn) ui.Node {
				index := start + offset
				return ui.CreateElement(MessageItem, MessageProps{
					Turn:         turn,
					Index:        index,
					Total:        pick(virtual, n, 0),
					IsLast:       index == n-1,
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
	alt := ""
	if !decorative {
		alt = tr.T("chat.mascotAlt")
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
	switch m.State {
	case ModelUnloaded:
		return Div(ClassStr("callout"),
			Span(ClassStr("callout-icon"), Icon("power")),
			Div(ClassStr("callout-copy"), Strong(tr.T("model.asleepTitle")), P(tr.T("model.asleepBody"))),
			ui.CreateElement(wakeButton, wakeButtonProps{OnClick: p.OnLoad}),
		)
	case ModelLoading:
		return Div(ClassStr("callout is-loading"),
			Span(ClassStr("callout-icon"), Icon("spinner", "spin")),
			Div(ClassStr("callout-copy"),
				Strong(tr.T("model.wakingTitle")),
				If(m.Stage != "", P(ClassStr("callout-stage"), m.Stage)),
				LoadBar(tr, m),
			),
		)
	case ModelError:
		return Div(ClassStr("callout is-error"), Role("alert"),
			Span(ClassStr("callout-icon"), Icon("alert")),
			Div(ClassStr("callout-copy"), Strong(tr.T("model.errorTitle")), If(m.Error != "", P(m.Error))),
			ui.CreateElement(wakeButton, wakeButtonProps{Retry: true, OnClick: p.OnLoad}),
		)
	}
	return nil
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
	Total        int // set when the transcript is windowed (aria-setsize/posinset)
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
	markdown := ""
	if isAsst {
		markdown = m.Content
	}
	blocks := ui.UseMemoOf(domain.ParseMarkdown, markdown)
	headingID := "msg-" + id + "-who"
	speakingNow := isAsst && p.Voice.SpeakingMsgID == id

	whoKey := "chat.you"
	if isAsst {
		whoKey = "chat.inkling"
	} else if isReminder {
		whoKey = "chat.reminder"
	}

	var images, files, reasoning, toolRuns ui.Node
	if len(m.Images) > 0 {
		images = Ul(ClassStr("thumbs"), Role("list"), AriaLabel(tr.T("chat.attachments")),
			Range(len(m.Images), func(i int) ui.Node {
				return Li(ClassStr("thumb"), Img(Src(m.Images[i]), Alt(tr.T("chat.imageAlt", Args{"n": i + 1, "total": len(m.Images)})), Attr("loading", "lazy")))
			}))
	}
	if len(m.Anchor.DataNames) > 0 {
		files = Ul(ClassStr("file-chips"), Role("list"), AriaLabel(tr.T("chat.attachments")),
			Map(m.Anchor.DataNames, func(n string) ui.Node { return Li(ClassStr("file-chip"), Icon("file"), Span(n)) }))
	}

	if isAsst && m.Reasoning != "" {
		var reasoningSummary string
		if streaming && m.Content == "" {
			reasoningSummary = tr.T("chat.thinking")
		} else {
			reasoningSummary = tr.T("chat.thoughtFor", Args{"seconds": tr.Num(float64(m.ReasoningMs)/1000, 1)})
		}
		reasoning = Details(ClassStr("reasoning"),
			Summary(Icon("bulb"), Span(reasoningSummary), Icon("down", "chev")),
			Pre(ClassStr("reasoning-text"), m.Reasoning),
		)
	}

	if len(m.ToolRuns) > 0 {
		toolRuns = Ul(ClassStr("tool-runs"), Role("list"), AriaLabel(tr.T("chat.toolsUsed")),
			// Repeats of the same call collapse into one entry with a count;
			// failures read as a short card instead of a raw error pill.
			Map(domain.GroupToolRuns(m.ToolRuns), func(g domain.ToolRunGroup) ui.Node {
				r := g.Run
				icon := map[string]string{"running": "spinner", "error": "alert"}[r.State]
				if icon == "" {
					icon = "check"
				}
				detail := domain.CleanToolSummary(r.Summary)
				isCard := r.State == "error" && detail != ""
				return Li(ClassStr(ClassNames("tool-run", "state-"+r.State, When(isCard, "is-card"))),
					AttrIf(detail != "", "title", detail),
					Icon(icon, ClassNames("tool-run-icon", When(r.State == "running", "spin"))),
					Span(ClassStr("sr-only"), tr.T("chat.toolState."+toolState(r.State))),
					Span(ClassStr("tool-run-text"),
						Span(ClassStr("tool-run-name"), domain.HumanizeToolName(r.Name)),
						If(detail != "", Span(ClassStr("tool-run-detail"), detail)),
					),
					If(g.Count > 1, Span(ClassStr("tool-run-count"),
						Span(AriaHidden(true), "×"+tr.Int(g.Count)),
						Span(ClassStr("sr-only"), tr.T("chat.toolRepeat", Args{"count": g.Count})))),
				)
			}))
	}

	var body ui.Node
	switch {
	case isReminder:
		rem := m.Reminder
		body = Div(ClassStr("user-text reminder-prompt"),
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
	case !isAsst:
		body = Div(ClassStr("user-text"), m.Content)
	case m.Content == "" && streaming && p.Model.State == ModelLoading:
		body = Div(ClassStr("inline-load"), Span(tr.T("model.wakingTitle")), LoadBar(tr, p.Model))
	case m.Content == "" && streaming:
		body = Div(ClassStr("typing"), Role("status"), Span(ClassStr("sr-only"), tr.T("chat.typing")),
			Span(ClassStr("dot")), Span(ClassStr("dot")), Span(ClassStr("dot")))
	default:
		body = RenderMarkdownLive(tr, blocks, m.Content, p.OnCopy, p.LoadPreset, streaming)
	}

	showActions := !streaming && strings.TrimSpace(m.Content) != ""
	metrics := metricsLine(tr, m, isAsst && !streaming)

	return Li(
		Data("turn", id),
		AttrIf(p.Total > 0, "aria-setsize", strconv.Itoa(p.Total)),
		AttrIf(p.Total > 0, "aria-posinset", strconv.Itoa(p.Index+1)),
		ClassStr(ClassNames("msg", "msg-"+m.Role, When(isReminder, "is-reminder"), When(streaming, "is-streaming"), When(m.Error, "is-error"),
			When(speakingNow, "is-speaking"), When(speakingNow && p.Voice.SpeakingDucked, "is-ducked"))),
		Article(
			AriaLabelledBy(headingID),
			AriaBusy(streaming),
			H3(ID(headingID), ClassStr("sr-only"), tr.T(whoKey)),
			ui.If(isAsst, func() ui.Node {
				return Div(ClassStr("avatar"), Mascot(tr, pick(streaming, "thinking", "ready"), "sm", true))
			}),
			Div(ClassStr("bubble"),
				contents(images),
				contents(files),
				contents(reasoning),
				contents(toolRuns),
				body,
				contents(ui.If(showActions || metrics != nil, func() ui.Node {
					return Div(ClassStr("msg-foot"),
						ui.If(showActions, func() ui.Node {
							return ui.CreateElement(MessageActions, messageActionsProps{
								ID: id, Content: m.Content, IsAssistant: isAsst, Error: m.Error, Running: p.Running,
								TTSAvailable: p.TTSAvailable, Speaking: speakingNow,
								OnCopy: p.OnCopy, OnRetry: p.OnRetry, OnFork: p.OnFork, OnSpeak: p.OnSpeak,
							})
						}),
						metrics,
					)
				})),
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
