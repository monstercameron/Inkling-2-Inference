package view

import (
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

func inlineSpans(tr Loc, spans []domain.InlineSpan) []ui.Node {
	return Map(spans, func(s domain.InlineSpan) ui.Node {
		switch s.Kind {
		case domain.InlineBold:
			return Strong(s.Text)
		case domain.InlineItalic:
			return Em(s.Text)
		case domain.InlineStrike:
			return Del(s.Text)
		case domain.InlineCode:
			return Code(ClassStr("inline-code"), s.Text)
		case domain.InlineLink:
			return A(Href(s.Href), Target("_blank"), Rel("noopener noreferrer"), s.Text,
				Icon("external", "link-icon"), VisuallyHidden(tr.T("common.opensNewTab")))
		default:
			return Span(s.Text)
		}
	})
}

// RenderMarkdown renders pre-parsed blocks. It creates no handlers itself
// (it runs inside MessageItem); every interactive block is a keyed component.
func RenderMarkdown(tr Loc, blocks []domain.MarkdownBlock, raw string, onCopy CopyFunc, loadPreset func(string, func(string, error))) ui.Node {
	return RenderMarkdownLive(tr, blocks, raw, onCopy, loadPreset, false)
}

// appletBuilding reports whether b is an applet still being streamed.
func appletBuilding(b domain.MarkdownBlock, streaming bool) bool {
	return streaming && b.Open && b.Kind == domain.BlockApplet
}

// RenderMarkdownLive is RenderMarkdown for a reply that may still be
// streaming: an applet whose code has not finished arriving shows its code
// flowing in under a "building" veil instead of a half-written preview.
func RenderMarkdownLive(tr Loc, blocks []domain.MarkdownBlock, raw string, onCopy CopyFunc, loadPreset func(string, func(string, error)), streaming bool) ui.Node {
	if len(blocks) == 0 {
		return Div(ClassStr("md"), P(raw))
	}
	return Div(ClassStr("md"), MapKeyedIndexed(blocks, func(i int, b domain.MarkdownBlock) any {
		// The building card and the finished card are different components.
		return strconv.Itoa(i) + "-" + strconv.Itoa(int(b.Kind)) + pick(appletBuilding(b, streaming), "-building", "")
	}, func(_ int, b domain.MarkdownBlock) ui.Node {
		if appletBuilding(b, streaming) {
			return ui.CreateElement(AppletBuilding, appletProps{Lang: b.Lang, Raw: b.Raw})
		}
		switch b.Kind {
		case domain.BlockHeading:
			// Message headings sit under the per-message h3, so start at h4.
			spans := inlineSpans(tr, b.Spans)
			switch b.Level {
			case 1:
				return H4(ClassStr("md-h1"), spans)
			case 2:
				return H5(ClassStr("md-h2"), spans)
			default:
				return H6(ClassStr("md-h3"), spans)
			}
		case domain.BlockParagraph:
			return P(inlineSpans(tr, b.Spans))
		case domain.BlockQuote:
			return Blockquote(inlineSpans(tr, b.Spans))
		case domain.BlockHR:
			return Hr()
		case domain.BlockList:
			items := Map(b.Items, func(it []domain.InlineSpan) ui.Node { return Li(inlineSpans(tr, it)) })
			if b.Ordered {
				return Ol(items)
			}
			return Ul(items)
		case domain.BlockTable:
			return ui.CreateElement(MarkdownTable, mdTableProps{Block: b, OnCopy: onCopy})
		case domain.BlockCode:
			return ui.CreateElement(CodeBlock, codeBlockProps{Lang: b.Lang, Code: b.Raw, OnCopy: onCopy})
		case domain.BlockApplet:
			return ui.CreateElement(AppletCard, appletProps{Lang: b.Lang, Raw: b.Raw, OnCopy: onCopy})
		case domain.BlockAppletPreset:
			return ui.CreateElement(PresetAppletCard, presetProps{Name: b.PresetName, Config: b.PresetArgs, Load: loadPreset, OnCopy: onCopy})
		}
		return nil
	}))
}

type mdTableProps struct {
	Block  domain.MarkdownBlock
	OnCopy CopyFunc
}

// Keep a snapshot of cell strings: RenderMarkdown also accepts blocks from
// callers that reuse their row slices or supply a display table without Raw.
type tableMarkup struct {
	headers   []string
	rows      [][]string
	linkLabel string
	node      ui.Node
}

// MarkdownTable renders a GFM table with a copy-as-Markdown action.
func MarkdownTable(p mdTableProps) ui.Node {
	tr := UseTr()
	b := p.Block
	copied, flash := useFlash(1600 * time.Millisecond)
	summary := tr.T("md.tableSize", Args{"cols": len(b.Headers), "rows": len(b.Rows)})
	copyLabel, copyIcon := tr.T("md.copyTable"), "copy"
	if copied {
		copyLabel, copyIcon = tr.T("chat.copied"), "check"
	}
	cache := ui.UseRef[*tableMarkup](nil)
	table := cache.Get()
	linkLabel := tr.T("common.opensNewTab")
	if table == nil || table.linkLabel != linkLabel || !slices.Equal(table.headers, b.Headers) || !slices.EqualFunc(table.rows, b.Rows, slices.Equal[[]string]) {
		table = &tableMarkup{linkLabel: linkLabel, headers: slices.Clone(b.Headers), rows: make([][]string, len(b.Rows))}
		for i, row := range b.Rows {
			table.rows[i] = slices.Clone(row)
		}
		table.node = Table(
			Thead(Tr(Map(b.Headers, func(h string) ui.Node {
				return Th(Attr("scope", "col"), inlineSpans(tr, domain.ParseInline(h)))
			}))),
			Tbody(Map(b.Rows, func(row []string) ui.Node {
				return Tr(Map(row, func(cell string) ui.Node { return Td(inlineSpans(tr, domain.ParseInline(cell))) }))
			})),
		)
		cache.Set(table)
	}
	return Figure(ClassStr("md-table"),
		Div(ClassStr("block-head"),
			Span(ClassStr("block-label"), Icon("apps"), Span(summary)),
			IconButton(copyIcon, copyLabel, func() {
				if p.OnCopy(b.Raw) {
					flash()
				}
			}, ClassStr(ClassNames("icon-btn icon-btn-sm", When(copied, "is-success")))),
		),
		Div(ClassStr("table-scroll"), TabIndex(0), Role("region"), AriaLabel(summary),
			table.node),
	)
}

type codeBlockProps struct {
	Lang   string
	Code   string
	OnCopy CopyFunc
}

// CodeBlock renders a fenced code block with a copy control and feedback.
func CodeBlock(p codeBlockProps) ui.Node {
	tr := UseTr()
	copied, flash := useFlash(1600 * time.Millisecond)
	plain := p.Lang == "" || p.Lang == "text" || p.Lang == "plain"
	label := strings.ToUpper(p.Lang)
	if plain {
		label = tr.T("md.plainText")
	}
	copyLabel, copyIcon := tr.T("md.copyCode"), "copy"
	if copied {
		copyLabel, copyIcon = tr.T("chat.copied"), "check"
	}
	return Figure(ClassStr(ClassNames("code-block", When(plain, "is-plain"))),
		Div(ClassStr("block-head"),
			Span(ClassStr("block-label"), Icon("code"), Span(label)),
			Button(ClassStr(ClassNames("btn btn-sm btn-ghost", When(copied, "is-success"))), Type("button"), OnClick(func() {
				if p.OnCopy(p.Code) {
					flash()
				}
			}), Icon(copyIcon), Span(copyLabel)),
		),
		Pre(TabIndex(0), AriaLabel(tr.T("md.codeRegion", Args{"lang": label})), Code(p.Code)),
	)
}

type appletProps struct {
	Lang   string
	Raw    string
	Config string
	OnCopy CopyFunc
}

// buildTailLines is how many of the newest code lines the building card shows.
const buildTailLines = 18

type buildLine struct {
	N    int
	Text string
}

// AppletBuilding is an applet whose code is still streaming in: the newest
// lines flow up under a blur, with a spinner and what is being built. It owns
// no handlers; when the fence closes it is replaced by AppletCard.
func AppletBuilding(p appletProps) ui.Node {
	tr := UseTr()
	count := strings.Count(p.Raw, "\n") + 1
	rows := make([]buildLine, min(count, buildTailLines))
	end := len(p.Raw)
	for i := len(rows) - 1; i >= 0; i-- {
		start := strings.LastIndexByte(p.Raw[:end], '\n') + 1
		rows[i] = buildLine{N: count - len(rows) + i, Text: p.Raw[start:end]}
		end = start - 1
	}
	title, icon, doing := tr.T("md.applet"), "apps", tr.T("md.building")
	if p.Lang == "chart" {
		title, icon, doing = tr.T("md.chart"), "gauge", tr.T("md.buildingChart")
	}
	return Figure(ClassStr("applet is-building"), AriaBusy(true),
		Div(ClassStr("block-head"),
			Span(ClassStr("block-label"), Icon(icon), Span(title)),
			Span(ClassStr("build-count"), tr.T("md.buildLines", Args{"count": count})),
		),
		Div(ClassStr("applet-build"),
			Pre(ClassStr("applet-build-code"), AriaHidden(true),
				MapKeyed(rows, func(l buildLine) any { return l.N }, func(l buildLine) ui.Node {
					return Span(ClassStr("build-line"), l.Text)
				}),
			),
			Div(ClassStr("applet-build-veil"), Role("status"),
				Span(ClassStr("build-spinner"), AriaHidden(true)),
				Strong(ClassStr("build-title"), doing),
				Span(ClassStr("build-sub"), tr.T("md.buildingSub")),
			),
		),
	)
}

// AppletCard embeds a sandboxed applet or chart in the reply at its own
// height (it never scrolls or clips inside), under a slim toolbar: Preview /
// Code, Run / Stop, Reload, Full screen and Copy.
//
// Stop unmounts the iframe, so the app's timers, audio and animation frames
// stop with it; Reload remounts a fresh one. Each body is keyed inside its own
// container so swapping them never moves the toolbar.
func AppletCard(p appletProps) ui.Node {
	tr := UseTr()
	id := "applet-" + ui.UseId()
	mode := ui.UseState("preview")
	rev := ui.UseState(0)
	running := ui.UseState(true)
	title := tr.T("md.applet")
	icon := "apps"
	if p.Lang == "chart" {
		title, icon = tr.T("md.chart"), "gauge"
	}
	tab := func(id, icon, key string) ui.Node {
		on := mode.Get() == id
		return Button(ClassStr(ClassNames("seg-btn", When(on, "is-active"))), Type("button"), AriaPressed(on),
			OnClick(func() { mode.Set(id) }), Icon(icon), Span(tr.T(key)))
	}
	run := func() {
		running.Set(true)
		mode.Set("preview")
		rev.Set(rev.Get() + 1)
	}
	toggle := func() {
		if running.Get() {
			running.Set(false)
			return
		}
		run()
	}
	runIcon, runLabel := "stop", tr.T("md.stop")
	if !running.Get() {
		runIcon, runLabel = "play", tr.T("md.run")
	}
	srcdoc := ui.UseMemo(func() string { return domain.BuildAppletSrcDocWithConfig(p.Raw, p.Lang, p.Config) }, p.Raw, p.Lang, p.Config)
	var body ui.Node
	switch {
	case mode.Get() == "code":
		body = WithKey(Pre(TabIndex(0), Code(p.Raw)), "code")
	case !running.Get():
		body = WithKey(ui.CreateElement(appletStopped, appletStoppedProps{Title: title, Icon: icon, OnRun: run}), "stopped")
	default:
		body = WithKey(Iframe(ClassStr("applet-frame"), Attr("sandbox", "allow-scripts"),
			Attr("srcdoc", srcdoc), Attr("title", title),
			Attr("loading", "lazy"), Data("rev", strconv.Itoa(rev.Get()))), "run-"+strconv.Itoa(rev.Get()))
	}
	return Figure(ID(id), ClassStr(ClassNames("applet", When(!running.Get(), "is-stopped"))),
		Div(ClassStr("block-head"),
			Span(ClassStr("block-label"), Icon(icon), Span(title)),
			Div(ClassStr("segmented segmented-sm"), Role("group"), AriaLabel(tr.T("md.viewMode")),
				tab("preview", "eye", "md.preview"), tab("code", "code", "md.code")),
			IconButton(runIcon, runLabel, toggle, ClassStr("icon-btn icon-btn-sm applet-run"), AriaPressed(!running.Get())),
			IconButton("refresh", tr.T("md.reload"), run, ClassStr("icon-btn icon-btn-sm applet-reload")),
			IconButton("maximize", tr.T("md.fullscreen"), func() { domToggleFullscreen(id) }, ClassStr("icon-btn icon-btn-sm applet-full")),
			IconButton("copy", tr.T("md.copyCode"), func() { p.OnCopy(p.Raw) }, ClassStr("icon-btn icon-btn-sm")),
		),
		Div(ClassStr("applet-body"), body),
	)
}

type appletStoppedProps struct {
	Title string
	Icon  string
	OnRun func()
}

// appletStopped stands in for a stopped applet until it is run again.
func appletStopped(p appletStoppedProps) ui.Node {
	tr := UseTr()
	return Div(ClassStr("applet-stopped"), Role("status"),
		Span(ClassStr("applet-stopped-icon"), AriaHidden(true), Icon(p.Icon)),
		Strong(tr.T("md.stopped")),
		Span(ClassStr("applet-stopped-sub"), tr.T("md.stoppedSub")),
		Button(ClassStr("btn btn-primary pressable applet-rerun"), Type("button"), OnClick(p.OnRun), Icon("play"), Span(tr.T("md.run"))),
	)
}

type presetProps struct {
	Name   string
	Config string
	Load   func(name string, done func(string, error))
	OnCopy CopyFunc
}

// presetHTML caches fetched presets; loader callbacks arrive on goroutines.
var presetHTML onceCache

// PresetAppletCard lazily fetches a prebuilt applet. Its fetch is guarded by
// a ref so it runs once per preset name even when mounted dynamically inside a
// keyed list, and discards late results if the card unmounts before arrival.
func PresetAppletCard(p presetProps) ui.Node {
	tr := UseTr()
	cached := presetHTML.get(p.Name)
	html := ui.UseState(cached)
	failed := ui.UseState("")
	loadedName := ui.UseRef(When(cached != "", p.Name))
	alive := ui.UseRef[*atomic.Bool](nil)
	if alive.Get() == nil {
		flag := &atomic.Bool{}
		flag.Store(true)
		alive.Set(flag)
	}
	ui.UseEffect(func() func() {
		flag := alive.Get()
		flag.Store(true)
		return func() { flag.Store(false) }
	}, true)
	if p.Name != "" && p.Load != nil && html.Get() == "" && cached == "" && loadedName.Get() != p.Name {
		loadedName.Set(p.Name)
		name := p.Name
		flag := alive.Get()
		presetHTML.load(name, p.Load, func(h string, err error) {
			if !flag.Load() {
				return
			}
			if err != nil {
				loadedName.Set("")
				failed.Set(err.Error())
				return
			}
			html.Set(h)
		})
	}
	cur := html.Get()
	if cur == "" {
		cur = cached
	}
	var content ui.Node
	switch {
	case failed.Get() != "":
		content = Div(ClassStr("banner banner-error"), Role("alert"), Icon("alert", "banner-icon"),
			P(ClassStr("banner-text"), tr.T("md.presetError", Args{"name": p.Name, "error": failed.Get()})))
	case cur == "":
		content = Div(ClassStr("applet-loading"), Role("status"), Icon("spinner", "spin"),
			Span(tr.T("md.presetLoading", Args{"name": p.Name})))
	default:
		content = WithKey(ui.CreateElement(AppletCard, appletProps{Lang: "applet", Raw: cur, Config: p.Config, OnCopy: p.OnCopy}), "loaded-"+p.Name)
	}
	return Div(ClassStr("preset-applet"), content)
}
