package view

import (
	"fmt"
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

type mdBlock struct {
	Index int
	Block domain.MarkdownBlock
}

// RenderMarkdown renders pre-parsed blocks. It creates no handlers itself
// (it runs inside MessageItem); every interactive block is a keyed component.
func RenderMarkdown(tr Loc, blocks []domain.MarkdownBlock, raw string, onCopy CopyFunc, loadPreset func(string, func(string, error))) ui.Node {
	if len(blocks) == 0 {
		return Div(ClassStr("md"), P(raw))
	}
	rows := make([]mdBlock, 0, len(blocks))
	for i, b := range blocks {
		rows = append(rows, mdBlock{Index: i, Block: b})
	}
	return Div(ClassStr("md"), MapKeyed(rows, func(r mdBlock) any { return fmt.Sprintf("%d-%d", r.Index, r.Block.Kind) }, func(r mdBlock) ui.Node {
		b := r.Block
		switch b.Kind {
		case domain.BlockHeading:
			// Message headings sit under the per-message h3, so start at h4.
			spans := inlineSpans(tr, b.Spans)
			return Switch(b.Level,
				Case(1, H4(ClassStr("md-h1"), spans)),
				Case(2, H5(ClassStr("md-h2"), spans)),
				Default(H6(ClassStr("md-h3"), spans)),
			)
		case domain.BlockParagraph:
			return P(inlineSpans(tr, b.Spans))
		case domain.BlockQuote:
			return Blockquote(inlineSpans(tr, b.Spans))
		case domain.BlockHR:
			return Hr()
		case domain.BlockList:
			items := Map(b.Items, func(it []domain.InlineSpan) ui.Node { return Li(inlineSpans(tr, it)) })
			return IfElse(b.Ordered, Ol(items), Ul(items))
		case domain.BlockTable:
			return ui.CreateElement(MarkdownTable, mdTableProps{Block: b, OnCopy: onCopy})
		case domain.BlockCode:
			return ui.CreateElement(CodeBlock, codeBlockProps{Lang: b.Lang, Code: b.Raw, OnCopy: onCopy})
		case domain.BlockApplet:
			return ui.CreateElement(AppletCard, appletProps{Lang: b.Lang, Raw: b.Raw, OnCopy: onCopy})
		case domain.BlockAppletPreset:
			return ui.CreateElement(PresetAppletCard, presetProps{Name: b.PresetName, Load: loadPreset, OnCopy: onCopy})
		}
		return nil
	}))
}

type mdTableProps struct {
	Block  domain.MarkdownBlock
	OnCopy CopyFunc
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
			Table(
				Thead(Tr(Map(b.Headers, func(h string) ui.Node {
					return Th(Attr("scope", "col"), inlineSpans(tr, domain.ParseInline(h)))
				}))),
				Tbody(Map(b.Rows, func(row []string) ui.Node {
					return Tr(Map(row, func(cell string) ui.Node { return Td(inlineSpans(tr, domain.ParseInline(cell))) }))
				})),
			)),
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
	OnCopy CopyFunc
}

// AppletCard previews sandboxed applets and charts.
func AppletCard(p appletProps) ui.Node {
	tr := UseTr()
	mode := ui.UseState("preview")
	rev := ui.UseState(0)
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
	return Figure(ClassStr("applet"),
		Div(ClassStr("block-head"),
			Span(ClassStr("block-label"), Icon(icon), Span(title)),
			Div(ClassStr("segmented segmented-sm"), Role("group"), AriaLabel(tr.T("md.viewMode")),
				tab("preview", "eye", "md.preview"), tab("code", "code", "md.code")),
			IconButton("refresh", tr.T("md.reload"), func() { rev.Set(rev.Get() + 1) }, ClassStr("icon-btn icon-btn-sm")),
			IconButton("copy", tr.T("md.copyCode"), func() { p.OnCopy(p.Raw) }, ClassStr("icon-btn icon-btn-sm")),
		),
		IfElse(mode.Get() == "code",
			Pre(TabIndex(0), Code(p.Raw)),
			Iframe(ClassStr("applet-frame"), Attr("sandbox", "allow-scripts"),
				Attr("srcdoc", domain.BuildAppletSrcDoc(p.Raw, p.Lang)), Attr("title", title),
				Attr("loading", "lazy"), Data("rev", fmt.Sprint(rev.Get()))),
		),
	)
}

type presetProps struct {
	Name   string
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
	if p.Name != "" && p.Load != nil && html.Get() == "" && presetHTML.get(p.Name) == "" && loadedName.Get() != p.Name {
		loadedName.Set(p.Name)
		name := p.Name
		flag := alive.Get()
		p.Load(name, func(h string, err error) {
			if err == nil {
				presetHTML.set(name, h)
			}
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
		cur = presetHTML.get(p.Name)
	}
	return Div(ClassStr("preset-applet"), Cond(
		Match(failed.Get() != "", Div(ClassStr("banner banner-error"), Role("alert"), Icon("alert", "banner-icon"),
			P(ClassStr("banner-text"), tr.T("md.presetError", Args{"name": p.Name, "error": failed.Get()})))),
		Match(cur == "", Div(ClassStr("applet-loading"), Role("status"), Icon("spinner", "spin"),
			Span(tr.T("md.presetLoading", Args{"name": p.Name})))),
		// Keyed so the switch from loading to loaded mounts the sandboxed iframe cleanly.
		Otherwise(WithKey(ui.CreateElement(AppletCard, appletProps{Lang: "applet", Raw: cur, OnCopy: p.OnCopy}), "loaded-"+p.Name)),
	))
}
