//go:build js && wasm

package main

import (
	"fmt"
	"net/http"
	"strings"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

func renderInlineSpans(spans []domain.InlineSpan) []ui.Node {
	nodes := make([]ui.Node, 0, len(spans))
	for _, s := range spans {
		switch s.Kind {
		case domain.InlineBold:
			nodes = append(nodes, Strong(s.Text))
		case domain.InlineItalic:
			nodes = append(nodes, Em(s.Text))
		case domain.InlineStrike:
			nodes = append(nodes, Del(s.Text))
		case domain.InlineCode:
			nodes = append(nodes, Code(ClassStr("inline-code"), s.Text))
		case domain.InlineLink:
			nodes = append(nodes, A(Href(s.Href), Target("_blank"), Rel("noopener noreferrer"), s.Text))
		default:
			nodes = append(nodes, Span(s.Text))
		}
	}
	return nodes
}

type appletCardProps struct {
	Lang string
	Raw  string
}

func AppletCard(p appletCardProps) ui.Node {
	mode := ui.UseState("preview") // "preview" | "code"
	rev := ui.UseState(0)
	copied := ui.UseState(false)

	srcDoc := domain.BuildAppletSrcDoc(p.Raw, p.Lang)
	title := "Interactive Applet"
	if p.Lang == "chart" {
		title = "Interactive Chart"
	}
	var body ui.Node
	if mode.Get() == "code" {
		body = Pre(ClassStr("code-pre"), Code(p.Raw))
	} else {
		body = Iframe(
			ClassStr("applet-frame"),
			Attr("sandbox", "allow-scripts"),
			Attr("srcdoc", srcDoc),
			Attr("title", title),
			Attr("data-rev", fmt.Sprintf("%d", rev.Get())),
		)
	}
	copyLabel := "Copy"
	if copied.Get() {
		copyLabel = "Copied"
	}
	return Div(
		ClassStr("applet-card"),
		Div(
			ClassStr("applet-head"),
			Span(ClassStr("applet-title"), title+" · "+p.Lang),
			Div(
				ClassStr("row"),
				Button(ClassStr(miniTabCls(mode.Get() == "preview")), OnClick(func() { mode.Set("preview") }), "Preview"),
				Button(ClassStr(miniTabCls(mode.Get() == "code")), OnClick(func() { mode.Set("code") }), "Code"),
				Button(ClassStr("mini-btn"), OnClick(func() { rev.Set(rev.Get() + 1) }), "Reload"),
				Button(ClassStr("mini-btn"), OnClick(func() { copyToClipboard(p.Raw); copied.Set(true) }), copyLabel),
			),
		),
		body,
	)
}

type presetAppletProps struct {
	PresetName string
	Raw        string
}

func PresetAppletCard(p presetAppletProps) ui.Node {
	htmlSrc := ui.UseState("")
	errTxt := ui.UseState("")
	ui.UseEffect(func() func() {
		if p.PresetName == "" {
			return nil
		}
		go func() {
			var res struct {
				HTML string `json:"html"`
			}
			if err := httpJSON(http.MethodGet, "/api/applets/preset/"+p.PresetName, nil, &res); err != nil {
				errTxt.Set(err.Error())
				return
			}
			htmlSrc.Set(res.HTML)
		}()
		return nil
	}, p.PresetName)

	if errTxt.Get() != "" {
		return Div(ClassStr("error-banner"), "Applet preset error: "+errTxt.Get())
	}
	if htmlSrc.Get() == "" {
		return Div(ClassStr("applet-loading"), "Loading applet preset: "+p.PresetName+"…")
	}
	return ui.CreateElement(AppletCard, appletCardProps{Lang: "applet", Raw: htmlSrc.Get()})
}

func miniTabCls(active bool) string {
	if active {
		return "mini-btn active"
	}
	return "mini-btn"
}

var markdownParseCache = map[string][]domain.MarkdownBlock{}

func parseMarkdownCached(src string) []domain.MarkdownBlock {
	if blocks, ok := markdownParseCache[src]; ok {
		return blocks
	}
	if len(markdownParseCache) >= 256 {
		clear(markdownParseCache)
	}
	blocks := domain.ParseMarkdown(src)
	markdownParseCache[src] = blocks
	return blocks
}

func renderMarkdownBlocks(src string) ui.Node {
	blocks := parseMarkdownCached(src)
	if len(blocks) == 0 {
		return Div(ClassStr("md-body"), P(src))
	}
	nodes := make([]ui.Node, 0, len(blocks))
	for _, b := range blocks {
		switch b.Kind {
		case domain.BlockHeading:
			spans := renderInlineSpans(b.Spans)
			switch b.Level {
			case 1:
				nodes = append(nodes, H1(spans))
			case 2:
				nodes = append(nodes, H2(spans))
			case 3:
				nodes = append(nodes, H3(spans))
			default:
				nodes = append(nodes, H4(spans))
			}
		case domain.BlockParagraph:
			nodes = append(nodes, P(renderInlineSpans(b.Spans)))
		case domain.BlockQuote:
			nodes = append(nodes, Blockquote(renderInlineSpans(b.Spans)))
		case domain.BlockHR:
			nodes = append(nodes, Hr())
		case domain.BlockList:
			lis := make([]ui.Node, 0, len(b.Items))
			for _, it := range b.Items {
				lis = append(lis, Li(renderInlineSpans(it)))
			}
			if b.Ordered {
				nodes = append(nodes, Ol(lis))
			} else {
				nodes = append(nodes, Ul(lis))
			}
		case domain.BlockTable:
			ths := make([]ui.Node, 0, len(b.Headers))
			for _, h := range b.Headers {
				ths = append(ths, Th(renderInlineSpans(domain.ParseInline(h))))
			}
			trs := make([]ui.Node, 0, len(b.Rows))
			for _, row := range b.Rows {
				tds := make([]ui.Node, 0, len(row))
				for _, cell := range row {
					tds = append(tds, Td(renderInlineSpans(domain.ParseInline(cell))))
				}
				trs = append(trs, Tr(tds))
			}
			rawTable := b.Raw
			nodes = append(nodes, Div(
				ClassStr("md-table-wrap"),
				Div(
					ClassStr("md-table-head"),
					Span(fmt.Sprintf("Table · %d cols × %d rows", len(b.Headers), len(b.Rows))),
					Button(ClassStr("mini-btn"), OnClick(func() { copyToClipboard(rawTable) }), "Copy"),
				),
				Div(
					ClassStr("md-table-scroll"),
					Table(
						Thead(Tr(ths)),
						Tbody(trs),
					),
				),
			))
		case domain.BlockCode:
			rawCode := b.Raw
			lang := b.Lang
			if lang == "" || lang == "text" || lang == "plain" {
				nodes = append(nodes, Div(
					ClassStr("plain-blob"),
					Title("Click to copy"),
					OnClick(func() { copyToClipboard(rawCode) }),
					Div(
						ClassStr("code-head"),
						Span("plain text · click to copy"),
						Button(ClassStr("mini-btn"), OnClick(func() { copyToClipboard(rawCode) }), "Copy"),
					),
					Pre(ClassStr("code-pre"), Code(rawCode)),
				))
			} else {
				nodes = append(nodes, Div(
					ClassStr("code-block"),
					Div(
						ClassStr("code-head"),
						Span(strings.ToUpper(lang)),
						Button(ClassStr("mini-btn"), OnClick(func() { copyToClipboard(rawCode) }), "Copy"),
					),
					Pre(ClassStr("code-pre"), Code(rawCode)),
				))
			}
		case domain.BlockApplet:
			nodes = append(nodes, ui.CreateElement(AppletCard, appletCardProps{Lang: b.Lang, Raw: b.Raw}))
		case domain.BlockAppletPreset:
			nodes = append(nodes, ui.CreateElement(PresetAppletCard, presetAppletProps{PresetName: b.PresetName, Raw: b.Raw}))
		}
	}
	return Div(ClassStr("md-body"), nodes)
}
