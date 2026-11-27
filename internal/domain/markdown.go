package domain

import (
	"encoding/json"
	"fmt"
	"html"
	"strings"
)

type BlockKind int

const (
	BlockParagraph BlockKind = iota
	BlockHeading
	BlockCode
	BlockTable
	BlockList
	BlockQuote
	BlockHR
	BlockApplet
	BlockAppletPreset
)

type InlineKind int

const (
	InlineText InlineKind = iota
	InlineBold
	InlineItalic
	InlineCode
	InlineStrike
	InlineLink
)

type InlineSpan struct {
	Kind InlineKind
	Text string
	Href string
}

type MarkdownBlock struct {
	Kind       BlockKind
	Level      int
	Lang       string
	Raw        string
	Spans      []InlineSpan
	Ordered    bool
	Items      [][]InlineSpan
	Headers    []string
	Rows       [][]string
	PresetName string
	PresetArgs string
}

// ParseMarkdown converts Markdown text into structured blocks supporting
// headings, GFM pipe tables, fenced code blocks (including ```applet, ```app,
// ```chart, ```applet-preset), lists, blockquotes, horizontal rules, and inline styles.
func ParseMarkdown(src string) []MarkdownBlock {
	src = strings.ReplaceAll(src, "\r\n", "\n")
	lines := strings.Split(src, "\n")
	var blocks []MarkdownBlock
	i := 0
	for i < len(lines) {
		line := lines[i]
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			i++
			continue
		}

		if strings.HasPrefix(trimmed, "```") {
			lang := strings.ToLower(strings.TrimSpace(strings.TrimPrefix(trimmed, "```")))
			i++
			var codeLines []string
			for i < len(lines) && !strings.HasPrefix(strings.TrimSpace(lines[i]), "```") {
				codeLines = append(codeLines, lines[i])
				i++
			}
			if i < len(lines) {
				i++
			}
			raw := strings.Join(codeLines, "\n")
			switch lang {
			case "applet", "app", "chart", "html-applet":
				blocks = append(blocks, MarkdownBlock{Kind: BlockApplet, Lang: lang, Raw: raw})
			case "applet-preset":
				presetName, presetArgs := parseAppletPresetBlock(raw)
				blocks = append(blocks, MarkdownBlock{
					Kind:       BlockAppletPreset,
					Lang:       lang,
					Raw:        raw,
					PresetName: presetName,
					PresetArgs: presetArgs,
				})
			default:
				blocks = append(blocks, MarkdownBlock{Kind: BlockCode, Lang: lang, Raw: raw})
			}
			continue
		}

		if isHorizontalRule(trimmed) {
			blocks = append(blocks, MarkdownBlock{Kind: BlockHR})
			i++
			continue
		}

		if level, text, ok := parseHeading(trimmed); ok {
			blocks = append(blocks, MarkdownBlock{
				Kind:  BlockHeading,
				Level: level,
				Raw:   text,
				Spans: ParseInline(text),
			})
			i++
			continue
		}

		if i+1 < len(lines) && strings.Contains(line, "|") && isTableSeparator(lines[i+1]) {
			headers := splitTableRow(line)
			i += 2
			var rows [][]string
			rawLines := []string{"| " + strings.Join(headers, " | ") + " |"}
			sep := make([]string, len(headers))
			for idx := range sep {
				sep[idx] = "---"
			}
			rawLines = append(rawLines, "| "+strings.Join(sep, " | ")+" |")
			for i < len(lines) && strings.Contains(lines[i], "|") && strings.TrimSpace(lines[i]) != "" {
				row := splitTableRow(lines[i])
				for len(row) < len(headers) {
					row = append(row, "")
				}
				if len(row) > len(headers) {
					row = row[:len(headers)]
				}
				rows = append(rows, row)
				rawLines = append(rawLines, "| "+strings.Join(row, " | ")+" |")
				i++
			}
			blocks = append(blocks, MarkdownBlock{
				Kind:    BlockTable,
				Headers: headers,
				Rows:    rows,
				Raw:     strings.Join(rawLines, "\n"),
			})
			continue
		}

		if strings.HasPrefix(trimmed, ">") {
			var qLines []string
			for i < len(lines) && strings.HasPrefix(strings.TrimSpace(lines[i]), ">") {
				q := strings.TrimPrefix(strings.TrimSpace(lines[i]), ">")
				qLines = append(qLines, strings.TrimSpace(q))
				i++
			}
			raw := strings.Join(qLines, " ")
			blocks = append(blocks, MarkdownBlock{
				Kind:  BlockQuote,
				Raw:   raw,
				Spans: ParseInline(raw),
			})
			continue
		}

		if ordered, itemText, ok := parseListItem(trimmed); ok {
			items := [][]InlineSpan{ParseInline(itemText)}
			i++
			for i < len(lines) {
				nextTrim := strings.TrimSpace(lines[i])
				if nextTrim == "" {
					break
				}
				nextOrd, nextText, nextOk := parseListItem(nextTrim)
				if !nextOk || nextOrd != ordered {
					break
				}
				items = append(items, ParseInline(nextText))
				i++
			}
			blocks = append(blocks, MarkdownBlock{
				Kind:    BlockList,
				Ordered: ordered,
				Items:   items,
			})
			continue
		}

		var pLines []string
		for i < len(lines) {
			cur := lines[i]
			t := strings.TrimSpace(cur)
			if t == "" || strings.HasPrefix(t, "```") || isHorizontalRule(t) || strings.HasPrefix(t, ">") {
				break
			}
			if _, _, ok := parseHeading(t); ok {
				break
			}
			if _, _, ok := parseListItem(t); ok {
				break
			}
			if i+1 < len(lines) && strings.Contains(cur, "|") && isTableSeparator(lines[i+1]) {
				break
			}
			pLines = append(pLines, cur)
			i++
		}
		raw := strings.Join(pLines, "\n")
		blocks = append(blocks, MarkdownBlock{
			Kind:  BlockParagraph,
			Raw:   raw,
			Spans: ParseInline(raw),
		})
	}
	return blocks
}

func parseAppletPresetBlock(raw string) (string, string) {
	trimmed := strings.TrimSpace(raw)
	if strings.HasPrefix(trimmed, "{") {
		var m map[string]any
		if err := json.Unmarshal([]byte(trimmed), &m); err == nil {
			if name, ok := m["preset"].(string); ok && name != "" {
				return strings.TrimSpace(name), trimmed
			}
			if name, ok := m["name"].(string); ok && name != "" {
				return strings.TrimSpace(name), trimmed
			}
		}
	}
	return strings.TrimSpace(strings.Split(trimmed, "\n")[0]), trimmed
}

func isHorizontalRule(s string) bool {
	var ch byte
	count := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == ' ' {
			continue
		}
		if count == 0 {
			if c != '-' && c != '*' && c != '_' {
				return false
			}
			ch = c
		} else if c != ch {
			return false
		}
		count++
	}
	return count >= 3
}

func parseHeading(s string) (int, string, bool) {
	n := 0
	for n < len(s) && n < 6 && s[n] == '#' {
		n++
	}
	if n == 0 || n >= len(s) || s[n] != ' ' {
		return 0, "", false
	}
	return n, strings.TrimSpace(s[n+1:]), true
}

func isTableSeparator(line string) bool {
	t := strings.TrimSpace(line)
	if !strings.Contains(t, "|") || !strings.Contains(t, "-") {
		return false
	}
	for _, r := range t {
		if r != '|' && r != '-' && r != ':' && r != ' ' && r != '\t' {
			return false
		}
	}
	return true
}

func splitTableRow(line string) []string {
	t := strings.TrimSpace(line)
	t = strings.TrimPrefix(t, "|")
	t = strings.TrimSuffix(t, "|")
	parts := strings.Split(t, "|")
	for i := range parts {
		parts[i] = strings.TrimSpace(parts[i])
	}
	return parts
}

func parseListItem(s string) (bool, string, bool) {
	if len(s) >= 2 && (s[0] == '-' || s[0] == '*' || s[0] == '+') && s[1] == ' ' {
		return false, strings.TrimSpace(s[2:]), true
	}
	dot := strings.IndexByte(s, '.')
	if dot > 0 && dot <= 3 && dot+1 < len(s) && s[dot+1] == ' ' {
		for i := 0; i < dot; i++ {
			if s[i] < '0' || s[i] > '9' {
				return false, "", false
			}
		}
		return true, strings.TrimSpace(s[dot+2:]), true
	}
	return false, "", false
}

// ParseInline parses inline code, bold, italic, strikethrough, and safe http(s) links.
func ParseInline(text string) []InlineSpan {
	if text == "" {
		return nil
	}
	// Fast path: plain text without any inline syntax delimiters needs zero scanning or copying.
	if !strings.ContainsAny(text, "`*~[") {
		return []InlineSpan{{Kind: InlineText, Text: text}}
	}
	var spans []InlineSpan
	plainStart := 0
	flush := func(end int) {
		if end > plainStart {
			spans = append(spans, InlineSpan{Kind: InlineText, Text: text[plainStart:end]})
		}
	}
	n := len(text)
	for i := 0; i < n; {
		if text[i] == '`' {
			end := strings.IndexByte(text[i+1:], '`')
			if end >= 0 {
				flush(i)
				spans = append(spans, InlineSpan{Kind: InlineCode, Text: text[i+1 : i+1+end]})
				i += end + 2
				plainStart = i
				continue
			}
		}
		if i+1 < n && text[i] == '*' && text[i+1] == '*' {
			end := strings.Index(text[i+2:], "**")
			if end > 0 {
				flush(i)
				spans = append(spans, InlineSpan{Kind: InlineBold, Text: text[i+2 : i+2+end]})
				i += end + 4
				plainStart = i
				continue
			}
		}
		if i+1 < n && text[i] == '~' && text[i+1] == '~' {
			end := strings.Index(text[i+2:], "~~")
			if end > 0 {
				flush(i)
				spans = append(spans, InlineSpan{Kind: InlineStrike, Text: text[i+2 : i+2+end]})
				i += end + 4
				plainStart = i
				continue
			}
		}
		if text[i] == '*' && (i+1 < n && text[i+1] != ' ' && text[i+1] != '*') {
			end := strings.IndexByte(text[i+1:], '*')
			if end > 0 {
				flush(i)
				spans = append(spans, InlineSpan{Kind: InlineItalic, Text: text[i+1 : i+1+end]})
				i += end + 2
				plainStart = i
				continue
			}
		}
		if text[i] == '[' {
			closeBracket := strings.IndexByte(text[i+1:], ']')
			if closeBracket > 0 && i+1+closeBracket+1 < n && text[i+1+closeBracket+1] == '(' {
				urlStart := i + 1 + closeBracket + 2
				closeParen := strings.IndexByte(text[urlStart:], ')')
				if closeParen > 0 {
					label := text[i+1 : i+1+closeBracket]
					href := strings.TrimSpace(text[urlStart : urlStart+closeParen])
					if strings.HasPrefix(href, "http://") || strings.HasPrefix(href, "https://") {
						flush(i)
						spans = append(spans, InlineSpan{Kind: InlineLink, Text: label, Href: href})
						i = urlStart + closeParen + 1
						plainStart = i
						continue
					}
				}
			}
		}
		i++
	}
	flush(n)
	return spans
}

// BuildAppletSrcDoc wraps an inline ```applet or ```chart snippet into a clean dark-themed
// sandboxed HTML document for rendering inside <iframe sandbox="allow-scripts">.
func BuildAppletSrcDoc(raw, lang string) string {
	trimmed := strings.TrimSpace(raw)
	if lang == "chart" && strings.HasPrefix(trimmed, "{") {
		return buildPureSVGChartDoc(trimmed)
	}
	lower := strings.ToLower(trimmed)
	if strings.Contains(lower, "<html") || strings.Contains(lower, "<!doctype") {
		return trimmed
	}
	return fmt.Sprintf(`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  :root{color-scheme:dark;--bg:#0b1726;--card:#102337;--text:#e9f5fb;--muted:#93b0c0;--mint:#8ce8c2;--aqua:#a3e8df;--line:rgba(163,232,223,.18)}
  *{box-sizing:border-box}
  body{margin:0;padding:14px;background:var(--bg);color:var(--text);font:13.5px/1.5 "Segoe UI",system-ui,sans-serif}
  button{background:rgba(163,232,223,.14);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer}
  button:hover{background:rgba(163,232,223,.26)}
  input,select{background:#08131f;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 9px}
</style>
</head>
<body>%s</body>
</html>`, trimmed)
}

type chartSpec struct {
	Type  string `json:"type"`
	Title string `json:"title"`
	Data  struct {
		Labels   []string `json:"labels"`
		Datasets []struct {
			Label string    `json:"label"`
			Data  []float64 `json:"data"`
		} `json:"datasets"`
	} `json:"data"`
}

func buildPureSVGChartDoc(rawJSON string) string {
	var spec chartSpec
	if err := json.Unmarshal([]byte(rawJSON), &spec); err != nil || len(spec.Data.Datasets) == 0 {
		return fmt.Sprintf(`<!doctype html><html><body style="margin:0;padding:14px;background:#0b1726;color:#d6edf6;font:12.5px monospace"><pre>%s</pre></body></html>`, html.EscapeString(rawJSON))
	}
	ds := spec.Data.Datasets[0]
	maxVal := 1.0
	for _, v := range ds.Data {
		if v > maxVal {
			maxVal = v
		}
	}
	var bars strings.Builder
	w, h := 560, 220
	padL, padB, padT := 42, 34, 24
	plotW := w - padL - 20
	plotH := h - padB - padT
	n := len(ds.Data)
	if n == 0 {
		n = 1
	}
	step := float64(plotW) / float64(n)
	barW := step * 0.62
	palette := []string{"#8ce8c2", "#a3e8df", "#98cbed", "#b8a6ff", "#6bd5e1", "#7de0b8"}
	for idx, v := range ds.Data {
		bh := (v / maxVal) * float64(plotH)
		if bh < 2 {
			bh = 2
		}
		x := float64(padL) + float64(idx)*step + (step-barW)/2
		y := float64(padT+plotH) - bh
		color := palette[idx%len(palette)]
		label := fmt.Sprintf("#%d", idx+1)
		if idx < len(spec.Data.Labels) {
			label = spec.Data.Labels[idx]
		}
		fmt.Fprintf(&bars, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="5" fill="%s" opacity="0.9"/>`, x, y, barW, bh, color)
		fmt.Fprintf(&bars, `<text x="%.1f" y="%.1f" text-anchor="middle" fill="#dcf6ff" font-size="11">%.4g</text>`, x+barW/2, y-5, v)
		fmt.Fprintf(&bars, `<text x="%.1f" y="%d" text-anchor="middle" fill="#95b5c6" font-size="11">%s</text>`, x+barW/2, h-10, html.EscapeString(label))
	}
	title := spec.Title
	if title == "" {
		title = ds.Label
	}
	return fmt.Sprintf(`<!doctype html>
<html><head><meta charset="utf-8"><style>body{margin:0;padding:12px;background:#0b1726;color:#e9f5fb;font:13px "Segoe UI",system-ui,sans-serif}h3{margin:0 0 8px;font-size:13.5px;color:#dff8f4}svg{width:100%%;height:auto;display:block}</style></head>
<body><h3>%s</h3><svg viewBox="0 0 %d %d"><line x1="%d" y1="%d" x2="%d" y2="%d" stroke="rgba(163,232,223,.25)"/>%s</svg></body></html>`,
		html.EscapeString(title), w, h, padL, padT+plotH, w-16, padT+plotH, bars.String())
}
