package view

import (
	"github.com/monstercameron/GoWebComponents/v8/html"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

// Icon glyph geometry follows the Lucide icon set (ISC licence): 24×24 grid,
// 2px round strokes, drawn with currentColor so icons inherit text colour,
// theme and state. Icons are decorative (aria-hidden); the owning control
// always carries its own accessible name.

type shape struct {
	tag   string
	attrs map[string]any
}

func p(d string) shape { return shape{"path", map[string]any{"d": d}} }
func c(cx, cy, r float64) shape {
	return shape{"circle", map[string]any{"cx": fmtF(cx), "cy": fmtF(cy), "r": fmtF(r)}}
}
func rect(x, y, w, h, rx float64) shape { return p(rectPath(x, y, w, h, rx)) }

var icons = map[string][]shape{
	"plus":     {p("M5 12h14"), p("M12 5v14")},
	"send":     {p("m5 12 7-7 7 7"), p("M12 19V5")},
	"stop":     {rect(6, 6, 12, 12, 2)},
	"mic":      {p("M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"), p("M19 10v2a7 7 0 0 1-14 0v-2"), p("M12 19v3")},
	"settings": {p("M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"), c(12, 12, 3)},
	"sidebar":  {rect(3, 3, 18, 18, 2), p("M9 3v18")},
	"globe":    {c(12, 12, 10), p("M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"), p("M2 12h20")},
	"gauge":    {p("m12 14 4-4"), p("M3.34 19a10 10 0 1 1 17.32 0")},
	"search":   {c(11, 11, 8), p("m21 21-4.3-4.3")},
	"more":     {c(12, 12, 1), c(19, 12, 1), c(5, 12, 1)},
	"pencil":   {p("M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .623.622l4.353-1.32a2 2 0 0 0 .83-.497z")},
	"archive":  {rect(2, 3, 20, 5, 1), p("M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8"), p("M10 12h4")},
	"undo":     {p("M9 14 4 9l5-5"), p("M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5 5.5 5.5 0 0 1-5.5 5.5H11")},
	"trash":    {p("M3 6h18"), p("M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"), p("M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2")},
	"up":       {p("m18 15-6-6-6 6")},
	"down":     {p("m6 9 6 6 6-6")},
	"back":     {p("m12 19-7-7 7-7"), p("M19 12H5")},
	"copy":     {rect(8, 8, 14, 14, 2), p("M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2")},
	"check":    {p("M20 6 9 17l-5-5")},
	"maximize": {p("M8 3H5a2 2 0 0 0-2 2v3"), p("M21 8V5a2 2 0 0 0-2-2h-3"), p("M3 16v3a2 2 0 0 0 2 2h3"), p("M16 21h3a2 2 0 0 0 2-2v-3")},
	"refresh":  {p("M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"), p("M21 3v5h-5")},
	"retry":    {p("M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"), p("M3 3v5h5")},
	"fork":     {c(12, 18, 3), c(6, 6, 3), c(18, 6, 3), p("M18 9v2c0 .6-.4 1-1 1H7c-.6 0-1-.4-1-1V9"), p("M12 12v3")},
	"volume":   {p("M11 4.702a.705.705 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.705.705 0 0 0 11 19.298z"), p("M16 9a5 5 0 0 1 0 6"), p("M19.364 18.364a9 9 0 0 0 0-12.728")},
	"close":    {p("M18 6 6 18"), p("m6 6 12 12")},
	"clip":     {p("m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48")},
	"sparkles": {p("M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"), p("M20 3v4"), p("M22 5h-4")},
	"alert":    {p("m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"), p("M12 9v4"), p("M12 17h.01")},
	"info":     {c(12, 12, 10), p("M12 16v-4"), p("M12 8h.01")},
	"sun":      {c(12, 12, 4), p("M12 2v2"), p("M12 20v2"), p("m4.93 4.93 1.41 1.41"), p("m17.66 17.66 1.41 1.41"), p("M2 12h2"), p("M20 12h2"), p("m6.34 17.66-1.41 1.41"), p("m19.07 4.93-1.41 1.41")},
	"moon":     {p("M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z")},
	"monitor":  {rect(2, 3, 20, 14, 2), p("M8 21h8"), p("M12 17v4")},
	"language": {p("m5 8 6 6"), p("m4 14 6-6 2-3"), p("M2 5h12"), p("M7 2h1"), p("m22 22-5-10-5 10"), p("M14 18h6")},
	"external": {p("M15 3h6v6"), p("M10 14 21 3"), p("M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6")},
	"tools":    {p("M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z")},
	"bulb":     {p("M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"), p("M9 18h6"), p("M10 22h4")},
	"power":    {p("M12 2v10"), p("M18.4 6.6a9 9 0 1 1-12.77.04")},
	"file":     {p("M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"), p("M14 2v4a2 2 0 0 0 2 2h4"), p("M16 13H8"), p("M16 17H8"), p("M10 9H8")},
	"image":    {rect(3, 3, 18, 18, 2), c(9, 9, 2), p("m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21")},
	"camera":   {p("M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"), c(12, 13, 3)},
	"cpu":      {rect(4, 4, 16, 16, 2), rect(9, 9, 6, 6, 1), p("M15 2v2"), p("M15 20v2"), p("M2 15h2"), p("M2 9h2"), p("M20 15h2"), p("M20 9h2"), p("M9 2v2"), p("M9 20v2")},
	"chat-new": {p("M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"), p("M12 7v6"), p("M9 10h6")},
	"radio":    {p("M4.9 19.1C1 15.2 1 8.8 4.9 4.9"), p("M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"), c(12, 12, 2), p("M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"), p("M19.1 4.9C23 8.8 23 15.1 19.1 19")},
	"folder":   {p("M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z")},
	"apps":     {rect(3, 3, 7, 7, 1), rect(14, 3, 7, 7, 1), rect(14, 14, 7, 7, 1), rect(3, 14, 7, 7, 1)},
	"plug":     {p("M12 22v-5"), p("M9 8V2"), p("M15 8V2"), p("M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z")},
	"dialog":   {p("M7.9 20A9 9 0 1 0 4 16.1L2 22Z")},
	"spinner":  {p("M21 12a9 9 0 1 1-6.219-8.56")},
	"bookmark": {p("m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z")},
	"terminal": {p("m4 17 6-6-6-6"), p("M12 19h8")},
	"code":     {p("m16 18 6-6-6-6"), p("m8 6-6 6 6 6")},
	"eye":      {p("M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"), c(12, 12, 3)},
	"logout":   {p("m16 17 5-5-5-5"), p("M21 12H9"), p("M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4")},
	"save":     {p("M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"), p("M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"), p("M7 3v4a1 1 0 0 0 1 1h7")},
	"wave":     {p("M2 10v3"), p("M6 6v11"), p("M10 3v18"), p("M14 8v7"), p("M18 5v13"), p("M22 10v3")},
	"history":  {p("M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"), p("M3 3v5h5"), p("M12 7v5l4 2")},
	"user":     {c(12, 8, 5), p("M20 21a8 8 0 0 0-16 0")},
	"slider":   {p("M20 7h-9"), p("M14 17H5"), c(17, 17, 3), c(7, 7, 3)},
	"play":     {p("m6 3 14 9-14 9V3z")},
	"bell":     {p("M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"), p("M10.3 21a1.94 1.94 0 0 0 3.4 0")},
	"shield":   {p("M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z")},
}

// Share the read-only geometry and attributes. Each use still owns its
// virtual nodes, which GWC may key or reconcile independently.
var fallbackGlyph = []shape{c(12, 12, 2)}
var iconAttrs = map[string]any{
	"xmlns": "http://www.w3.org/2000/svg", "viewBox": "0 0 24 24", "fill": "none",
	"stroke": "currentColor", "stroke-width": "2", "stroke-linecap": "round",
	"stroke-linejoin": "round", "aria-hidden": "true", "focusable": "false",
}

// Icon renders a decorative inline SVG glyph. Unknown names render a neutral dot
// so a typo never breaks layout.
func Icon(name string, extraClass ...string) ui.Node {
	shapes, ok := icons[name]
	if !ok {
		shapes = fallbackGlyph
	}
	cls := "icon"
	for _, x := range extraClass {
		cls += " " + x
	}
	children := make([]ui.Node, len(shapes))
	for i, s := range shapes {
		children[i] = html.Tag(s.tag, html.Props{Raw: s.attrs})
	}
	return html.Svg(html.Props{Class: cls, Raw: iconAttrs}, children...)
}

// HasIcon reports whether a glyph exists (used by tests).
func HasIcon(name string) bool { _, ok := icons[name]; return ok }
