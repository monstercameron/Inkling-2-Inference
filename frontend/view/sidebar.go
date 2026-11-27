package view

import (
	"strings"
	"time"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

type threadRowProps struct {
	T     ThreadVM
	P     *SidebarProps
	Tr    Loc
	First bool
	Last  bool
	Now   time.Time
}

func threadRows(tr Loc, threads []ThreadVM, p *SidebarProps, now time.Time) []ui.Node {
	return MapKeyedIndexed(threads, func(_ int, t ThreadVM) any { return t.ID }, func(i int, t ThreadVM) ui.Node {
		row := threadRowProps{T: t, P: p, Tr: tr, First: i == 0, Last: i == len(threads)-1, Now: now}
		if p.RenamingID == t.ID {
			return ui.CreateElement(renameRow, row)
		}
		return ui.CreateElement(threadItem, row)
	})
}

// Sidebar renders the conversation navigation.
func Sidebar(p SidebarProps) ui.Node {
	tr := UseTr()
	now := time.UnixMilli(p.Now)
	if p.Now == 0 {
		now = time.Now()
	}
	q := strings.ToLower(strings.TrimSpace(p.Filter))
	match := func(list []ThreadVM) []ThreadVM {
		if q == "" {
			return list
		}
		out := make([]ThreadVM, 0, len(list))
		for _, t := range list {
			if strings.Contains(strings.ToLower(t.Title), q) {
				out = append(out, t)
			}
		}
		return out
	}
	visible := match(p.Threads)
	archived := match(p.Archived)
	// Escape clears the filter from a key handler; keep the live input in step.
	useSyncedValue("thread-filter", p.Filter)

	return Aside(
		ID(SidebarID),
		ClassStr(ClassNames("sidebar", When(p.Open, "is-open"))),
		AriaLabel(tr.T("sidebar.region")),
		Div(
			ClassStr("brand"),
			Img(ClassStr("brand-mark"), Src("/agent-icon.png"), altText(""), AriaHidden(true), Attr("width", "36"), Attr("height", "36")),
			Div(ClassStr("brand-copy"), Strong(tr.T("app.name")), Span(ClassStr("brand-tag"), tr.T("app.tagline"))),
			IconButton("close", tr.T("header.hideSidebar"), p.OnClose, ClassStr("icon-btn sidebar-close")),
		),
		Button(ClassStr("btn btn-new"), Type("button"), OnClick(p.OnNewThread), Icon("chat-new"), Span(tr.T("sidebar.new"))),
		Div(
			ClassStr("search-field"),
			Label(For("thread-filter"), ClassStr("sr-only"), tr.T("sidebar.search")),
			Icon("search", "field-icon"),
			Input(ID("thread-filter"), Type("search"), ClassStr("input"), Placeholder(tr.T("sidebar.searchPlaceholder")),
				Value(p.Filter), Attr("autocomplete", "off"),
				OnInput(func(e ui.Event) { p.OnFilter(e.GetValue()) }),
				OnKeyDown(func(e ui.Event) {
					if e.GetKey() == "Escape" && p.Filter != "" {
						e.PreventDefault()
						p.OnFilter("")
					}
				})),
		),
		Nav(ClassStr("threads"), AriaLabel(tr.T("sidebar.listLabel")),
			ui.If(len(visible) == 0 && q != "", func() ui.Node {
				return P(ClassStr("empty-note"), Role("status"), tr.T("sidebar.noMatches"))
			}, func() ui.Node {
				return Ul(ClassStr("thread-list"), Role("list"), threadRows(tr, visible, &p, now))
			}),
		),
		If(len(p.Archived) > 0, ui.CreateElement(archivedSection, archivedProps{All: p.Archived, Visible: archived, P: p, Now: now})),
		Footer(ClassStr("sidebar-foot"), Icon("shield"), Span(tr.T("app.privacy"))),
	)
}

type archivedProps struct {
	All     []ThreadVM
	Visible []ThreadVM
	P       SidebarProps
	Now     time.Time
}

func archivedSection(a archivedProps) ui.Node {
	tr := UseTr()
	return Div(
		ClassStr("archived"),
		Button(ClassStr("disclosure"), Type("button"), AriaExpanded(a.P.ArchivedOpen), AriaControls("archived-list"),
			OnClick(a.P.OnToggleArch),
			Icon("archive"),
			Span(tr.T("sidebar.archived", Args{"count": len(a.All)})),
			Icon("down", "chev"),
		),
		Show(a.P.ArchivedOpen, Ul(ID("archived-list"), ClassStr("thread-list is-archived"), Role("list"), threadRows(tr, a.Visible, &a.P, a.Now))),
	)
}

func renameRow(rp threadRowProps) ui.Node {
	tr := rp.Tr
	t, p := rp.T, rp.P
	return Li(
		ClassStr("thread is-renaming"),
		Label(For("rename-"+t.ID), ClassStr("sr-only"), tr.T("sidebar.renameLabel")),
		Input(ID("rename-"+t.ID), ClassStr("input rename-input"), Type("text"), Value(p.RenameText), Attr("autofocus", true),
			Attr("maxlength", "120"),
			OnInput(func(e ui.Event) { p.OnRenameInput(e.GetValue()) }),
			OnKeyDown(func(e ui.Event) {
				switch e.GetKey() {
				case "Enter":
					e.PreventDefault()
					p.OnRenameCommit()
				case "Escape":
					e.PreventDefault()
					p.OnRenameCancel()
				}
			}),
			OnBlur(func() { p.OnRenameCommit() }),
		),
	)
}

func threadItem(rp threadRowProps) ui.Node {
	tr := rp.Tr
	t, p := rp.T, rp.P
	var items []MenuItem
	if t.Archived {
		items = []MenuItem{
			{Key: "restore", Icon: "undo", Label: tr.T("sidebar.restore"), OnSelect: func() { p.OnRestore(t.ID) }},
			{Key: "delete", Icon: "trash", Label: tr.T("sidebar.delete"), Danger: true, OnSelect: func() { p.OnDelete(t.ID) }},
		}
	} else {
		items = []MenuItem{
			{Key: "rename", Icon: "pencil", Label: tr.T("sidebar.rename"), OnSelect: func() { p.OnStartRename(t.ID) }},
			{Key: "up", Icon: "up", Label: tr.T("sidebar.moveUp"), Disabled: rp.First, OnSelect: func() { p.OnMove(t.ID, -1) }},
			{Key: "down", Icon: "down", Label: tr.T("sidebar.moveDown"), Disabled: rp.Last, OnSelect: func() { p.OnMove(t.ID, 1) }},
			{Key: "archive", Icon: "archive", Label: tr.T("sidebar.archive"), OnSelect: func() { p.OnArchive(t.ID) }},
			{Key: "delete", Icon: "trash", Label: tr.T("sidebar.delete"), Danger: true, OnSelect: func() { p.OnDelete(t.ID) }},
		}
	}
	return Li(
		ClassStr(ClassNames("thread", When(t.Active, "is-active"), When(t.Running, "is-running"))),
		Button(
			ClassStr("thread-link"), Type("button"),
			AttrIf(t.Active, "aria-current", "page"),
			OnClick(func() { p.OnSelect(t.ID) }),
			ui.If(t.Running, func() ui.Node {
				return Span(ClassStr("pulse-dot"), Span(ClassStr("sr-only"), tr.T("sidebar.generating")))
			}),
			Span(ClassStr("thread-title-text"), t.Title),
			Span(ClassStr("thread-meta"), tr.Ago(t.UpdatedAt, rp.Now)),
		),
		ui.CreateElement(MenuButton, MenuButtonProps{
			ID:    "thread-" + t.ID,
			Label: tr.T("sidebar.actionsFor", Args{"title": t.Title}),
			Items: items,
			Align: "end",
		}),
	)
}
