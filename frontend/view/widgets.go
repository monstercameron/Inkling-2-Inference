package view

import (
	"fmt"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

// MenuItem is one action in a MenuButton.
type MenuItem struct {
	Key      string
	Icon     string
	Label    string
	Danger   bool
	Disabled bool
	OnSelect func()
}

// MenuButtonProps configure a WAI-ARIA menu button.
type MenuButtonProps struct {
	ID    string // stable id prefix, unique per instance
	Label string // accessible name of the trigger
	Icon  string
	Items []MenuItem
	Align string // "start" (default) | "end"
}

// MenuButton implements the WAI-ARIA menu-button pattern: the trigger exposes
// aria-haspopup/expanded, the menu opens with focus on the first item, Arrow
// keys/Home/End move focus, Enter/Space activate, and every close path
// (Escape, Tab, outside click, selection) runs the same onClose, which returns
// focus to the trigger where appropriate.
func MenuButton(p MenuButtonProps) ui.Node {
	open := ui.UseState(false)
	focus := ui.UseFocusManager()
	trigID := p.ID + "-trigger"
	menuID := p.ID + "-menu"
	onClose := func(returnFocus bool) {
		open.Set(false)
		if returnFocus {
			focus.FocusByID(trigID)
		}
	}
	icon := p.Icon
	if icon == "" {
		icon = "more"
	}
	return Div(
		ClassStr(ClassNames("menu-wrap", When(open.Get(), "is-open"))),
		Button(
			ID(trigID),
			ClassStr("icon-btn menu-trigger"),
			Type("button"),
			AriaLabel(p.Label),
			Title(p.Label),
			AriaHasPopup("menu"),
			AriaExpanded(open.Get()),
			AttrIf(open.Get(), "aria-controls", menuID),
			OnClick(func() { open.Set(!open.Get()) }),
			OnKeyDown(func(e ui.Event) {
				if k := keyInfo(e).Key; k == "ArrowDown" || k == "ArrowUp" {
					e.PreventDefault()
					open.Set(true)
				}
			}),
			Icon(icon),
		),
		If(open.Get(), ui.CreateElement(menuList, menuListProps{Menu: p, MenuID: menuID, TriggerID: trigID, OnClose: onClose})),
	)
}

type menuListProps struct {
	Menu      MenuButtonProps
	MenuID    string
	TriggerID string
	OnClose   func(returnFocus bool)
}

type menuRow struct {
	Index int
	Item  MenuItem
}

func menuList(p menuListProps) ui.Node {
	focus := ui.UseFocusManager()
	itemID := func(i int) string { return fmt.Sprintf("%s-item-%d", p.Menu.ID, i) }
	var enabled []int
	rows := make([]menuRow, 0, len(p.Menu.Items))
	for i, it := range p.Menu.Items {
		rows = append(rows, menuRow{Index: i, Item: it})
		if !it.Disabled {
			enabled = append(enabled, i)
		}
	}
	// Before paint, flip the menu above its trigger when the nearest clipping
	// ancestor (the thread list, the sidebar) has less room below than above;
	// then scroll that list just enough to show the whole menu, so items near
	// the bottom of the list are never cut off.
	up := ui.UseState(false)
	ui.UseLayoutEffect(func() func() {
		if domOpensUpward(p.TriggerID, p.MenuID) {
			up.Set(true)
		}
		return nil
	}, true)
	ui.UseEffect(func() func() {
		domReveal(p.MenuID)
		return nil
	}, up.Get())
	// Focus the first enabled item when the menu mounts.
	ui.UseEffect(func() func() {
		if len(enabled) > 0 {
			focus.FocusByID(itemID(enabled[0]))
		}
		return nil
	}, true)
	moveFrom := func(cur, delta int) {
		if len(enabled) == 0 {
			return
		}
		pos := 0
		for i, idx := range enabled {
			if idx == cur {
				pos = i
			}
		}
		focus.FocusByID(itemID(enabled[(pos+delta+len(enabled))%len(enabled)]))
	}
	return ui.Fragment(
		Div(ClassStr("dismiss-layer"), AriaHidden(true), OnClick(func() { p.OnClose(false) })),
		Div(ID(p.MenuID), ClassStr(ClassNames("menu", When(p.Menu.Align == "end", "align-end"), When(up.Get(), "opens-up"))), Role("menu"), AriaLabelledBy(p.TriggerID),
			MapKeyedComponent(rows, func(r menuRow) any { return r.Item.Key + fmt.Sprint(r.Index) }, func(r menuRow) ui.Node {
				item := r.Item
				return Button(
					ID(itemID(r.Index)),
					ClassStr(ClassNames("menu-item", When(item.Danger, "danger"))),
					Type("button"),
					Role("menuitem"),
					TabIndex(-1),
					Disabled(item.Disabled),
					OnClick(func() {
						p.OnClose(true)
						if item.OnSelect != nil {
							item.OnSelect()
						}
					}),
					OnKeyDown(func(e ui.Event) {
						switch keyInfo(e).Key {
						case "ArrowDown":
							e.PreventDefault()
							moveFrom(r.Index, 1)
						case "ArrowUp":
							e.PreventDefault()
							moveFrom(r.Index, -1)
						case "Home":
							e.PreventDefault()
							moveFrom(enabled[0], 0)
						case "End":
							e.PreventDefault()
							moveFrom(enabled[len(enabled)-1], 0)
						case "Escape":
							e.PreventDefault()
							p.OnClose(true)
						case "Tab":
							p.OnClose(false)
						}
					}),
					Icon(item.Icon),
					Span(item.Label),
				)
			}),
		),
	)
}

// PopoverProps configure a non-modal disclosure popover anchored to a chip.
type PopoverProps struct {
	ID      string
	Icon    string
	Label   string // visible chip text and dialog name
	Badge   string // optional short status (e.g. "3")
	Hint    string // optional accessible description of the chip state
	Content ui.Node
	Align   string // "start" | "end"
}

// PopoverButton is a disclosure button that reveals a labelled, non-modal
// dialog containing native form controls. Escape and outside clicks run the
// same onClose; Escape returns focus to the trigger.
func PopoverButton(p PopoverProps) ui.Node {
	open := ui.UseState(false)
	focus := ui.UseFocusManager()
	trigID := p.ID + "-trigger"
	panelID := p.ID + "-panel"
	onClose := func(returnFocus bool) {
		open.Set(false)
		if returnFocus {
			focus.FocusByID(trigID)
		}
	}
	return Div(
		ClassStr(ClassNames("popover-wrap", When(open.Get(), "is-open"))),
		Button(
			ID(trigID),
			ClassStr(ClassNames("chip-btn", When(open.Get(), "is-active"))),
			Type("button"),
			AriaHasPopup("dialog"),
			AriaExpanded(open.Get()),
			AttrIf(open.Get(), "aria-controls", panelID),
			OnClick(func() { open.Set(!open.Get()) }),
			Icon(p.Icon),
			Span(ClassStr("chip-label"), p.Label),
			If(p.Badge != "", Span(ClassStr("chip-badge"), AriaHidden(true), p.Badge)),
			If(p.Hint != "", VisuallyHidden(p.Hint)),
			Icon("down", "chev"),
		),
		If(open.Get(), ui.CreateElement(popoverPanel, popoverPanelProps{Popover: p, PanelID: panelID, OnClose: onClose})),
	)
}

type popoverPanelProps struct {
	Popover PopoverProps
	PanelID string
	OnClose func(returnFocus bool)
}

func popoverPanel(p popoverPanelProps) ui.Node {
	focus := ui.UseFocusManager()
	ui.UseEffect(func() func() {
		focus.FocusFirst("#" + p.PanelID)
		return nil
	}, true)
	return ui.Fragment(
		Div(ClassStr("dismiss-layer"), AriaHidden(true), OnClick(func() { p.OnClose(false) })),
		Div(
			ID(p.PanelID),
			ClassStr(ClassNames("popover", When(p.Popover.Align == "end", "align-end"))),
			Role("dialog"),
			AriaLabel(p.Popover.Label),
			OnKeyDown(func(e ui.Event) {
				if keyInfo(e).Key == "Escape" {
					e.PreventDefault()
					e.StopPropagation()
					p.OnClose(true)
				}
			}),
			p.Popover.Content,
		),
	)
}

// Field renders a labelled form control with an optional hint.
func Field(id, label string, control ui.Node, hint string) ui.Node {
	return Div(ClassStr("field"),
		Label(For(id), label),
		control,
		If(hint != "", P(ID(id+"-hint"), ClassStr("hint"), hint)),
	)
}

// CheckRowProps describe a labelled native checkbox.
type CheckRowProps struct {
	ID       string
	Icon     string
	Label    string
	Desc     string
	Checked  bool
	OnChange func(bool)
	Switch   bool // exposes role="switch"
}

// CheckRow renders a native checkbox with a visible label and description. It
// owns one handler hook, so it is mounted as its own component.
func CheckRow(p CheckRowProps) ui.Node {
	return Div(
		ClassStr("check-row"),
		Input(ID(p.ID), Type("checkbox"), Checked(p.Checked),
			AttrIf(p.Desc != "", "aria-describedby", p.ID+"-desc"),
			AttrIf(p.Switch, "role", "switch"),
			OnChange(func(e ui.Event) { p.OnChange(e.IsChecked()) })),
		Label(For(p.ID), ClassStr("check-label"),
			If(p.Icon != "", Icon(p.Icon, "check-icon")),
			Span(ClassStr("check-text"),
				Span(ClassStr("check-title"), p.Label),
				If(p.Desc != "", Span(ID(p.ID+"-desc"), ClassStr("check-desc"), p.Desc)),
			),
		),
	)
}

// Check mounts a CheckRow component (keeps the caller's hook order stable).
func Check(p CheckRowProps) ui.Node { return WithKey(ui.CreateElement(CheckRow, p), p.ID) }

// SelectProps describe a native <select> whose option labels are translated.
type SelectProps struct {
	ID       string
	Value    string
	Options  []string
	LabelFor func(string) string
	OnChange func(string)
	Title    string
}

// SelectInput renders a native select as its own component.
func SelectInput(p SelectProps) ui.Node {
	valid := make(map[string]bool, len(p.Options))
	for _, v := range p.Options {
		valid[v] = true
	}
	useSyncedValue(p.ID, p.Value)
	return Select(
		ID(p.ID), ClassStr("input"), Value(p.Value),
		AttrIf(p.Title != "", "title", p.Title),
		OnChange(func(e ui.Event) {
			// Only accept values the select offers; a transient reset during a
			// re-render must never overwrite the real setting with "".
			if v := e.GetValue(); valid[v] {
				p.OnChange(v)
			}
		}),
		// Keyed so re-renders patch options in place.
		MapKeyed(p.Options, func(v string) any { return v }, func(v string) ui.Node {
			return Option(Value(v), SelectedIf(v == p.Value), p.LabelFor(v))
		}),
	)
}

// Sel mounts a SelectInput component.
func Sel(p SelectProps) ui.Node { return WithKey(ui.CreateElement(SelectInput, p), p.ID) }
