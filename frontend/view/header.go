package view

import (
	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

// modelLabel returns the short model status label.
func modelLabel(tr Loc, m ModelVM) string {
	switch m.State {
	case ModelLoaded:
		return tr.T("model.ready")
	case ModelLoading:
		if m.Percent != nil {
			return tr.T("model.loadingPct", Args{"pct": tr.Num(*m.Percent, 0)})
		}
		return tr.T("model.loading")
	case ModelUnloaded:
		return tr.T("model.asleep")
	case ModelError:
		return tr.T("model.error")
	default:
		return tr.T("model.checking")
	}
}

// ModelChip is the passive model status indicator.
func ModelChip(tr Loc, m ModelVM, withGPU bool) ui.Node {
	return Span(
		ClassStr(ClassNames("model-chip", "state-"+m.State)),
		Role("status"),
		Span(ClassStr("status-dot"), AriaHidden(true)),
		VisuallyHidden(tr.T("model.statusPrefix")),
		Span(modelLabel(tr, m)),
		ui.If(withGPU && m.HasGPU && m.State == ModelLoaded, func() ui.Node {
			return Span(ClassStr("chip-meta"), tr.T("model.gpuShort", Args{
				"used":  tr.Num(m.GPUUsedGiB, 1),
				"total": tr.Num(m.GPUTotalGiB, 0),
			}))
		}),
	)
}

// TopBar renders the banner landmark. Its own handlers are unconditional; the
// state-dependent "Wake" action is a child component.
func TopBar(p HeaderProps) ui.Node {
	tr := UseTr()
	m := p.Model
	sidebarLabel := tr.T("header.showSidebar")
	if p.SidebarOpen {
		sidebarLabel = tr.T("header.hideSidebar")
	}
	viewBtn := func(view, icon, key string, onClick func()) ui.Node {
		active := p.View == view
		return Button(
			ClassStr(ClassNames("seg-btn", When(active, "is-active"))), Type("button"),
			AttrIf(active, "aria-current", "page"),
			OnClick(onClick),
			Icon(icon), Span(ClassStr("seg-label"), tr.T(key)),
		)
	}
	return Header(
		ClassStr("topbar"),
		Div(
			ClassStr("topbar-start"),
			IconButton("sidebar", sidebarLabel, p.OnToggleSidebar, AriaExpanded(p.SidebarOpen), AriaControls(SidebarID)),
			Div(
				ClassStr("title-block"),
				H1(ClassStr("thread-title"), p.Title),
				P(ClassStr("subtitle"), tr.T("app.subtitle")),
			),
		),
		Nav(
			ClassStr("segmented"),
			AriaLabel(tr.T("header.views")),
			viewBtn("chat", "dialog", "header.chat", p.OnShowChat),
			viewBtn("deck", "gauge", "header.deck", p.OnShowDeck),
		),
		Div(
			ClassStr("topbar-end"),
			ui.If(!p.Busy.IsZero(), func() ui.Node {
				return Span(ClassStr("busy-chip"), Role("status"), Icon("spinner", "spin"), Span(tr.Text(p.Busy)))
			}),
			ModelChip(tr, m, true),
			If(m.State == ModelUnloaded || m.State == ModelError, ui.CreateElement(wakeButton, wakeButtonProps{
				Busy: !p.Busy.IsZero(), Small: true, OnClick: p.OnLoadModel,
			})),
			IconButton("globe", tr.T("header.browser"), p.OnToggleBrowser,
				AriaPressed(p.BrowserOpen), AttrIf(p.BrowserOpen, "aria-controls", BrowserPanelID),
				ClassStr(ClassNames("icon-btn", When(p.BrowserOpen, "is-active")))),
			IconButton("settings", tr.T("header.settings"), p.OnOpenSettings, AriaHasPopup("dialog"), ID(SettingsTriggerID)),
		),
	)
}

type wakeButtonProps struct {
	Busy    bool
	Small   bool
	Retry   bool
	OnClick func()
}

// wakeButton is the primary "Wake Inkling" / "Try again" action.
func wakeButton(p wakeButtonProps) ui.Node {
	tr := UseTr()
	icon, label := "power", tr.T("model.wake")
	if p.Retry {
		icon, label = "retry", tr.T("common.tryAgain")
	}
	return Button(
		ClassStr(ClassNames("btn btn-primary", When(p.Small, "btn-sm"))), Type("button"),
		Disabled(p.Busy), OnClick(p.OnClick),
		Icon(icon), Span(label),
	)
}
