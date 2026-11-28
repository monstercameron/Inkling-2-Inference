package view

import (
	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/frontend/internal/draft"
	"inkling-studio/internal/domain"
)

// DOMBridge is the handful of live-DOM operations the views need. GWC's
// declarative props cannot express them (re-asserting a control's live .value,
// measuring room for a popup). The WASM host installs real implementations at
// startup; the zero bridge is a safe no-op, which is what native tests use.
type DOMBridge struct {
	// SetValue writes el.value when it differs (controlled inputs/selects).
	SetValue func(id, value string)
	// OpensUpward reports whether a popup should open above its trigger
	// because the nearest clipping ancestor lacks room below it.
	OpensUpward func(triggerID, popupID string) bool
	// Reveal scrolls a popup's scroll containers just enough to show it whole.
	Reveal func(id string)
	// ScrollInfo returns a scroll container's offset and visible height.
	ScrollInfo func(id string) (top, viewport float64)
	// MeasureRows returns the pitch (height plus the gap below) of every
	// rendered [data-turn] row inside the container, keyed by turn ID.
	MeasureRows func(containerID string) map[string]float64
	// TopRow reports the turn at the top of the container's viewport.
	TopRow func(containerID string) domain.ScrollAnchor
	// ScrollToRow scrolls so that turn rowID is offset px past the top.
	ScrollToRow func(containerID, rowID string, offset float64) bool
	// OnContentResize calls fn whenever the container's first child changes
	// size (fonts, images, applets settling); the returned func stops it.
	OnContentResize func(containerID string, fn func()) (stop func())
	// OnScroll calls fn on every scroll of the element with this id, through
	// one stable listener (GWC's OnScroll prop can deliver a queued scroll to
	// a handler it already released during a re-render).
	OnScroll func(id string, fn func()) (stop func())
	// ScrollToEnd jumps (instantly) to the end of the element.
	ScrollToEnd func(id string)
	// ToggleFullscreen shows the element full screen, or leaves full screen.
	ToggleFullscreen func(id string)
}

// DOM is installed by the WASM host (frontend/host.go).
var DOM DOMBridge

func domSetValue(id, value string) {
	if DOM.SetValue != nil && id != "" {
		DOM.SetValue(id, value)
	}
}

func domReveal(id string) {
	if DOM.Reveal != nil && id != "" {
		DOM.Reveal(id)
	}
}

func domScrollInfo(id string) (top, viewport float64) {
	if DOM.ScrollInfo == nil {
		return 0, 0
	}
	return DOM.ScrollInfo(id)
}

func domMeasureRows(id string) map[string]float64 {
	if DOM.MeasureRows == nil {
		return nil
	}
	return DOM.MeasureRows(id)
}

func domTopRow(id string) domain.ScrollAnchor {
	if DOM.TopRow == nil {
		return domain.ScrollAnchor{}
	}
	return DOM.TopRow(id)
}

func domScrollToRow(id, rowID string, offset float64) bool {
	return DOM.ScrollToRow != nil && DOM.ScrollToRow(id, rowID, offset)
}

func domOnContentResize(id string, fn func()) func() {
	if DOM.OnContentResize == nil {
		return func() {}
	}
	return DOM.OnContentResize(id, fn)
}

func domOnScroll(id string, fn func()) func() {
	if DOM.OnScroll == nil {
		return func() {}
	}
	return DOM.OnScroll(id, fn)
}

func domScrollToEnd(id string) {
	if DOM.ScrollToEnd != nil {
		DOM.ScrollToEnd(id)
	}
}

func domToggleFullscreen(id string) {
	if DOM.ToggleFullscreen != nil {
		DOM.ToggleFullscreen(id)
	}
}

func domOpensUpward(triggerID, popupID string) bool {
	return DOM.OpensUpward != nil && DOM.OpensUpward(triggerID, popupID)
}

// useSyncedValue keeps a controlled control's live DOM value equal to its
// state after every commit. GWC's patcher can leave a stale .value behind
// (e.g. a <select> whose options re-render, or an input cleared from a key
// handler); writes are skipped when the value already matches, so typing and
// the caret are never disturbed.
func useSyncedValue(id, value string) {
	ui.UseLayoutEffect(func() func() {
		domSetValue(id, value)
		return nil
	})
}

// The mounted browser editor owns its live value and caret while typing.
// Restore the host's current draft on mount. Programmatic edits (history,
// voice, thread changes) already update the live control in the host.
func useComposerValue(prompt *draft.Prompt, text string, syncStandalone bool) any {
	var deps []any
	if prompt != nil {
		deps = []any{prompt}
	}
	ui.UseLayoutEffect(func() func() {
		if prompt != nil {
			domSetValue(ComposerInputID, prompt.Get())
		} else if syncStandalone {
			domSetValue(ComposerInputID, text)
		}
		return nil
	}, deps...)
	if prompt != nil {
		return nil
	}
	return Value(text)
}
