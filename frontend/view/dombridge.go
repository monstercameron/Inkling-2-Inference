package view

import "github.com/monstercameron/GoWebComponents/v8/ui"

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
