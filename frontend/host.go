//go:build js && wasm

package main

import (
	"encoding/json"
	"math"
	"strings"
	"syscall/js"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/frontend/view"
	"inkling-studio/internal/domain"
)

// filePicker is the hidden native file input behind the composer's attach
// button (which carries the accessible name); it is never focusable itself.
func filePicker(onFiles func([]domain.Attachment)) ui.Node {
	return Input(
		ID("gwc-file-picker"),
		Type("file"),
		Attr("multiple", true),
		Attr("tabindex", "-1"),
		Attr("aria-hidden", "true"),
		Attr("accept", "image/*,.csv,.tsv,.json,.jsonl,.txt,.md,.xml,.yaml,.yml,.log,.py,.go,.sql,.html,.css"),
		Style(map[string]string{"display": "none"}),
		OnChange(func(e ui.Event) {
			el := js.Global().Get("document").Call("getElementById", "gwc-file-picker")
			if el.IsNull() || el.IsUndefined() {
				return
			}
			readJSFileList(el.Get("files"), onFiles)
			el.Set("value", "") // allow re-selecting the same file
		}),
	)
}

func formatMCPJSON(servers []domain.McpServerConfig) string {
	if len(servers) == 0 {
		return "[]"
	}
	raw, err := json.MarshalIndent(servers, "", "  ")
	if err != nil {
		return "[]"
	}
	return string(raw)
}

func parseMCPJSON(text string) ([]domain.McpServerConfig, error) {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return []domain.McpServerConfig{}, nil
	}
	var out []domain.McpServerConfig
	if err := json.Unmarshal([]byte(trimmed), &out); err != nil {
		return nil, err
	}
	return out, nil
}

// The views' live-DOM bridge (see view.DOMBridge).
func init() {
	view.DOM = view.DOMBridge{SetValue: setElementValue, OpensUpward: popupOpensUpward, Reveal: revealElement}
}

// popupOpensUpward reports whether a popup anchored under triggerID would be
// clipped below by its nearest clipping ancestors (or the viewport) while
// there is more room above.
func popupOpensUpward(triggerID, popupID string) bool {
	doc := js.Global().Get("document")
	trig := doc.Call("getElementById", triggerID)
	popup := doc.Call("getElementById", popupID)
	if !trig.Truthy() || !popup.Truthy() {
		return false
	}
	tr := trig.Call("getBoundingClientRect")
	need := popup.Get("offsetHeight").Float() + 8
	top, bottom := 0.0, js.Global().Get("innerHeight").Float()
	for el := trig.Get("parentElement"); el.Truthy(); el = el.Get("parentElement") {
		if js.Global().Call("getComputedStyle", el).Get("overflowY").String() == "visible" {
			continue
		}
		r := el.Call("getBoundingClientRect")
		top = max(top, r.Get("top").Float())
		bottom = min(bottom, r.Get("bottom").Float())
	}
	below := bottom - tr.Get("bottom").Float()
	above := tr.Get("top").Float() - top
	// Prefer below; flip when it does not fit and there is more room above.
	return below < need && above > below
}

// revealElement scrolls the element's scroll containers the minimum needed to
// show it whole (no-op when it is already fully visible).
func revealElement(id string) {
	el := js.Global().Get("document").Call("getElementById", id)
	if !el.Truthy() {
		return
	}
	// Measure the popup as it will finally sit: mid pop-in it is scaled down,
	// so revealing it then would stop a few pixels short. Animations jump to
	// their end for the synchronous scroll and are put back before any paint.
	var anims, times []js.Value
	if el.Get("getAnimations").Truthy() {
		list := el.Call("getAnimations")
		for i := 0; i < list.Length(); i++ {
			a := list.Index(i)
			end := a.Get("effect").Call("getComputedTiming").Get("endTime")
			if end.Type() != js.TypeNumber || math.IsInf(end.Float(), 0) {
				continue
			}
			anims, times = append(anims, a), append(times, a.Get("currentTime"))
			a.Set("currentTime", end)
		}
	}
	el.Call("scrollIntoView", map[string]any{"block": "nearest", "inline": "nearest"})
	for i, a := range anims {
		a.Set("currentTime", times[i])
	}
}
