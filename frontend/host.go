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

// useInitialState reads persisted data only on mount. The state slot owns
// the result, so replacing a large conversation also releases its initial copy.
func useInitialState[T any](load func() T) ui.State[T] {
	initialized := ui.UseRef(false)
	var initial T
	if !initialized.Get() {
		initial = load()
		initialized.Set(true)
	}
	return ui.UseState(initial)
}

// A thread publication can change a streaming message in place. Count
// publications instead of using message length or timestamps as cache keys.
type threadList struct {
	ui.State[[]domain.Thread]
	revision ui.Ref[uint64]
}

func useThreadList(load func() []domain.Thread) threadList {
	return threadList{useInitialState(load), ui.UseRef(uint64(0))}
}

func (list threadList) Set(next []domain.Thread) {
	list.revision.Set(list.revision.Get() + 1)
	list.State.Set(next)
}

func (list threadList) useTurns(thread domain.Thread, visible, running bool) []domain.RenderTurn {
	turns := ui.UseMemo(func() []domain.RenderTurn {
		if !visible || running {
			return nil
		}
		return domain.GroupMessagesForRender(thread.Messages)
	}, list.revision.Get(), thread.ID, visible, running)
	// During generation the runner can update fields between publications.
	if visible && running {
		return domain.GroupMessagesForRender(thread.Messages)
	}
	return turns
}

func useScrollAnchors(key string) ui.Ref[map[string]domain.ScrollAnchor] {
	anchors := ui.UseRef[map[string]domain.ScrollAnchor](nil)
	if anchors.Get() == nil {
		anchors.Set(domain.DecodeScrollAnchors(localStorageGet(key)))
	}
	return anchors
}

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

// Hidden photo inputs for the phone's attach menu.
const (
	CameraInputID = "m-camera-picker" // opens the camera directly
	PhotoInputID  = "m-photo-picker"  // opens the photo library
)

// photoPicker is a hidden image-only file input. With camera set it asks the
// phone for the rear camera (capture="environment") instead of the gallery.
func photoPicker(id string, camera bool, onFiles func([]domain.Attachment)) ui.Node {
	return Input(
		ID(id),
		Type("file"),
		Attr("accept", "image/*"),
		AttrIf(camera, "capture", "environment"),
		AttrIf(!camera, "multiple", true),
		Attr("tabindex", "-1"),
		Attr("aria-hidden", "true"),
		Style(map[string]string{"display": "none"}),
		OnChange(func(e ui.Event) {
			el := js.Global().Get("document").Call("getElementById", id)
			if !el.Truthy() {
				return
			}
			readJSFileList(el.Get("files"), onFiles)
			el.Set("value", "")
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
	view.DOM = view.DOMBridge{
		SetValue: setElementValue, OpensUpward: popupOpensUpward, Reveal: revealElement,
		ScrollInfo: scrollInfo, MeasureRows: measureRows, TopRow: topRow, ScrollToRow: scrollToRow,
		OnContentResize: onContentResize, OnScroll: onElementScroll,
		ScrollToEnd:      func(id string) { followToEnd(id, 0) },
		ToggleFullscreen: toggleFullscreen,
	}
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
func scrollInfo(id string) (top, viewport float64) {
	el := js.Global().Get("document").Call("getElementById", id)
	if !el.Truthy() {
		return 0, 0
	}
	return el.Get("scrollTop").Float(), el.Get("clientHeight").Float()
}

// turnRows lists the container's rendered transcript rows in order.
func turnRows(containerID string) (js.Value, js.Value, int) {
	el := js.Global().Get("document").Call("getElementById", containerID)
	if !el.Truthy() {
		return el, js.Undefined(), 0
	}
	list := el.Call("querySelectorAll", "[data-turn]")
	return el, list, list.Length()
}

// measureRows reads each rendered row's pitch: the distance to the next row,
// or its height plus the list's row gap for the last one.
func measureRows(containerID string) map[string]float64 {
	_, rows, count := turnRows(containerID)
	if count == 0 {
		return nil
	}
	gap := 0.0
	row := rows.Index(0)
	if parent := row.Get("parentElement"); parent.Truthy() {
		if g := js.Global().Call("parseFloat", js.Global().Call("getComputedStyle", parent).Get("rowGap")); g.Truthy() {
			gap = g.Float()
		}
	}
	out := make(map[string]float64, count)
	var top float64
	if count > 1 {
		top = row.Get("offsetTop").Float()
	}
	for i := 0; i < count; i++ {
		current := row
		var pitch float64
		if i+1 < count {
			row = rows.Index(i + 1)
			next := row.Get("offsetTop").Float()
			pitch = next - top
			top = next
		} else {
			pitch = current.Get("offsetHeight").Float() + gap
		}
		if pitch > 0 {
			out[current.Get("dataset").Get("turn").String()] = pitch
		}
	}
	return out
}

// settled runs fn with el's (and its descendants') running animations jumped
// to their end, then puts them back before any paint. Entrance animations
// translate rows, so positions read mid-animation are off by the transform.
func settled(el js.Value, fn func()) {
	var anims, times []js.Value
	if el.Get("getAnimations").Truthy() {
		list := el.Call("getAnimations", map[string]any{"subtree": true})
		for i, n := 0, list.Length(); i < n; i++ {
			a := list.Index(i)
			end := a.Get("effect").Call("getComputedTiming").Get("endTime")
			if end.Type() != js.TypeNumber || math.IsInf(end.Float(), 0) {
				continue
			}
			anims, times = append(anims, a), append(times, a.Get("currentTime"))
			a.Set("currentTime", end)
		}
	}
	fn()
	for i, a := range anims {
		a.Set("currentTime", times[i])
	}
}

// topRow is the first rendered row whose bottom is below the viewport top.
// When no rendered row is on screen (a jump landed in the padding that stands
// in for unrendered turns) it returns the zero anchor: position unknown.
func topRow(containerID string) (anchor domain.ScrollAnchor) {
	el, rows, count := turnRows(containerID)
	if count == 0 {
		return domain.ScrollAnchor{}
	}
	settled(el, func() { anchor = topRowNow(el, rows, count) })
	return anchor
}

func topRowNow(el, rows js.Value, count int) domain.ScrollAnchor {
	if el.Get("scrollHeight").Float()-el.Get("scrollTop").Float()-el.Get("clientHeight").Float() <= 48 {
		return domain.ScrollAnchor{AtEnd: true}
	}
	box := el.Call("getBoundingClientRect")
	top, bottom := box.Get("top").Float(), box.Get("bottom").Float()
	for i := 0; i < count; i++ {
		r := rows.Index(i)
		rect := r.Call("getBoundingClientRect")
		if rect.Get("bottom").Float() > top+1 {
			if rect.Get("top").Float() >= bottom {
				return domain.ScrollAnchor{} // only padding is on screen
			}
			return domain.ScrollAnchor{TurnID: r.Get("dataset").Get("turn").String(), Offset: top - rect.Get("top").Float()}
		}
	}
	return domain.ScrollAnchor{}
}

// scrollToRow puts row rowID offset px above the container's top edge.
func scrollToRow(containerID, rowID string, offset float64) bool {
	el, rows, count := turnRows(containerID)
	for i := 0; i < count; i++ {
		r := rows.Index(i)
		if r.Get("dataset").Get("turn").String() != rowID {
			continue
		}
		var delta float64
		settled(el, func() {
			delta = r.Call("getBoundingClientRect").Get("top").Float() - el.Call("getBoundingClientRect").Get("top").Float() + offset
		})
		if delta > -1 && delta < 1 {
			return true // already there; no scroll event loop
		}
		el.Call("scrollTo", map[string]any{"top": el.Get("scrollTop").Float() + delta, "behavior": "instant"})
		return true
	}
	return false
}

func onElementScroll(id string, fn func()) func() {
	doc := js.Global().Get("document")
	cb := js.FuncOf(func(_ js.Value, args []js.Value) any {
		if len(args) > 0 {
			if t := args[0].Get("target"); t.Truthy() && t.Get("id").String() == id {
				fn()
			}
		}
		return nil
	})
	opts := map[string]any{"capture": true, "passive": true}
	doc.Call("addEventListener", "scroll", cb, opts)
	return func() {
		doc.Call("removeEventListener", "scroll", cb, opts)
		cb.Release()
	}
}

// toggleFullscreen runs inside the click that asked for it (browsers only
// allow full screen from a user gesture).
func toggleFullscreen(id string) {
	doc := js.Global().Get("document")
	el := doc.Call("getElementById", id)
	if !el.Truthy() {
		return
	}
	if cur := doc.Get("fullscreenElement"); cur.Truthy() && cur.Equal(el) {
		doc.Call("exitFullscreen")
		return
	}
	if el.Get("requestFullscreen").Truthy() {
		el.Call("requestFullscreen")
	}
}

func onContentResize(containerID string, fn func()) func() {
	el := js.Global().Get("document").Call("getElementById", containerID)
	ro := js.Global().Get("ResizeObserver")
	if !el.Truthy() || !ro.Truthy() || !el.Get("firstElementChild").Truthy() {
		return func() {}
	}
	cb := js.FuncOf(func(js.Value, []js.Value) any { fn(); return nil })
	obs := ro.New(cb)
	obs.Call("observe", el.Get("firstElementChild"))
	obs.Call("observe", el)
	return func() {
		obs.Call("disconnect")
		cb.Release()
	}
}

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
		for i, n := 0, list.Length(); i < n; i++ {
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
