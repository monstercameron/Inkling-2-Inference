//go:build js && wasm

package view

import (
	"syscall/js"

	"github.com/monstercameron/GoWebComponents/v8/ui"
)

func keyInfo(e ui.Event) KeyInfo {
	k := KeyInfo{Key: e.GetKey()}
	raw := e.JSValue()
	if raw.IsUndefined() || raw.IsNull() {
		return k
	}
	flag := func(name string) bool {
		v := raw.Get(name)
		return !v.IsUndefined() && !v.IsNull() && v.Bool()
	}
	k.Shift, k.Ctrl, k.Meta, k.Alt = flag("shiftKey"), flag("ctrlKey"), flag("metaKey"), flag("altKey")
	// keyCode 229 is reported by some IMEs while composing.
	k.Composing = flag("isComposing") || e.GetKeyCode() == 229
	return k
}

// takeInsertedLineBreak handles an input event that inserted a line break
// (inputType "insertLineBreak", what Android soft keyboards send for their
// action key when keydown reported no usable key). It removes that break
// from the control and returns the value without it.
func takeInsertedLineBreak(e ui.Event) (string, bool) {
	raw := e.JSValue()
	if raw.IsUndefined() || raw.IsNull() || raw.Get("inputType").String() != "insertLineBreak" {
		return "", false
	}
	el := raw.Get("target")
	if !el.Truthy() {
		return "", false
	}
	v := el.Get("value").String()
	pos := el.Get("selectionStart").Int()
	if pos <= 0 || pos > len(v) || v[pos-1] != '\n' {
		return "", false
	}
	v = v[:pos-1] + v[pos:]
	el.Set("value", v)
	el.Call("setSelectionRange", pos-1, pos-1)
	return v, true
}

// viewportPoint maps a pointer event inside the live shared-browser viewport
// onto Playwright's 1280x720 coordinate space and focuses the viewport container
// so subsequent keyboard input passes straight through.
func viewportPoint(e ui.Event) (float64, float64, bool) {
	raw := e.JSValue()
	if raw.IsUndefined() || raw.IsNull() {
		return 0, 0, false
	}
	target := raw.Get("currentTarget")
	if !target.Truthy() {
		return 0, 0, false
	}
	if focus := target.Get("focus"); focus.Type() == js.TypeFunction {
		target.Call("focus")
	}
	img := target.Call("querySelector", "img.viewport-shot")
	if !img.Truthy() {
		img = target
	}
	rect := img.Call("getBoundingClientRect")
	w := rect.Get("width").Float()
	h := rect.Get("height").Float()
	if w <= 0 || h <= 0 {
		return 0, 0, false
	}
	cx := raw.Get("clientX").Float() - rect.Get("left").Float()
	cy := raw.Get("clientY").Float() - rect.Get("top").Float()
	x := (cx / w) * 1280.0
	y := (cy / h) * 720.0
	if x < 0 {
		x = 0
	} else if x > 1280 {
		x = 1280
	}
	if y < 0 {
		y = 0
	} else if y > 720 {
		y = 720
	}
	return x, y, true
}

// wheelDeltaY extracts a vertical scroll delta in pixels from a wheel event and
// stops the outer panel from scrolling while the user scrolls inside the page.
func wheelDeltaY(e ui.Event) (int, bool) {
	raw := e.JSValue()
	if raw.IsUndefined() || raw.IsNull() {
		return 0, false
	}
	dy := raw.Get("deltaY").Float()
	if dy == 0 {
		return 0, false
	}
	e.PreventDefault()
	switch raw.Get("deltaMode").Int() {
	case 1:
		dy *= 32
	case 2:
		dy *= 480
	}
	px := int(dy)
	if px == 0 {
		if dy > 0 {
			px = 1
		} else {
			px = -1
		}
	}
	if px > 4000 {
		px = 4000
	} else if px < -4000 {
		px = -4000
	}
	return px, true
}
