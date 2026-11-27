//go:build js && wasm

package view

import "github.com/monstercameron/GoWebComponents/v8/ui"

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
