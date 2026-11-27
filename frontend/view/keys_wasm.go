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
