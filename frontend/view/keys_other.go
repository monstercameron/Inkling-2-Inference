//go:build !(js && wasm)

package view

import "github.com/monstercameron/GoWebComponents/v8/ui"

func keyInfo(e ui.Event) KeyInfo { return KeyInfo{Key: e.GetKey()} }

func takeInsertedLineBreak(ui.Event) (string, bool) { return "", false }

func viewportPoint(ui.Event) (float64, float64, bool) { return 0, 0, false }

func wheelDeltaY(ui.Event) (int, bool) { return 0, false }
