package view

// KeyInfo is the subset of a keyboard event the views need for shortcuts.
type KeyInfo struct {
	Key       string
	Shift     bool
	Ctrl      bool
	Meta      bool
	Alt       bool
	Composing bool // true while an IME composition is active (CJK input etc.)
}
