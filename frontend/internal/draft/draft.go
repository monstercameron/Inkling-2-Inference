// Package draft connects each app's prompt to its mounted composer.
// Only edits that change the trailing action need a render.
package draft

import (
	"github.com/monstercameron/GoWebComponents/v8/state"
	"github.com/monstercameron/GoWebComponents/v8/ui"
)

type Prompt struct {
	text    ui.Ref[string]
	filled  state.Signal[bool]
	hasText func(string) bool
}

var context = ui.CreateContext((*Prompt)(nil))

func UsePrompt(hasText func(string) bool) *Prompt {
	text := ui.UseRef("")
	return ui.UseMemo(func() *Prompt {
		return &Prompt{text: text, filled: state.NewSignal(false), hasText: hasText}
	}, true)
}

func (p *Prompt) Get() string { return p.text.Get() }

func (p *Prompt) Set(text string) {
	p.text.Set(text)
	if filled := p.hasText(text); filled != p.filled.Peek() {
		p.filled.Set(filled)
	}
}

func Provide(prompt *Prompt, child ui.Node) ui.Node {
	return ui.CreateElement(context.Provider, ui.ContextProviderProps[*Prompt]{Value: prompt, Child: child})
}

func UseCurrent() *Prompt { return ui.UseContext(context) }

// Action preserves prop-driven rendering when the composer has no host.
func (p *Prompt) Action(text string, render func(string) ui.Node) ui.Node {
	if p == nil {
		return render(text)
	}
	return ui.ReactiveRegion(func() ui.Node { return render(p.Get()) }, p.filled)
}
