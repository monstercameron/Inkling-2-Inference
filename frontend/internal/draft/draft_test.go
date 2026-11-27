package draft

import (
	"strings"
	"testing"

	"github.com/monstercameron/GoWebComponents/v8/ui"
)

func TestPromptGetSetAndFilledTransitions(t *testing.T) {
	var captured *Prompt
	root := func() ui.Node {
		p := UsePrompt(func(s string) bool { return strings.TrimSpace(s) != "" })
		captured = p
		return Provide(p, ui.CreateElement(func() ui.Node {
			cur := UseCurrent()
			if cur != p {
				t.Errorf("UseCurrent() returned %p, want %p", cur, p)
			}
			return cur.Action("fallback", func(text string) ui.Node {
				return ui.Text("draft:" + text)
			})
		}))
	}

	html, err := ui.RenderToString(ui.CreateElement(root))
	if err != nil {
		t.Fatalf("RenderToString failed: %v", err)
	}
	if !strings.Contains(html, "draft:") {
		t.Fatalf("unexpected rendered output: %q", html)
	}
	if captured == nil {
		t.Fatal("expected UsePrompt to initialize Prompt")
	}
	if captured.Get() != "" || captured.filled.Peek() {
		t.Fatalf("expected empty initial prompt, got text=%q filled=%v", captured.Get(), captured.filled.Peek())
	}

	// Whitespace-only edit keeps filled=false.
	captured.Set("   ")
	if captured.Get() != "   " || captured.filled.Peek() {
		t.Fatalf("whitespace-only text should not mark prompt filled: text=%q filled=%v", captured.Get(), captured.filled.Peek())
	}

	// Non-empty edit transitions filled -> true.
	captured.Set("hello")
	if captured.Get() != "hello" || !captured.filled.Peek() {
		t.Fatalf("non-empty text should mark prompt filled: text=%q filled=%v", captured.Get(), captured.filled.Peek())
	}

	// Subsequent non-empty edit updates text without flipping filled.
	captured.Set("hello world")
	if captured.Get() != "hello world" || !captured.filled.Peek() {
		t.Fatalf("subsequent edit failed: text=%q filled=%v", captured.Get(), captured.filled.Peek())
	}

	// Clearing transitions filled -> false.
	captured.Set("")
	if captured.Get() != "" || captured.filled.Peek() {
		t.Fatalf("clearing prompt should set filled=false: text=%q filled=%v", captured.Get(), captured.filled.Peek())
	}
}

func TestNilPromptActionFallsBackToPropText(t *testing.T) {
	var p *Prompt
	node := p.Action("prop-value", func(text string) ui.Node {
		return ui.Text("prop:" + text)
	})
	html, err := ui.RenderToString(node)
	if err != nil {
		t.Fatalf("RenderToString(nil prompt Action) failed: %v", err)
	}
	if !strings.Contains(html, "prop:prop-value") {
		t.Fatalf("unexpected nil-prompt render output: %q", html)
	}
}
