package e2e

import (
	"testing"
	"time"
)

// The phone keyboard shows a Send key, so Enter sends; Shift+Enter keeps a
// new line; keyboards that only report an inserted line break still send;
// Enter that commits an IME composition does not.
func TestMobileEnterSends(t *testing.T) {
	s := NewMobileSession(t)
	p := s.Page
	PairMobile(t, s)
	click(t, p.Locator("#m-new-chat"), "new chat")
	box := p.Locator("#composer-input")
	waitVisible(t, box, "composer")
	if h, _ := box.GetAttribute("enterkeyhint"); h != "send" {
		t.Fatalf("enterkeyhint=%q", h)
	}
	sent := func(n int, what string) {
		t.Helper()
		WaitUntil(t, 5*time.Second, what, func() bool {
			c, _ := p.Locator(".msg-user").Count()
			return c == n
		})
		waitVisible(t, p.Locator(".msg-assistant .msg-actions").Nth(n-1), "reply "+what)
	}
	value := func() string { v, _ := box.InputValue(); return v }

	// Shift+Enter: a new line, nothing sent.
	if err := box.Fill("first line"); err != nil {
		t.Fatal(err)
	}
	press(t, box, "Shift+Enter")
	if v := value(); v != "first line\n" {
		t.Fatalf("Shift+Enter: %q", v)
	}
	if c, _ := p.Locator(".msg-user").Count(); c != 0 {
		t.Fatal("Shift+Enter sent the message")
	}

	// Enter: sends, no stray line break, composer cleared.
	if err := box.Fill("hello by enter"); err != nil {
		t.Fatal(err)
	}
	press(t, box, "Enter")
	sent(1, "after Enter")
	if v := value(); v != "" {
		t.Fatalf("composer not cleared: %q", v)
	}
	if txt, _ := p.Locator(".msg-user .user-text").Last().InnerText(); txt != "hello by enter" {
		t.Fatalf("sent %q", txt)
	}

	// Enter while an IME is composing: not a send.
	if err := box.Fill("こんに"); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Evaluate(`() => document.getElementById('composer-input').dispatchEvent(
		new KeyboardEvent('keydown', {key: 'Enter', isComposing: true, bubbles: true, cancelable: true}))`); err != nil {
		t.Fatal(err)
	}
	time.Sleep(300 * time.Millisecond)
	if c, _ := p.Locator(".msg-user").Count(); c != 1 {
		t.Fatal("Enter during IME composition sent the message")
	}

	// A soft keyboard that only reports the inserted line break.
	if _, err := p.Evaluate(`() => { const el = document.getElementById('composer-input');
		el.value = 'soft key send\n'; el.setSelectionRange(el.value.length, el.value.length);
		el.dispatchEvent(new InputEvent('input', {inputType: 'insertLineBreak', bubbles: true})); }`); err != nil {
		t.Fatal(err)
	}
	sent(2, "after the soft Send key")
	if txt, _ := p.Locator(".msg-user .user-text").Last().InnerText(); txt != "soft key send" {
		t.Fatalf("sent %q", txt)
	}
	s.AssertNoRuntimeErrors()
}
