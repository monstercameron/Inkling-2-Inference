package e2e

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"

	"inkling-studio/internal/domain"
)

// Long threads are windowed (bounded DOM), and every thread reopens where
// the reader left it, across thread switches and reloads.

const longTurns = 400

func longThreadSeed(t *testing.T, storageKey string) string {
	t.Helper()
	now := time.Now().UnixMilli()
	var msgs []domain.ChatMessage
	for i := 0; i < longTurns; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		body := fmt.Sprintf("Turn %d. ", i) + strings.Repeat("Some earlier conversation text. ", 1+(i*7)%23)
		msgs = append(msgs, domain.ChatMessage{ID: fmt.Sprintf("seed%03d", i), Role: role, Content: body})
	}
	threads := []domain.Thread{
		{ID: "long", Title: "Long thread", TitleCustom: true, CreatedAt: now, UpdatedAt: now, Messages: msgs},
		{ID: "short", Title: "Short thread", TitleCustom: true, CreatedAt: now - 1000, UpdatedAt: now - 1000,
			Messages: []domain.ChatMessage{{ID: "s1", Role: "user", Content: "hi"}, {ID: "s2", Role: "assistant", Content: "hello"}}},
	}
	raw, _ := json.Marshal(threads)
	return `if (!sessionStorage.getItem('seeded')) { sessionStorage.setItem('seeded', '1'); localStorage.setItem('` +
		storageKey + `', ` + strconvQuote(string(raw)) + `); }`
}

func renderedTurns(t *testing.T, p playwright.Page) int {
	t.Helper()
	n, err := p.Locator("#chat-scroll [data-turn]").Count()
	if err != nil {
		t.Fatal(err)
	}
	return n
}

type topTurn struct {
	ID     string  `json:"id"`
	Offset float64 `json:"offset"`
}

func readTopTurn(t *testing.T, p playwright.Page) topTurn {
	t.Helper()
	raw := evalString(t, p, `() => { document.getAnimations().forEach(a => { try { a.finish(); } catch (e) {} }); const c = document.getElementById('chat-scroll'); const top = c.getBoundingClientRect().top;
		for (const r of c.querySelectorAll('[data-turn]')) { const b = r.getBoundingClientRect();
			if (b.bottom > top + 1) return JSON.stringify({id: r.dataset.turn, offset: top - b.top}); }
		return '{}'; }`)
	var tt topTurn
	_ = json.Unmarshal([]byte(raw), &tt)
	return tt
}

// scrollTurnIntoTop pages through the window until turn id exists, then puts
// it offset px past the top of the viewport (instant), like a reader settling.
func scrollTurnIntoTop(t *testing.T, p playwright.Page, id string, offset float64) {
	t.Helper()
	WaitUntil(t, 10*time.Second, "turn "+id+" at the top", func() bool {
		v, err := p.Evaluate(`([id, off]) => { document.getAnimations().forEach(a => { try { a.finish(); } catch (e) {} }); const c = document.getElementById('chat-scroll');
			const r = c.querySelector('[data-turn="' + id + '"]');
			if (!r) { const first = c.querySelector('[data-turn]'); const want = Number(id.slice(4));
				const have = first ? Number(first.dataset.turn.slice(4)) : 0;
				c.scrollBy({top: want < have ? -2500 : 2500, behavior: 'instant'}); return false; }
			const d = r.getBoundingClientRect().top - c.getBoundingClientRect().top + off;
			if (Math.abs(d) > 1) { c.scrollBy({top: d, behavior: 'instant'}); return false; }
			return true; }`, []any{id, offset})
		if err != nil {
			t.Fatal(err)
		}
		return v == true
	})
}

func expectTopTurn(t *testing.T, p playwright.Page, want topTurn, when string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		got := readTopTurn(t, p)
		if got.ID == want.ID && math.Abs(got.Offset-want.Offset) <= 4 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("position not restored %s: want %+v, got %+v (scroll %s)", when, want, got,
				evalString(t, p, `() => { const c = document.getElementById('chat-scroll'); return c.scrollTop + '/' + c.scrollHeight + ' rows ' + c.querySelectorAll('[data-turn]').length + ' first ' + (c.querySelector('[data-turn]')||{dataset:{}}).dataset.turn + ' stored ' + localStorage.getItem('inkling-studio-scroll-v1'); }`))
		}
		time.Sleep(100 * time.Millisecond)
	}
}

func TestStudioLongThreadVirtualizedAndScrollRestored(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	if err := p.AddInitScript(playwright.Script{Content: playwright.String(longThreadSeed(t, "inkling-studio-gwc-threads-v1"))}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator("#chat-scroll [data-turn='seed399']"), "last turn of the long thread")

	// A fresh thread opens at its end, with a bounded number of turns built.
	WaitUntil(t, 4*time.Second, "pinned to the end", func() bool { return chatGap(t, p) <= 4 })
	if n := renderedTurns(t, p); n == 0 || n > 80 {
		t.Fatalf("rendered %d of %d turns; the transcript should be windowed", n, longTurns)
	}

	// The top of the thread is still reachable, and the window moves with it.
	scrollTurnIntoTop(t, p, "seed000", 0)
	if n := renderedTurns(t, p); n > 80 {
		t.Fatalf("rendered %d turns at the top", n)
	}

	// Settle mid-thread, switch away and back: same turn, same offset.
	scrollTurnIntoTop(t, p, "seed217", 37)
	want := readTopTurn(t, p)
	if want.ID != "seed217" {
		t.Fatalf("top turn %+v", want)
	}
	_, _ = p.Evaluate(`() => { window.__trace = []; document.addEventListener('scroll', (e) => { if (e.target.id !== 'chat-scroll') return;
		const c = e.target; const top = c.getBoundingClientRect().top; let id = '';
		for (const r of c.querySelectorAll('[data-turn]')) { const b = r.getBoundingClientRect(); if (b.bottom > top + 1) { id = r.dataset.turn + '@' + Math.round(top - b.top); break; } }
		window.__trace.push(Math.round(performance.now()) + ' ' + Math.round(c.scrollTop) + ' ' + id); }, true); }`)
	defer func() {
		if t.Failed() {
			t.Log("scroll trace:", evalString(t, p, `() => (window.__trace || []).slice(-40).join(' | ')`))
		}
	}()
	click(t, p.Locator("#sidebar .thread-title-text:has-text('Short thread')"), "short thread")
	waitVisible(t, p.Locator("#chat-scroll [data-turn='s2']"), "short thread transcript")
	click(t, p.Locator("#sidebar .thread-title-text:has-text('Long thread')"), "long thread")
	expectTopTurn(t, p, want, "after switching threads")

	// Hiding and showing the sidebar keeps the transcript (and its place).
	if _, err := p.Evaluate(`() => { document.getElementById('chat-scroll').__kept = true; }`); err != nil {
		t.Fatal(err)
	}
	for _, step := range []string{"hide", "show"} {
		click(t, p.Locator("button[aria-controls='sidebar']"), step+" sidebar")
		time.Sleep(400 * time.Millisecond)
		if kept := evalString(t, p, `() => String(document.getElementById('chat-scroll').__kept === true)`); kept != "true" {
			t.Fatalf("toggling the sidebar (%s) rebuilt the transcript", step)
		}
		expectTopTurn(t, p, want, "after the sidebar "+step)
	}
	if n := renderedTurns(t, p); n > 80 {
		t.Fatalf("rendered %d turns after restoring", n)
	}

	// Persisted: a reload reopens the thread at the same place.
	time.Sleep(700 * time.Millisecond) // position writes are debounced
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator("#chat-scroll [data-turn]").First(), "transcript after reload")
	expectTopTurn(t, p, want, "after reload")

	// Back at the end, the thread follows the end again on reopen.
	if _, err := p.Evaluate(`() => { const c = document.getElementById('chat-scroll'); c.scrollTo({top: c.scrollHeight, behavior: 'instant'}); }`); err != nil {
		t.Fatal(err)
	}
	// One drag to the bottom is enough: the tail renders and stays pinned.
	waitVisible(t, p.Locator("#chat-scroll [data-turn='seed399']"), "end reached")
	WaitUntil(t, 4*time.Second, "at end", func() bool {
		_, _ = p.Evaluate(`() => { const c = document.getElementById('chat-scroll'); c.scrollTo({top: c.scrollHeight, behavior: 'instant'}); }`)
		return chatGap(t, p) <= 4
	})
	click(t, p.Locator("#sidebar .thread-title-text:has-text('Short thread')"), "short thread")
	click(t, p.Locator("#sidebar .thread-title-text:has-text('Long thread')"), "long thread")
	WaitUntil(t, 4*time.Second, "reopened at the end", func() bool { return chatGap(t, p) <= 4 })
	s.AssertNoRuntimeErrors()
}

func TestMobileLongThreadScrollRestored(t *testing.T) {
	s := NewMobileSession(t)
	p := s.Page
	if err := p.AddInitScript(playwright.Script{Content: playwright.String(longThreadSeed(t, "inkling-remote-threads-v1"))}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
		t.Fatal(err)
	}
	PairMobile(t, s)
	click(t, p.Locator("#m-open-long"), "open long thread")
	waitVisible(t, p.Locator("#chat-scroll [data-turn='seed399']"), "end of the long thread")
	if n := renderedTurns(t, p); n == 0 || n > 60 {
		t.Fatalf("rendered %d of %d turns on the phone", n, longTurns)
	}
	scrollTurnIntoTop(t, p, "seed120", 12)
	want := readTopTurn(t, p)
	if _, err := p.GoBack(); err != nil { // Android back to the chats list
		t.Fatal(err)
	}
	click(t, p.Locator("#m-open-long"), "reopen long thread")
	expectTopTurn(t, p, want, "after reopening on the phone")
	s.AssertNoRuntimeErrors()
}
