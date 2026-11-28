package e2e

import (
	"strings"
	"testing"
	"time"
)

// A wrapper sized from the viewport (height/min-height in vh) used to chase
// the frame's own height and trip the growth guard, leaving the app clipped
// in a small frame. The host kit now sizes such layouts to their content.
const vhApplet = `<!doctype html><html><head><style>
body{margin:0}
.wrap{height:100vh;display:grid;place-items:center;padding:24px;box-sizing:border-box}
.pad{min-height:100vh}
.keys{display:grid;grid-template-columns:repeat(4,60px);gap:8px}
.keys button{height:60px}
</style></head><body><div class="wrap"><div class="pad"><div class="keys">
<button>1</button><button>2</button><button>3</button><button>+</button>
<button>4</button><button>5</button><button>6</button><button>-</button>
<button>7</button><button>8</button><button>9</button><button>=</button>
</div><p id="beat">0</p><script>var n=0;setInterval(function(){document.getElementById('beat').textContent=++n},50)</script></div></div></body></html>`

func TestAppletControlsAndViewportLayouts(t *testing.T) {
	s := NewSession(t)
	p := s.Page
	s.Backend.mu.Lock()
	s.Backend.NextApplet = vhApplet
	s.Backend.mu.Unlock()
	waitVisible(t, p.Locator(".model-chip.state-loaded"), "ready chip")
	sendPrompt(t, p, "custom-applet please")

	frame := p.Locator(".msg-assistant iframe.applet-frame")
	waitVisible(t, frame, "applet frame")
	WaitUntil(t, 6*time.Second, "frame sized to its content", func() bool {
		v, _ := frame.GetAttribute("data-sized")
		return v == "1"
	})
	time.Sleep(1200 * time.Millisecond) // give a runaway growth loop time to show itself
	height := func() float64 {
		return toNum(evalString2(t, p, `() => document.querySelector('.msg-assistant iframe.applet-frame').offsetHeight`))
	}
	h1 := height()
	time.Sleep(600 * time.Millisecond)
	h2 := height()
	// Three rows of 60 px keys, gaps, the counter line and 48 px of padding.
	if h1 < 200 || h1 > 420 || h1 != h2 {
		t.Fatalf("frame height %.0f then %.0f; want the content's height (~300) and stable", h1, h2)
	}
	if v, _ := frame.GetAttribute("data-frozen"); v != "" {
		t.Fatal("viewport-height layout still tripped the growth guard")
	}
	inner := p.FrameLocator(".msg-assistant iframe.applet-frame")
	ov, err := inner.Locator("html").Evaluate(`h => getComputedStyle(h).overflowY + ' ' + (h.scrollHeight <= h.clientHeight + 1)`, nil)
	if err != nil {
		t.Fatal(err)
	}
	if ov.(string) != "hidden true" {
		t.Fatalf("applet should show all of itself without an inner scrollbar: %s", ov)
	}

	// The toolbar: Preview/Code, Run/Stop, Reload, Full screen, Copy.
	head := p.Locator(".msg-assistant .applet .block-head")
	for _, sel := range []string{".seg-btn >> nth=1", ".applet-run", ".applet-reload", ".applet-full"} {
		waitVisible(t, head.Locator(sel), "toolbar control "+sel)
	}
	if lbl, _ := head.Locator(".applet-run").GetAttribute("aria-label"); lbl != "Stop" {
		t.Fatalf("run toggle label while running: %q", lbl)
	}

	// Stop unmounts the app and shows the stopped card.
	if err := head.Locator(".applet-run").Click(); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator(".msg-assistant .applet-stopped"), "stopped card")
	if n, _ := p.Locator(".msg-assistant iframe.applet-frame").Count(); n != 0 {
		t.Fatal("stopped applet is still mounted")
	}
	if lbl, _ := head.Locator(".applet-run").GetAttribute("aria-label"); lbl != "Run" {
		t.Fatalf("run toggle label while stopped: %q", lbl)
	}
	// Run (from the card) brings it back.
	if err := p.Locator(".msg-assistant .applet-rerun").Click(); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, frame, "applet running again")

	// Reload really restarts it: a fresh iframe, its counter starting over.
	_, _ = p.Evaluate(`() => { document.querySelector('.msg-assistant iframe.applet-frame').dataset.old = '1'; }`)
	WaitUntil(t, 3*time.Second, "counter ticking", func() bool {
		v, err := inner.Locator("#beat").TextContent()
		return err == nil && len(strings.TrimSpace(v)) >= 2
	})
	if err := head.Locator(".applet-reload").Click(); err != nil {
		t.Fatal(err)
	}
	WaitUntil(t, 3*time.Second, "a fresh iframe", func() bool {
		return evalString(t, p, `() => { const f = document.querySelector('.msg-assistant iframe.applet-frame'); return f ? String(f.dataset.old === undefined) : 'none'; }`) == "true"
	})

	// Code view shows the source; Preview returns to the running app.
	if err := head.Locator(".seg-btn >> nth=1").Click(); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, p.Locator(".msg-assistant .applet-body > pre"), "code view")
	if err := head.Locator(".seg-btn >> nth=0").Click(); err != nil {
		t.Fatal(err)
	}
	waitVisible(t, frame, "preview again")

	// Full screen puts the whole card (toolbar included) on screen; again leaves.
	if err := head.Locator(".applet-full").Click(); err != nil {
		t.Fatal(err)
	}
	WaitUntil(t, 3*time.Second, "applet full screen", func() bool {
		return evalString(t, p, `() => String(!!document.fullscreenElement && document.fullscreenElement.matches('.applet'))`) == "true"
	})
	if err := head.Locator(".applet-full").Click(); err != nil {
		t.Fatal(err)
	}
	WaitUntil(t, 3*time.Second, "left full screen", func() bool {
		return evalString(t, p, `() => String(!document.fullscreenElement)`) == "true"
	})
	s.AssertNoRuntimeErrors()
}
