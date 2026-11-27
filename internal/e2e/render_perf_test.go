package e2e

import (
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"
)

// Alternate the draft between empty and nonempty so each sample ends at an
// observable commit (the send control changes). Use a populated transcript
// to catch accidentally decoding the whole workspace while typing.
func TestComposerEditsReuseLoadedThreads(t *testing.T) {
	for _, mobile := range []bool{false, true} {
		name, key := "studio", "inkling-studio-gwc-threads-v1"
		if mobile {
			name, key = "mobile", "inkling-remote-threads-v1"
		}
		t.Run(name, func(t *testing.T) {
			var session *Session
			if mobile {
				session = NewMobileSession(t)
			} else {
				session = NewSession(t)
			}
			page := session.Page
			if err := page.AddInitScript(playwright.Script{Content: playwright.String(longThreadSeed(t, key))}); err != nil {
				t.Fatal(err)
			}
			if _, err := page.Reload(playwright.PageReloadOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded}); err != nil {
				t.Fatal(err)
			}
			if mobile {
				PairMobile(t, session)
				click(t, page.Locator("#m-open-long"), "open seeded chat")
			}
			waitVisible(t, page.Locator("[data-turn='seed399']"), "last turn")
			WaitUntil(t, 5*time.Second, "settled transcript", func() bool { return chatGap(t, page) <= 4 })
			result, err := page.Evaluate(`async ([key, mobile]) => {
                const original = Storage.prototype.getItem;
                let reads = 0;
                Storage.prototype.getItem = function(k) { if (k === key) reads++; return original.call(this,k); };
                const samples = [];
                try {
                    for (let i=0; i<12; i++) {
                        const filled = i % 2 === 0;
                        await new Promise(requestAnimationFrame);
                        const elapsed = await new Promise((resolve,reject) => {
                            const ready = () => mobile ? !!document.querySelector(filled ? '#m-send' : '#m-mic')
                                : document.querySelector('.send-btn')?.getAttribute('aria-disabled') === String(!filled);
                            const observer = new MutationObserver(() => {
                                if (ready()) { observer.disconnect(); clearTimeout(timer); resolve(performance.now() - start); }
                            });
                            const timer = setTimeout(() => {observer.disconnect(); reject(Error('draft commit timed out'));}, 5000);
                            observer.observe(document.getElementById('app'), {attributes:true,subtree:true,childList:true});
                            const input = document.getElementById('composer-input');
                            const start = performance.now();
                            input.value = filled ? 'draft' : '';
                            input.dispatchEvent(new Event('input', {bubbles:true}));
                        });
                        if (i >= 2) samples.push(elapsed);
                    }
                    samples.sort((a,b) => a-b);
                    return {reads, median:(samples[4]+samples[5])/2};
                } finally { Storage.prototype.getItem = original; }
            }`, []any{key, mobile})
			if err != nil {
				t.Fatal(err)
			}
			values := result.(map[string]any)
			t.Logf("GWC composer %s median=%vms thread_reads=%v", name, values["median"], values["reads"])
			if values["reads"] != 0 {
				t.Errorf("composer edits reloaded conversation storage %v times", values["reads"])
			}
			session.AssertNoRuntimeErrors()
		})
	}
}
