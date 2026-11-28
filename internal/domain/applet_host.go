package domain

import "strings"

// appletHostKit is injected into every applet document. It makes the applet
// blend into the chat instead of sitting in a box:
//   - the document is transparent and sizes to its content (layouts built on
//     100vh/100% would otherwise grow with the frame without end);
//   - it reports its content height to the page (__inkling "size"), which
//     sizes the frame, so nothing scrolls inside or gets clipped;
//   - it adopts the page's theme tokens sent back (__inkling "theme") as
//     --ink-* custom properties and color-scheme.
//
// The frame stays <iframe sandbox="allow-scripts">: all of this is
// postMessage, never same-origin access.
const appletHostKit = `<style id="inkling-host">
html,body{background:transparent!important;height:auto!important;min-height:0!important}
html[data-ink-sized]:not([data-ink-scroll]){overflow-x:auto;overflow-y:hidden}
</style>
<script>
(function(){
  var root = document.documentElement, last = -1, queued = false;
  // Viewport-filling layouts (height/min-height in vh on a wrapper) would
  // grow with the frame forever; inside an embedded applet they mean "fill
  // the screen", so they become content-sized instead.
  var VH = /(^|[^\w.-])-?[0-9.]+[dsl]?vh\b/;
  function tameStyle(st){
    ['height', 'min-height', 'max-height', 'block-size', 'min-block-size', 'max-block-size'].forEach(function(prop){
      var v = st.getPropertyValue(prop);
      if (v && VH.test(v)) st.setProperty(prop, prop.indexOf('max') === 0 ? 'none' : 'auto', st.getPropertyPriority(prop));
    });
  }
  function tameRules(rules){
    for (var i = 0; i < rules.length; i++) {
      if (rules[i].style) tameStyle(rules[i].style);
      if (rules[i].cssRules) tameRules(rules[i].cssRules);
    }
  }
  function tameViewport(){
    for (var i = 0; i < document.styleSheets.length; i++) {
      var sh = document.styleSheets[i];
      if (sh.ownerNode && sh.ownerNode.id === 'inkling-host') continue;
      try { tameRules(sh.cssRules); } catch (e) {}
    }
    var els = document.querySelectorAll('[style*="vh"]');
    for (var j = 0; j < els.length; j++) tameStyle(els[j].style);
  }
  function height(){
    var b = document.body;
    if (!b) return 0;
    var cs = getComputedStyle(b);
    return Math.ceil(b.getBoundingClientRect().height + parseFloat(cs.marginTop || 0) + parseFloat(cs.marginBottom || 0));
  }
  function post(){
    queued = false;
    var h = height();
    if (h > 0 && Math.abs(h - last) > 1) {
      last = h;
      root.setAttribute('data-ink-sized', '');
      try { window.parent.postMessage({ __inkling: true, type: 'size', height: h }, '*'); } catch (e) {}
    }
  }
  function schedule(){ if (!queued) { queued = true; requestAnimationFrame(post); } }
  window.addEventListener('message', function(ev){
    var d = ev && ev.data;
    if (!d || d.__inkling !== true) return;
    // The page stopped growing the frame (content keeps chasing the window,
    // e.g. a canvas sized from innerHeight): scroll inside instead of clipping.
    if (d.type === 'frozen') { root.setAttribute('data-ink-scroll', ''); return; }
    if (d.type !== 'theme' || !d.vars) return;
    for (var k in d.vars) root.style.setProperty('--ink-' + k, String(d.vars[k]));
    root.style.colorScheme = d.scheme === 'light' ? 'light' : 'dark';
    root.setAttribute('data-ink-theme', d.scheme === 'light' ? 'light' : 'dark');
    schedule();
  });
  function start(){
    tameViewport();
    window.addEventListener('load', tameViewport);
    if (window.ResizeObserver) {
      var ro = new ResizeObserver(schedule);
      ro.observe(root);
      if (document.body) ro.observe(document.body);
    }
    new MutationObserver(schedule).observe(root, { subtree: true, childList: true, attributes: true, characterData: true });
    window.addEventListener('load', schedule);
    schedule();
    try { window.parent.postMessage({ __inkling: true, type: 'hello' }, '*'); } catch (e) {}
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
</script>`

// injectIntoHead places snippet at the start of doc's <head>, or right after
// <html>/<!doctype> when there is no head. Never before the doctype: that
// would put the applet in quirks mode.
func injectIntoHead(doc, snippet string) string {
	lower := strings.ToLower(doc)
	if i := strings.Index(lower, "<head"); i >= 0 {
		if j := strings.Index(lower[i:], ">"); j >= 0 {
			pos := i + j + 1
			return doc[:pos] + snippet + doc[pos:]
		}
	}
	for _, tag := range []string{"<html", "<!doctype"} {
		if i := strings.Index(lower, tag); i >= 0 {
			if j := strings.Index(lower[i:], ">"); j >= 0 {
				pos := i + j + 1
				return doc[:pos] + snippet + doc[pos:]
			}
		}
	}
	return snippet + doc
}
