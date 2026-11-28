//go:build js && wasm

package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall/js"
	"time"

	"inkling-studio/internal/domain"
)

var idSeq atomic.Uint64

func makeID(prefix string) string {
	n := idSeq.Add(1)
	return fmt.Sprintf("%s_%d_%d", prefix, time.Now().UnixMilli(), n)
}

func diagnosticID() string {
	var id [16]byte
	rand.Read(id[:])
	return hex.EncodeToString(id[:])
}

func init() {
	for _, kind := range []string{"error", "unhandledrejection"} {
		callback := js.FuncOf(func(js.Value, []js.Value) any {
			clientFailure("window."+kind, diagnosticID())
			return nil
		})
		js.Global().Call("addEventListener", kind, callback)
	}
}

func clientFailure(event, id string) {
	_, file, line, _ := runtime.Caller(1)
	source := filepath.Base(file)
	js.Global().Get("console").Call("error", js.ValueOf(map[string]any{"level": "ERROR", "component": "frontend", "event": event,
		"request_id": id, "source": source, "line": line}))
	go func() {
		body, _ := json.Marshal(map[string]any{"event": event, "source": source, "line": line})
		req, err := http.NewRequest("POST", "/api/diagnostics/client", bytes.NewReader(body))
		if err != nil {
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Request-ID", id)
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		if res, err := http.DefaultClient.Do(req.WithContext(ctx)); err == nil {
			res.Body.Close()
		}
	}()
}

func httpJSON(method, path string, body any, out any) (resultErr error) {
	id := diagnosticID()
	responseRejected := false
	defer func() {
		if resultErr != nil {
			if !responseRejected {
				clientFailure("http.failed", id)
			}
			resultErr = fmt.Errorf("%w (request %s)", resultErr, id)
		}
	}()
	var r io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		r = bytes.NewReader(raw)
	}
	req, err := http.NewRequest(method, path, r)
	if err != nil {
		return err
	}
	req.Header.Set("X-Request-ID", id)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode >= 400 {
		responseRejected = true
		var errObj struct {
			Detail string `json:"detail"`
			Error  *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(raw, &errObj) == nil {
			if errObj.Error != nil && errObj.Error.Message != "" {
				return fmt.Errorf("%s", errObj.Error.Message)
			}
			if errObj.Detail != "" {
				return fmt.Errorf("%s", errObj.Detail)
			}
		}
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if out != nil && len(raw) > 0 {
		return json.Unmarshal(raw, out)
	}
	return nil
}

// fetchSSEStream streams Server-Sent Events from POST path using browser fetch + ReadableStream.
func fetchSSEStream(ctx context.Context, path string, payload any, onData func(jsonLine string) error) (resultErr error) {
	id := diagnosticID()
	defer func() {
		if resultErr != nil && ctx.Err() == nil {
			resultErr = fmt.Errorf("%w (request %s)", resultErr, id)
			clientFailure("stream.failed", id)
		}
	}()
	rawBody, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	abortCtrl := js.Global().Get("AbortController").New()
	doneCtx := make(chan struct{})
	defer close(doneCtx)
	go func() {
		select {
		case <-ctx.Done():
			abortCtrl.Call("abort")
		case <-doneCtx:
		}
	}()

	opts := js.Global().Get("Object").New()
	opts.Set("method", "POST")
	headers := js.Global().Get("Object").New()
	headers.Set("Content-Type", "application/json")
	headers.Set("X-Request-ID", id)
	opts.Set("headers", headers)
	opts.Set("body", string(rawBody))
	opts.Set("signal", abortCtrl.Get("signal"))

	respVal, err := awaitPromise(js.Global().Call("fetch", path, opts))
	if err != nil {
		return err
	}
	if !respVal.Get("ok").Bool() {
		textVal, _ := awaitPromise(respVal.Call("text"))
		msg := strings.TrimSpace(textVal.String())
		var parsed struct {
			Detail string `json:"detail"`
			Error  *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal([]byte(msg), &parsed) == nil {
			if parsed.Error != nil && parsed.Error.Message != "" {
				return fmt.Errorf("%s", parsed.Error.Message)
			}
			if parsed.Detail != "" {
				return fmt.Errorf("%s", parsed.Detail)
			}
		}
		return fmt.Errorf("HTTP %d: %s", respVal.Get("status").Int(), msg)
	}

	reader := respVal.Get("body").Call("getReader")
	decoder := js.Global().Get("TextDecoder").New()
	streamOpts := js.Global().Get("Object").New()
	streamOpts.Set("stream", true)
	pending := ""

	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		chunkVal, err := awaitPromise(reader.Call("read"))
		if err != nil {
			return err
		}
		if chunkVal.Get("done").Bool() {
			break
		}
		val := chunkVal.Get("value")
		if !val.IsUndefined() && !val.IsNull() {
			piece := decoder.Call("decode", val, streamOpts).String()
			if pending == "" {
				pending = piece
			} else {
				pending += piece
			}
			for {
				idx := strings.Index(pending, "\n\n")
				if idx < 0 {
					break
				}
				frame := pending[:idx]
				pending = pending[idx+2:]
				for frame != "" {
					line, rest, found := strings.Cut(frame, "\n")
					if found {
						frame = rest
					} else {
						frame = ""
					}
					line = strings.TrimSpace(line)
					if !strings.HasPrefix(line, "data: ") {
						continue
					}
					data := strings.TrimSpace(line[6:])
					if data == "" || data == "[DONE]" {
						continue
					}
					if cbErr := onData(data); cbErr != nil {
						return cbErr
					}
				}
			}
		}
	}
	return nil
}

func awaitPromise(p js.Value) (js.Value, error) {
	type res struct {
		val js.Value
		err error
	}
	ch := make(chan res, 1)
	var onFulfilled, onRejected js.Func
	onFulfilled = js.FuncOf(func(this js.Value, args []js.Value) any {
		onFulfilled.Release()
		onRejected.Release()
		v := js.Undefined()
		if len(args) > 0 {
			v = args[0]
		}
		ch <- res{val: v}
		return nil
	})
	onRejected = js.FuncOf(func(this js.Value, args []js.Value) any {
		onFulfilled.Release()
		onRejected.Release()
		msg := "promise rejected"
		if len(args) > 0 && !args[0].IsUndefined() && !args[0].IsNull() {
			if m := args[0].Get("message"); !m.IsUndefined() {
				msg = m.String()
			} else {
				msg = args[0].String()
			}
		}
		ch <- res{err: fmt.Errorf("%s", msg)}
		return nil
	})
	p.Call("then", onFulfilled, onRejected)
	out := <-ch
	return out.val, out.err
}

func localStorageGet(key string) string {
	ls := js.Global().Get("localStorage")
	if ls.IsUndefined() || ls.IsNull() {
		return ""
	}
	v := ls.Call("getItem", key)
	if v.IsNull() || v.IsUndefined() {
		return ""
	}
	return v.String()
}

// localStorageSet persists a value and reports success. Quota or privacy-mode
// exceptions surface as Go panics in syscall/js; they are recovered here so a
// full storage never takes down the WebAssembly runtime.
func localStorageSet(key, val string) (ok bool) {
	defer func() {
		if recover() != nil {
			clientFailure("storage.failed", diagnosticID())
			ok = false
		}
	}()
	ls := js.Global().Get("localStorage")
	if ls.IsUndefined() || ls.IsNull() {
		return false
	}
	ls.Call("setItem", key, val)
	return true
}

// applyDocumentPrefs mirrors locale and appearance onto <html> so the
// portal-rendered overlays, scrollbars and form controls follow them too.
func applyDocumentPrefs(lang, dir, theme, motion string) {
	root := js.Global().Get("document").Get("documentElement")
	root.Call("setAttribute", "lang", lang)
	root.Call("setAttribute", "dir", dir)
	if theme == "dark" || theme == "light" {
		root.Call("setAttribute", "data-theme", theme)
	} else {
		root.Call("removeAttribute", "data-theme")
	}
	if motion == "reduce" {
		root.Call("setAttribute", "data-motion", "reduce")
	} else {
		root.Call("removeAttribute", "data-motion")
	}
	broadcastAppletTheme()
}

// appletThemeTokens maps the page's design tokens to the --ink-* names the
// applet host kit (internal/domain/applet_host.go) applies inside applets.
var appletThemeTokens = map[string]string{
	"bg": "--bg", "surface": "--surface", "surface2": "--surface-2", "surface3": "--surface-3",
	"text": "--text", "text2": "--text-2", "text3": "--text-3", "line": "--line", "lineStrong": "--line-strong",
	"accent": "--accent", "accentInk": "--accent-ink", "accentText": "--accent-text", "accentSoft": "--accent-soft",
	"danger": "--danger", "font": "--font", "mono": "--mono",
}

// appletThemeMessage is the page's current look for applets.
func appletThemeMessage() js.Value {
	doc := js.Global().Get("document")
	root := doc.Get("documentElement")
	cs := js.Global().Call("getComputedStyle", root)
	// Tokens are light-dark()/color-mix() expressions over reference tokens
	// (tokens.css) that mean nothing inside the applet. Resolve each color
	// through a probe element so the applet receives plain rgb() values.
	probe := doc.Call("createElement", "span")
	probe.Get("style").Set("display", "none")
	root.Call("appendChild", probe)
	defer probe.Call("remove")
	pcs := js.Global().Call("getComputedStyle", probe)
	vars := js.Global().Get("Object").New()
	for name, token := range appletThemeTokens {
		if name == "font" || name == "mono" {
			if v := strings.TrimSpace(cs.Call("getPropertyValue", token).String()); v != "" {
				vars.Set(name, v)
			}
			continue
		}
		probe.Get("style").Call("setProperty", "color", "var("+token+")")
		if v := strings.TrimSpace(pcs.Get("color").String()); v != "" {
			vars.Set(name, v)
		}
	}
	// color-scheme "light dark" means: follow the system.
	scheme := strings.ToLower(cs.Get("colorScheme").String())
	switch {
	case strings.Contains(scheme, "light") && strings.Contains(scheme, "dark"):
		scheme = "dark"
		if mq := js.Global().Call("matchMedia", "(prefers-color-scheme: light)"); mq.Truthy() && mq.Get("matches").Bool() {
			scheme = "light"
		}
	case strings.Contains(scheme, "light"):
		scheme = "light"
	default:
		scheme = "dark"
	}
	msg := js.Global().Get("Object").New()
	msg.Set("__inkling", true)
	msg.Set("type", "theme")
	msg.Set("scheme", scheme)
	msg.Set("vars", vars)
	return msg
}

func postAppletTheme(target js.Value) {
	if target.Truthy() && target.Get("postMessage").Truthy() {
		target.Call("postMessage", appletThemeMessage(), "*")
	}
}

// broadcastAppletTheme restyles every open applet (theme switched).
func broadcastAppletTheme() {
	frames := js.Global().Get("document").Call("querySelectorAll", "iframe.applet-frame")
	if frames.Length() == 0 {
		return
	}
	msg := appletThemeMessage()
	for i := 0; i < frames.Length(); i++ {
		if w := frames.Index(i).Get("contentWindow"); w.Truthy() {
			w.Call("postMessage", msg, "*")
		}
	}
}

const (
	appletMinHeight = 48
	appletMaxHeight = 2400
)

// sizeAppletFrame fits the frame whose window sent a size report to its
// content. Reports only come from our own frames (matched by window), are
// clamped, and a frame that keeps growing on every report (content sized to
// the viewport, e.g. a canvas at innerHeight) is frozen instead of looping.
func sizeAppletFrame(source, height js.Value) {
	if !source.Truthy() || height.Type() != js.TypeNumber {
		return
	}
	h := int(math.Ceil(height.Float()))
	h = min(max(h, appletMinHeight), appletMaxHeight)
	frames := js.Global().Get("document").Call("querySelectorAll", "iframe.applet-frame")
	for i := 0; i < frames.Length(); i++ {
		f := frames.Index(i)
		if !f.Get("contentWindow").Equal(source) {
			continue
		}
		ds := f.Get("dataset")
		now := time.Now().UnixMilli()
		cur := f.Get("offsetHeight").Int()
		if h > cur+1 {
			// Count growth within a 2 s window; past 12 the content is
			// chasing its own viewport, so stop growing it.
			since, _ := strconv.ParseInt(ds.Get("growSince").String(), 10, 64)
			count, _ := strconv.Atoi(ds.Get("growCount").String())
			if now-since > 2000 {
				since, count = now, 0
			}
			count++
			ds.Set("growSince", strconv.FormatInt(since, 10))
			ds.Set("growCount", strconv.Itoa(count))
			if count > 12 {
				// Stop growing it, and let the applet scroll inside instead of clipping.
				if ds.Get("frozen").IsUndefined() {
					ds.Set("frozen", "1")
					msg := js.Global().Get("Object").New()
					msg.Set("__inkling", true)
					msg.Set("type", "frozen")
					source.Call("postMessage", msg, "*")
				}
				return
			}
		}
		f.Get("style").Set("height", strconv.Itoa(h)+"px")
		f.Call("setAttribute", "data-sized", "1")
		return
	}
}

// focusElement moves keyboard focus to an element by id.
func focusElement(id string) {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return
	}
	el.Call("focus")
}

// detachBlurAndBlur clears any DOM onblur handler and blurs the element before
// unmounting it, preventing browser removal-blur events from firing a released
// Go WASM callback.
func detachBlurAndBlur(id string) {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return
	}
	el.Set("onblur", js.Null())
	el.Call("blur")
}

// isNearBottom reports whether a scroll container is within slack px of its end.
func isNearBottom(id string, slack float64) bool {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return true
	}
	return el.Get("scrollHeight").Float()-el.Get("scrollTop").Float()-el.Get("clientHeight").Float() <= slack
}

// scrollMetrics returns a scroll container's offset and its distance from the end.
func scrollMetrics(el js.Value) (top, gap float64) {
	top = el.Get("scrollTop").Float()
	return top, el.Get("scrollHeight").Float() - top - el.Get("clientHeight").Float()
}

// watchReaderScroll calls onAway when the reader starts moving the container
// with the given id away from its end: wheel up, a touch drag, or PageUp/↑/Home
// inside it. Input arrives before the (animated) scroll it causes, so this
// beats the next commit's pin-to-end. The returned func detaches it.
func watchReaderScroll(id string, onAway func()) func() {
	doc := js.Global().Get("document")
	inside := func(ev js.Value) bool {
		t := ev.Get("target")
		return t.Truthy() && t.Get("closest").Truthy() && t.Call("closest", "#"+id).Truthy()
	}
	wheel := js.FuncOf(func(_ js.Value, args []js.Value) any {
		if len(args) > 0 && inside(args[0]) && args[0].Get("deltaY").Float() < 0 {
			onAway()
		}
		return nil
	})
	touch := js.FuncOf(func(_ js.Value, args []js.Value) any {
		if len(args) > 0 && inside(args[0]) {
			onAway()
		}
		return nil
	})
	key := js.FuncOf(func(_ js.Value, args []js.Value) any {
		if len(args) > 0 && inside(args[0]) {
			switch args[0].Get("key").String() {
			case "PageUp", "ArrowUp", "Home":
				onAway()
			}
		}
		return nil
	})
	passive := map[string]any{"capture": true, "passive": true}
	doc.Call("addEventListener", "wheel", wheel, passive)
	doc.Call("addEventListener", "touchmove", touch, passive)
	doc.Call("addEventListener", "keydown", key, true)
	return func() {
		doc.Call("removeEventListener", "wheel", wheel, passive)
		doc.Call("removeEventListener", "touchmove", touch, passive)
		doc.Call("removeEventListener", "keydown", key, true)
		wheel.Release()
		touch.Release()
		key.Release()
	}
}

// followToEnd scrolls a container to its end unless the reader scrolled it up
// since lastTop (their scroll event may not have been delivered yet). It
// returns the resulting offset and whether it followed.
func followToEnd(id string, lastTop float64) (top float64, followed bool) {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return lastTop, true
	}
	top, gap := scrollMetrics(el)
	if gap == 0 {
		return top, true
	}
	if gap > 48 && top < lastTop-2 {
		return top, false
	}
	// Instant, not the container's CSS smooth scrolling: a smooth jump reads
	// back its starting offset, and the next commit would then mistake the
	// animation (or the reader's own scroll) for the wrong direction.
	el.Call("scrollTo", map[string]any{"top": el.Get("scrollHeight"), "behavior": "instant"})
	return el.Get("scrollTop").Float(), true
}

// hideBootScreen removes the pre-WASM loading screen.
func hideBootScreen() {
	doc := js.Global().Get("document")
	b := doc.Call("getElementById", "boot-banner")
	if b.IsNull() || b.IsUndefined() || b.Get("hidden").Bool() {
		return
	}
	// The splash leaves with an ink wipe (CSS .is-leaving), then is hidden.
	// Reduced motion (system or the app's own setting) skips the flourish.
	reduce := doc.Get("documentElement").Call("getAttribute", "data-motion").String() == "reduce"
	if mq := js.Global().Call("matchMedia", "(prefers-reduced-motion: reduce)"); mq.Truthy() && mq.Get("matches").Bool() {
		reduce = true
	}
	b.Call("setAttribute", "aria-busy", "false")
	if reduce {
		b.Set("hidden", true)
		return
	}
	b.Get("classList").Call("add", "is-leaving")
	time.AfterFunc(splashExit, func() { b.Set("hidden", true) })
}

// splashExit matches --t-splash-exit in tokens.css.
const splashExit = 700 * time.Millisecond

// copyToClipboard copies text and reports whether it worked. The async
// Clipboard API only exists in secure contexts (HTTPS, localhost); plain-HTTP
// LAN origins fall back to a synchronous execCommand("copy") on a hidden
// textarea, which still runs inside the click's user activation.
func copyToClipboard(text string) (ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	g := js.Global()
	if g.Get("isSecureContext").Truthy() {
		if cb := g.Get("navigator").Get("clipboard"); cb.Truthy() && cb.Get("writeText").Truthy() {
			cb.Call("writeText", text)
			return true
		}
	}
	doc := g.Get("document")
	ta := doc.Call("createElement", "textarea")
	ta.Set("value", text)
	ta.Call("setAttribute", "readonly", "")
	ta.Call("setAttribute", "aria-hidden", "true")
	st := ta.Get("style")
	st.Set("position", "fixed")
	st.Set("top", "-1000px")
	st.Set("opacity", "0")
	active := doc.Get("activeElement")
	doc.Get("body").Call("appendChild", ta)
	ta.Call("select")
	ok = doc.Call("execCommand", "copy").Truthy()
	ta.Call("remove")
	if active.Truthy() && active.Get("focus").Truthy() {
		active.Call("focus", map[string]any{"preventScroll": true})
	}
	return ok
}

func buildWSURL(path string) string {
	loc := js.Global().Get("window").Get("location")
	proto := "ws:"
	if loc.Get("protocol").String() == "https:" {
		proto = "wss:"
	}
	return proto + "//" + loc.Get("host").String() + path
}

func scrollElementToBottom(id string) {
	doc := js.Global().Get("document")
	el := doc.Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return
	}
	el.Set("scrollTop", el.Get("scrollHeight"))
}

var lastDocTitle string

func setDocumentTitle(title string) {
	if title == lastDocTitle {
		return
	}
	lastDocTitle = title
	js.Global().Get("document").Set("title", title)
}

// setElementValue updates the live DOM .value property of an input or textarea
// (since setting the HTML value attribute alone does not clear user-edited textareas).
func setElementValue(id, val string) {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return
	}
	if el.Get("value").String() != val {
		el.Set("value", val)
	}
}

func getElementValue(id string) string {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return ""
	}
	return el.Get("value").String()
}

// copyFloat32ArrayBytes copies a Web Audio Float32Array into a Go byte slice
// using a single bulk js.CopyBytesToGo call (avoiding thousands of per-sample JS calls).
func copyFloat32ArrayBytes(f32 js.Value, dst []byte) []byte {
	byteLen := f32.Get("byteLength").Int()
	if byteLen <= 0 {
		return dst[:0]
	}
	if cap(dst) < byteLen {
		dst = make([]byte, byteLen)
	} else {
		dst = dst[:byteLen]
	}
	u8 := js.Global().Get("Uint8Array").New(f32.Get("buffer"), f32.Get("byteOffset"), byteLen)
	js.CopyBytesToGo(dst, u8)
	return dst
}

// updateCooldownBarDOM smoothly animates the cooldown fuse bar in-place without
// triggering a full GoWebComponents root VDOM re-render at 16fps.
func updateCooldownBarDOM(progress float64) {
	el := js.Global().Get("document").Call("getElementById", "voice-cooldown-fill")
	if el.IsNull() || el.IsUndefined() {
		return
	}
	if progress < 0 {
		progress = 0
	} else if progress > 1 {
		progress = 1
	}
	el.Get("style").Set("transform", fmt.Sprintf("scaleX(%.4f)", progress))
}

func browserNotify(title, body string) {
	notif := js.Global().Get("Notification")
	if notif.IsUndefined() || notif.IsNull() {
		return
	}
	if notif.Get("permission").String() == "granted" {
		opts := js.Global().Get("Object").New()
		opts.Set("body", body)
		opts.Set("icon", "/agent-icon.png")
		notif.New(title, opts)
	}
}

// readJSFileList converts a browser FileList into Inkling image/data attachments.
// Snapshots File references synchronously before spawning a goroutine so clearing
// input.value right after OnChange never empties the live FileList mid-read.
func readJSFileList(fileList js.Value, onDone func([]domain.Attachment)) {
	if fileList.IsNull() || fileList.IsUndefined() {
		return
	}
	count := fileList.Get("length").Int()
	if count <= 0 {
		return
	}
	files := make([]js.Value, 0, count)
	for i := 0; i < count; i++ {
		f := fileList.Index(i)
		if !f.IsUndefined() && !f.IsNull() {
			files = append(files, f)
		}
	}
	if len(files) == 0 {
		return
	}
	go func() {
		out := make([]domain.Attachment, 0, len(files))
		for _, f := range files {
			name := f.Get("name").String()
			mime := strings.ToLower(f.Get("type").String())
			ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(name)), ".")
			isImage := strings.HasPrefix(mime, "image/") || ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "webp" || ext == "gif"
			if isImage {
				dataURL, finalName, err := prepareImage(f, name, mime)
				if err == nil && dataURL != "" {
					out = append(out, domain.Attachment{
						ID:      makeID("img"),
						Kind:    "image",
						Name:    finalName,
						Ext:     strings.TrimPrefix(strings.ToLower(filepath.Ext(finalName)), "."),
						DataURL: dataURL,
					})
				}
			} else {
				textVal, err := awaitPromise(f.Call("text"))
				if err == nil {
					txt := textVal.String()
					if len(txt) > 120000 {
						txt = txt[:120000] + "\n... [truncated]"
					}
					out = append(out, domain.Attachment{
						ID:   makeID("data"),
						Kind: "data",
						Name: name,
						Ext:  ext,
						Text: txt,
					})
				}
			}
		}
		if len(out) > 0 {
			onDone(out)
		}
	}()
}

// prepareImage reads a picked image as a data URL, scaling camera-sized
// photos down and re-encoding them as JPEG (domain.PlanImage). Decoding uses
// the photo's EXIF orientation, so phone pictures are upright. Anything the
// browser cannot decode or draw is attached as it is.
func prepareImage(file js.Value, name, mime string) (dataURL, finalName string, err error) {
	finalName = name
	if mime == "image/gif" || !js.Global().Get("createImageBitmap").Truthy() {
		dataURL, err = readFileAsDataURL(file)
		return
	}
	bmp, decodeErr := awaitPromise(js.Global().Call("createImageBitmap", file, map[string]any{"imageOrientation": "from-image"}))
	if decodeErr != nil || !bmp.Truthy() {
		dataURL, err = readFileAsDataURL(file)
		return
	}
	defer bmp.Call("close")
	plan := domain.PlanImage(bmp.Get("width").Int(), bmp.Get("height").Int(), int64(file.Get("size").Float()), mime)
	if !plan.Reencode {
		dataURL, err = readFileAsDataURL(file)
		return
	}
	canvas := js.Global().Get("document").Call("createElement", "canvas")
	canvas.Set("width", plan.Width)
	canvas.Set("height", plan.Height)
	ctx := canvas.Call("getContext", "2d")
	if !ctx.Truthy() {
		dataURL, err = readFileAsDataURL(file)
		return
	}
	ctx.Set("fillStyle", "#ffffff") // JPEG has no alpha: transparent areas become white, not black
	ctx.Call("fillRect", 0, 0, plan.Width, plan.Height)
	ctx.Set("imageSmoothingQuality", "high")
	ctx.Call("drawImage", bmp, 0, 0, plan.Width, plan.Height)
	out := canvas.Call("toDataURL", plan.MIME, domain.ImageJPEGQuality)
	if out.Type() != js.TypeString || !strings.HasPrefix(out.String(), "data:"+plan.MIME) {
		dataURL, err = readFileAsDataURL(file)
		return
	}
	return out.String(), domain.ReencodedName(name), nil
}

func readFileAsDataURL(file js.Value) (string, error) {
	ch := make(chan string, 1)
	reader := js.Global().Get("FileReader").New()
	var onLoad, onErr js.Func
	onLoad = js.FuncOf(func(this js.Value, args []js.Value) any {
		onLoad.Release()
		onErr.Release()
		ch <- reader.Get("result").String()
		return nil
	})
	onErr = js.FuncOf(func(this js.Value, args []js.Value) any {
		onLoad.Release()
		onErr.Release()
		ch <- ""
		return nil
	})
	reader.Set("onload", onLoad)
	reader.Set("onerror", onErr)
	reader.Call("readAsDataURL", file)
	return <-ch, nil
}

func triggerHiddenFileInput(inputID string) {
	el := js.Global().Get("document").Call("getElementById", inputID)
	if !el.IsNull() && !el.IsUndefined() {
		el.Set("value", "")
		el.Call("click")
	}
}

var chimeCtx js.Value

func unlockChimeAudio() js.Value {
	ac := js.Global().Get("AudioContext")
	if ac.IsUndefined() {
		ac = js.Global().Get("webkitAudioContext")
	}
	if ac.IsUndefined() {
		return js.Undefined()
	}
	if chimeCtx.IsUndefined() || chimeCtx.IsNull() || chimeCtx.Get("state").String() == "closed" {
		chimeCtx = ac.New()
	}
	if chimeCtx.Get("state").String() == "suspended" {
		chimeCtx.Call("resume")
	}
	return chimeCtx
}

func playWakeChime(kind string) {
	ctx := unlockChimeAudio()
	if ctx.IsUndefined() || ctx.IsNull() {
		return
	}
	now := ctx.Get("currentTime").Float()
	gain := ctx.Call("createGain")
	gain.Call("connect", ctx.Get("destination"))
	type note struct {
		freq  float64
		start float64
		dur   float64
	}
	var notes []note
	switch kind {
	case "timeout":
		notes = []note{{520, 0, 0.13}, {360, 0.11, 0.18}}
	case "send":
		notes = []note{{880, 0, 0.11}, {1174, 0.08, 0.12}}
	case "armed":
		notes = []note{{587, 0, 0.08}}
	default:
		notes = []note{{660, 0, 0.11}, {990, 0.09, 0.18}}
	}
	for _, n := range notes {
		osc := ctx.Call("createOscillator")
		ng := ctx.Call("createGain")
		osc.Set("type", "sine")
		osc.Get("frequency").Call("setValueAtTime", n.freq, now+n.start)
		ng.Get("gain").Call("setValueAtTime", 0.0001, now+n.start)
		ng.Get("gain").Call("exponentialRampToValueAtTime", 0.14, now+n.start+0.018)
		ng.Get("gain").Call("exponentialRampToValueAtTime", 0.0001, now+n.start+n.dur)
		osc.Call("connect", ng)
		ng.Call("connect", gain)
		osc.Call("start", now+n.start)
		osc.Call("stop", now+n.start+n.dur+0.02)
	}
}

// installAppletBridge listens for structured postMessage requests emitted by
// sandboxed inline applets (<iframe sandbox="allow-scripts">), handling
// window.inklingNotify(title, message) and window.inklingAction(name, payload)
// without ever relaxing iframe sandbox isolation.
func installAppletBridge(
	onNotify func(title, message string),
	runAction func(action string, payload map[string]any) (map[string]any, error),
) func() {
	cb := js.FuncOf(func(_ js.Value, args []js.Value) any {
		if len(args) == 0 {
			return nil
		}
		ev := args[0]
		data := ev.Get("data")
		if data.Type() != js.TypeObject || data.IsNull() || !data.Get("__inkling").Truthy() {
			return nil
		}
		msgType := data.Get("type").String()
		switch msgType {
		case "hello":
			// A freshly loaded applet asks for the page's look.
			postAppletTheme(ev.Get("source"))
		case "size":
			sizeAppletFrame(ev.Get("source"), data.Get("height"))
		case "notify":
			title := data.Get("title").String()
			message := data.Get("message").String()
			playWakeChime("send")
			browserNotify(title, message)
			if onNotify != nil {
				onNotify(title, message)
			}
		case "action":
			reqID := data.Get("reqId").String()
			actionName := strings.TrimSpace(data.Get("action").String())
			source := ev.Get("source")
			payload := map[string]any{}
			if rawP := data.Get("payload"); rawP.Truthy() && rawP.Type() == js.TypeObject {
				if rawJSON := js.Global().Get("JSON").Call("stringify", rawP); rawJSON.Type() == js.TypeString {
					_ = json.Unmarshal([]byte(rawJSON.String()), &payload)
				}
			}
			go func() {
				reply := map[string]any{
					"__inkling": true,
					"type":      "action_result",
					"reqId":     reqID,
				}
				if actionName == "" || runAction == nil {
					reply["ok"] = false
					reply["error"] = "No action handler configured."
				} else {
					res, err := runAction(actionName, payload)
					if err != nil {
						reply["ok"] = false
						reply["error"] = err.Error()
					} else {
						okVal := true
						if b, has := res["ok"].(bool); has {
							okVal = b
						}
						reply["ok"] = okVal
						reply["result"] = res
						if errStr, has := res["error"].(string); has && errStr != "" {
							reply["error"] = errStr
						}
					}
				}
				if source.Truthy() {
					if rawReply, err := json.Marshal(reply); err == nil {
						jsReply := js.Global().Get("JSON").Call("parse", string(rawReply))
						source.Call("postMessage", jsReply, "*")
					}
				}
			}()
		}
		return nil
	})
	js.Global().Get("window").Call("addEventListener", "message", cb)
	return func() {
		js.Global().Get("window").Call("removeEventListener", "message", cb)
		cb.Release()
	}
}

// focusElementWhenReady focuses an element, retrying briefly while it is still
// inert or detached (e.g. right after a modal closes and re-enables the shell).
func focusElementWhenReady(id string) {
	go func() {
		for i := 0; i < 20; i++ {
			doc := js.Global().Get("document")
			el := doc.Call("getElementById", id)
			if !el.IsNull() && !el.IsUndefined() && !el.Call("closest", "[inert]").Truthy() {
				el.Call("focus")
				if doc.Get("activeElement").Equal(el) {
					return
				}
			}
			time.Sleep(50 * time.Millisecond)
		}
	}()
}
