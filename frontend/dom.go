//go:build js && wasm

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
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

func httpJSON(method, path string, body any, out any) error {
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
func fetchSSEStream(ctx context.Context, path string, payload any, onData func(jsonLine string) error) error {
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

// followToEnd scrolls a container to its end unless the reader scrolled it up
// since lastTop (their scroll event may not have been delivered yet). It
// returns the resulting offset and whether it followed.
func followToEnd(id string, lastTop float64) (top float64, followed bool) {
	el := js.Global().Get("document").Call("getElementById", id)
	if el.IsNull() || el.IsUndefined() {
		return lastTop, true
	}
	if top, gap := scrollMetrics(el); gap > 48 && top < lastTop-2 {
		return top, false
	}
	el.Set("scrollTop", el.Get("scrollHeight"))
	return el.Get("scrollTop").Float(), true
}

// hideBootScreen removes the pre-WASM loading screen.
func hideBootScreen() {
	if b := js.Global().Get("document").Call("getElementById", "boot-banner"); !b.IsNull() && !b.IsUndefined() {
		b.Set("hidden", true)
	}
}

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
				dataURL, err := readFileAsDataURL(f)
				if err == nil && dataURL != "" {
					out = append(out, domain.Attachment{
						ID:      makeID("img"),
						Kind:    "image",
						Name:    name,
						Ext:     ext,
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
