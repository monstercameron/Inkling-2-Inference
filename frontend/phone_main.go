//go:build js && wasm && inkling_phone

package main

import (
	"fmt"
	"strings"
	"sync"
	"syscall/js"
	"time"

	"inkling-studio/frontend/view"
)

func main() {
	doc := js.Global().Get("document")
	find := func(selector string) js.Value { return doc.Call("querySelector", selector) }
	mic, wake, status := find("#microphone"), find("#wake"), find("#voice-status")
	voice := NewVoiceController()
	voice.serverWakeFollowup = true
	var voiceError string
	voice.onUIChange = func(state VoiceUIState) {
		active := state.Phase != "idle"
		mic.Call("setAttribute", "aria-pressed", fmt.Sprint(active))
		wake.Call("setAttribute", "aria-pressed", fmt.Sprint(state.WakeMode != "off"))
		label := ""
		switch {
		case state.Phase == "connecting":
			label = "Connecting microphone…"
		case state.Phase == "finishing":
			label = "Finishing dictation…"
		case active:
			label = "Listening…"
		case state.WakeMode == "hearing":
			label = "Hearing speech…"
		case state.WakeMode == "triggered":
			label = "Listening for your request…"
		case state.WakeMode != "off":
			label = "Listening for “Computer”…"
		}
		if voiceError != "" {
			label = voiceError
		}
		status.Set("textContent", label)
	}
	voice.onError = func(msg view.Txt) {
		message := msg.Raw
		if ns, key, ok := strings.Cut(msg.Key, "."); ok {
			message = view.Bundle().Translate("en", ns, key, msg.Args, "en")
		}
		if msg.Key == "errors.micDenied" || msg.Key == "errors.wakeMicDenied" {
			message += " Check microphone access in Chrome’s site settings."
		}
		voiceError = message
		status.Set("textContent", message)
	}
	voice.onPromptSet = func(text string) { setElementValue("prompt", text) }
	voice.onSubmit = func(prompt string, _ bool) {
		form := find(".composer")
		if form.Truthy() {
			setElementValue("prompt", prompt)
			form.Call("requestSubmit")
		} else {
			status.Set("textContent", "Inkling is still replying. Try again when the reply finishes.")
		}
	}
	mic.Set("onclick", js.FuncOf(func(js.Value, []js.Value) any {
		voiceError = ""
		if !js.Global().Get("navigator").Get("mediaDevices").Truthy() {
			voice.onError(view.Msg("errors.micInsecure"))
			return nil
		}
		voice.ToggleDictation(getElementValue("prompt"))
		return nil
	}))
	wake.Set("onclick", js.FuncOf(func(js.Value, []js.Value) any {
		voiceError = ""
		voice.ToggleWakeListening()
		return nil
	}))
	// Replace the conversation and forms in place so a reply never tears down the microphone.
	var requests sync.Mutex
	update := func(path string, opts js.Value) {
		requests.Lock()
		defer requests.Unlock()
		if path == "/" && !find("form[action='/stop']").Truthy() {
			return
		}
		reply, err := awaitPromise(js.Global().Call("fetch", path, opts))
		if err != nil || !reply.Get("ok").Bool() {
			status.Set("textContent", "Couldn’t reach Inkling. Check the connection and try again.")
			return
		}
		body, err := awaitPromise(reply.Call("text"))
		if err != nil {
			status.Set("textContent", "Couldn’t read the reply. Refresh to reconnect.")
			return
		}
		next := js.Global().Get("DOMParser").New().Call("parseFromString", body, "text/html")
		if !next.Call("querySelector", "#chat-actions").Truthy() {
			js.Global().Get("location").Call("reload")
			return
		}
		for _, selector := range []string{"header", "main", "#chat-actions"} {
			find(selector).Call("replaceWith", next.Call("querySelector", selector))
		}
		mic.Set("disabled", !find("#prompt").Truthy())
		find("main").Set("scrollTop", find("main").Get("scrollHeight"))
	}
	doc.Call("addEventListener", "submit", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		form := event.Get("target")
		event.Call("preventDefault")
		params := js.Global().Get("URLSearchParams").New(js.Global().Get("FormData").New(form))
		opts := js.Global().Get("Object").New()
		opts.Set("method", "POST")
		opts.Set("body", params)
		go update(form.Call("getAttribute", "action").String(), opts)
		return nil
	}))
	mic.Set("disabled", !find("#prompt").Truthy())
	wake.Set("disabled", false)
	status.Set("textContent", "")
	for range time.Tick(1500 * time.Millisecond) {
		if find("form[action='/stop']").Truthy() {
			update("/", js.Undefined())
		}
	}
}
