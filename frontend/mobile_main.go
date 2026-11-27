//go:build js && wasm && inkling_mobile

// Inkling Remote: the standalone phone app (built with -tags inkling_mobile
// into mobile.wasm). Everything the user creates lives on the phone: threads,
// drafts and preferences are in localStorage. The app owns its connection to
// the laptop's Inkling Remote gateway: it probes health, backs off while the
// laptop is unreachable, reacts to the phone going on/offline or returning to
// the foreground, signs in with the laptop's code, and can start the Studio
// server. Chat turns, tools and voice reuse the Studio runtime.
package main

import (
	"bytes"
	"encoding/json"
	"io"
	"math/rand"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"syscall/js"
	"time"

	"github.com/monstercameron/GoWebComponents/v8/i18n"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/frontend/internal/draft"
	"inkling-studio/frontend/view"
	"inkling-studio/internal/domain"
	"inkling-studio/internal/l10n"
)

const (
	mThreadsKey   = "inkling-remote-threads-v1"
	mScrollKey    = "inkling-remote-scroll-v1"
	mLocaleKey    = "inkling-remote-locale"
	mThemeKey     = "inkling-remote-theme"
	mAutoSpeakKey = "inkling-remote-autospeak"
	mStatusPoll   = 3 * time.Second
)

var (
	mVoice  = NewVoiceController()
	mRunner = NewChatRunner()
)

// mobileDraft is a thread's unsent composer state while another is open.
type mobileDraft struct {
	Text        string
	Attachments []domain.Attachment
}

// mRequest is httpJSON that also reports the HTTP status (0 when the request
// never got an answer), which the connection manager needs.
func mRequest(method, path string, body, out any) (status int, resultErr error) {
	id := diagnosticID()
	defer func() {
		if resultErr != nil {
			clientFailure("http.failed", id)
		}
	}()
	var r io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return 0, err
		}
		r = bytes.NewReader(raw)
	}
	req, err := http.NewRequest(method, path, r)
	if err != nil {
		return 0, err
	}
	req.Header.Set("X-Request-ID", id)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(res.Body, 8<<20))
	if err != nil {
		return res.StatusCode, err
	}
	if res.StatusCode < 400 && out != nil && len(raw) > 0 {
		return res.StatusCode, json.Unmarshal(raw, out)
	}
	return res.StatusCode, nil
}

func networkOnline() bool {
	nav := js.Global().Get("navigator")
	return !nav.Truthy() || nav.Get("onLine").IsUndefined() || nav.Get("onLine").Bool()
}

func pageOrigin() string { return js.Global().Get("location").Get("origin").String() }

func metaContent(name string) string {
	el := js.Global().Get("document").Call("querySelector", `meta[name="`+name+`"]`)
	if !el.Truthy() {
		return ""
	}
	return el.Call("getAttribute", "content").String()
}

func mLoadThreads() []domain.Thread {
	out := domain.UnmarshalThreads(localStorageGet(mThreadsKey))
	kept := out[:0]
	for _, t := range out {
		if len(t.Messages) > 0 { // empty drafts are never listed
			kept = append(kept, t)
		}
	}
	return kept
}

func threadPreview(t domain.Thread) string {
	for i := len(t.Messages) - 1; i >= 0; i-- {
		m := t.Messages[i]
		if (m.Role == "user" || m.Role == "assistant") && !m.Error && strings.TrimSpace(m.Content) != "" {
			if s := domain.PreviewText(m.Content, 110); s != "" {
				return s
			}
		}
	}
	return ""
}

func modelVM(st domain.StudioStatus) view.ModelVM {
	m := view.ModelVM{State: st.State}
	if st.LoadProgress != nil {
		m.Stage, m.Percent = st.LoadProgress.Stage, st.LoadProgress.Percent
	}
	if st.GPUMemory != nil {
		m.HasGPU, m.GPUUsedGiB, m.GPUTotalGiB = true, st.GPUMemory.AllocatedGiB, st.GPUMemory.DedicatedGiB
	}
	if st.Error != nil {
		m.Error = *st.Error
	}
	return m
}

// MobileApp owns the phone app's state and its connection to the laptop.
func MobileApp() ui.Node {
	// ---- Preferences --------------------------------------------------------
	locale := i18n.UseLocale(i18n.LocaleOptions{
		SupportedLocales: l10n.Codes(), FallbackLocale: l10n.SourceLocale,
		PersistenceKey: mLocaleKey, DetectBrowser: true,
	})
	theme := useInitialState(func() string {
		initialTheme := localStorageGet(mThemeKey)
		if initialTheme != "dark" && initialTheme != "light" {
			initialTheme = "system"
		}
		return initialTheme
	})
	autoSpeak := useInitialState(func() bool { return localStorageGet(mAutoSpeakKey) == "1" })
	announcer := ui.UseAnnouncer()
	tx := func(full string, args ...view.Args) string {
		ns, key, _ := strings.Cut(full, ".")
		var a i18n.Arguments
		if len(args) > 0 {
			a = args[0]
		}
		return view.Bundle().Translate(locale.Get(), ns, key, a, l10n.SourceLocale)
	}

	// ---- Connection ---------------------------------------------------------
	conn := ui.UseState(view.ConnVM{State: domain.ConnChecking})
	retryAt := ui.UseRef(time.Time{})
	attempt := ui.UseRef(0)
	kick := ui.UseMemo(func() chan struct{} { return make(chan struct{}, 1) }, true)
	status := ui.UseState(domain.StudioStatus{State: view.ModelChecking})
	lastStatusJSON := ui.UseRef("")
	memorySummary := ui.UseRef("")

	// ---- Navigation & conversations -----------------------------------------
	screen := ui.UseState(view.ScreenChats)
	threads := useThreadList(mLoadThreads)
	currentID := ui.UseState("")
	pending := ui.UseRef(domain.Thread{}) // a new chat, listed once it has a message
	promptText := draft.UsePrompt(func(text string) bool { return text != "" })
	attachments := ui.UseState([]domain.Attachment(nil))
	drafts := ui.UseRef(map[string]mobileDraft{})
	syncRev := ui.UseRef(int64(0))
	syncInFlight := ui.UseRef(false)
	pendingDeletes := ui.UseRef(map[string]bool{})
	scrollAnchors := useScrollAnchors(mScrollKey)
	anchorSave := ui.UseRef((*time.Timer)(nil))
	chatStick := ui.UseRef(true)
	chatTop := ui.UseRef(0.0)

	// ---- Pairing, voice, notifications --------------------------------------
	pairCode := ui.UseState("")
	pairErr := ui.UseState(view.Txt{})
	pairBusy := ui.UseState(false)
	voiceUI := ui.UseState(VoiceUIState{Phase: "idle", WakeMode: "off"})
	toasts := ui.UseState([]view.ToastVM(nil))

	// ---- Helpers ------------------------------------------------------------
	dismissToast := func(id string) {
		cur := toasts.Get()
		next := make([]view.ToastVM, 0, len(cur))
		for _, t := range cur {
			if t.ID != id {
				next = append(next, t)
			}
		}
		toasts.Set(next)
	}
	pushToast := func(t view.ToastVM) {
		t.ID = makeID("toast")
		if t.Tone == "" {
			t.Tone = "info"
		}
		toasts.Set(append(append([]view.ToastVM(nil), toasts.Get()...), t))
		ttl := 5 * time.Second
		if t.OnAction != nil {
			ttl = 8 * time.Second
		}
		time.AfterFunc(ttl, func() { dismissToast(t.ID) })
	}
	probeSoon := func() {
		select {
		case kick <- struct{}{}:
		default:
		}
	}

	persist := func(next []domain.Thread) {
		var keep []domain.Thread
		for _, t := range next {
			if len(t.Messages) > 0 {
				keep = append(keep, t)
			}
		}
		raw, _ := domain.CompactThreadsForStorage(keep, domain.MaxStoredThreadBytes)
		localStorageSet(mThreadsKey, raw)
	}
	saveAnchors := func() {
		live := map[string]bool{}
		for _, t := range threads.Get() {
			live[t.ID] = true
		}
		localStorageSet(mScrollKey, domain.EncodeScrollAnchors(scrollAnchors.Get(), func(id string) bool { return live[id] }))
	}
	// noteAnchor records where the reader is in a thread (debounced writes).
	noteAnchor := func(threadID string, a domain.ScrollAnchor) {
		if threadID == "" || scrollAnchors.Get()[threadID] == a {
			return
		}
		scrollAnchors.Get()[threadID] = a
		if anchorSave.Get() == nil {
			anchorSave.Set(time.AfterFunc(400*time.Millisecond, func() {
				anchorSave.Set(nil)
				saveAnchors()
			}))
		}
	}
	findThread := func(id string) (domain.Thread, bool) {
		for _, t := range threads.Get() {
			if t.ID == id {
				return t, true
			}
		}
		if p := pending.Get(); p.ID == id && id != "" {
			return p, true
		}
		return domain.Thread{}, false
	}
	currentThread := func() domain.Thread {
		if t, ok := findThread(currentID.Get()); ok {
			return t
		}
		now := time.Now().UnixMilli()
		t := domain.Thread{ID: makeID("thread"), CreatedAt: now, UpdatedAt: now}
		pending.Set(t)
		currentID.Set(t.ID)
		return t
	}
	replaceThread := func(updated domain.Thread) []domain.Thread {
		cur := threads.Get()
		next := make([]domain.Thread, 0, len(cur)+1)
		found := false
		for _, t := range cur {
			if t.ID == updated.ID {
				next = append(next, updated)
				found = true
			} else {
				next = append(next, t)
			}
		}
		if !found {
			next = append([]domain.Thread{updated}, next...)
			if pending.Get().ID == updated.ID {
				pending.Set(domain.Thread{})
			}
		}
		return next
	}
	followScroll := func() {
		if !chatStick.Get() && isNearBottom(view.ChatScrollID, 160) {
			chatStick.Set(true)
		}
	}
	pushThread := func(t domain.Thread) {
		if t.ID == "" || len(t.Messages) == 0 {
			return
		}
		delete(pendingDeletes.Get(), t.ID)
		if conn.Get().State != domain.ConnOnline {
			return
		}
		go func() {
			var res domain.ThreadUpsertResponse
			if code, err := mRequest(http.MethodPut, "/api/threads/"+url.PathEscape(t.ID), t, &res); err == nil && code == http.StatusOK {
				if res.Rev > syncRev.Get() {
					syncRev.Set(res.Rev)
				}
			}
		}()
	}
	pushDeleteThread := func(id string) {
		if id == "" {
			return
		}
		pendingDeletes.Get()[id] = true
		if conn.Get().State != domain.ConnOnline {
			return
		}
		go func() {
			var res domain.ThreadDeleteResponse
			if code, err := mRequest(http.MethodDelete, "/api/threads/"+url.PathEscape(id), nil, &res); err == nil && code == http.StatusOK {
				delete(pendingDeletes.Get(), id)
				if res.Rev > syncRev.Get() {
					syncRev.Set(res.Rev)
				}
			}
		}()
	}
	upsert := func(t domain.Thread) {
		next := replaceThread(t)
		threads.Set(next)
		persist(next)
		pushThread(t)
		followScroll()
	}
	upsertLive := func(t domain.Thread) {
		threads.Set(replaceThread(t))
		followScroll()
	}
	patchThread := func(id string, fn func(*domain.Thread)) {
		t, ok := findThread(id)
		if !ok {
			return
		}
		t.Messages = append([]domain.ChatMessage(nil), t.Messages...)
		fn(&t)
		if now := time.Now().UnixMilli(); now > t.UpdatedAt {
			t.UpdatedAt = now
		}
		upsert(t)
	}
	displayTitle := func(t domain.Thread) string {
		if strings.TrimSpace(t.Title) == "" {
			return tx("app.untitled")
		}
		return t.Title
	}
	setPrompt := func(v string) {
		promptText.Set(v)
		setElementValue(view.ComposerInputID, v)
	}

	// Screens push browser history, so Android's back gesture leaves a chat.
	navigate := func(next string, push bool) {
		if screen.Get() == next {
			return
		}
		state := js.Global().Get("Object").New()
		state.Set("screen", next)
		if push {
			js.Global().Get("history").Call("pushState", state, "")
		} else {
			js.Global().Get("history").Call("replaceState", state, "")
		}
		screen.Set(next)
		js.Global().Get("window").Call("scrollTo", 0, 0)
	}
	openThread := func(id string) {
		if cur := currentID.Get(); cur != id {
			d := drafts.Get()
			if txt, atts := promptText.Get(), attachments.Get(); strings.TrimSpace(txt) != "" || len(atts) > 0 {
				d[cur] = mobileDraft{Text: txt, Attachments: atts}
			} else {
				delete(d, cur)
			}
			next := d[id]
			delete(d, id)
			setPrompt(next.Text)
			attachments.Set(next.Attachments)
			currentID.Set(id)
		}
		chatStick.Set(!scrollAnchors.Get()[id].Restores())
		navigate(view.ScreenChat, true)
	}
	newChat := func() {
		now := time.Now().UnixMilli()
		t := domain.Thread{ID: makeID("thread"), CreatedAt: now, UpdatedAt: now}
		pending.Set(t)
		openThread(t.ID)
		time.AfterFunc(60*time.Millisecond, func() { focusElement(view.ComposerInputID) })
	}

	// ---- Laptop status --------------------------------------------------------
	applyStatus := func(next domain.StudioStatus) {
		raw, _ := json.Marshal(next)
		if s := string(raw); s != lastStatusJSON.Get() {
			lastStatusJSON.Set(s)
			status.Set(next)
		}
	}
	refreshStatus := func() {
		go func() {
			var next domain.StudioStatus
			code, err := mRequest(http.MethodGet, "/api/status", nil, &next)
			switch {
			case err == nil && code == http.StatusOK:
				applyStatus(next)
			case code == http.StatusUnauthorized || code >= 500 || err != nil:
				probeSoon()
			}
		}()
	}
	loadMemories := func() {
		go func() {
			var res struct {
				Summary string `json:"summary"`
			}
			if code, err := mRequest(http.MethodGet, "/api/memory", nil, &res); err == nil && code == http.StatusOK {
				memorySummary.Set(res.Summary)
			}
		}()
	}
	applySyncedThreads := func(res domain.ThreadSyncResponse) {
		if res.Rev > syncRev.Get() {
			syncRev.Set(res.Rev)
		}
		if !res.Changed {
			return
		}
		cur := threads.Get()
		merged := domain.MergeSyncedThreads(cur, res.Threads, res.DeletedIDs, mRunner.RunningIDs(), false)
		if !domain.ThreadsEqual(cur, merged) {
			threads.Set(merged)
			persist(merged)
			if screen.Get() == view.ScreenChat {
				curID := currentID.Get()
				if curID != "" && pending.Get().ID != curID {
					found := false
					for _, t := range merged {
						if t.ID == curID {
							found = true
							break
						}
					}
					if !found {
						navigate(view.ScreenChats, false)
					}
				}
			}
		}
	}
	syncThreadsFull := func() {
		if conn.Get().State != domain.ConnOnline || syncInFlight.Get() {
			return
		}
		syncInFlight.Set(true)
		var delIDs []string
		for id := range pendingDeletes.Get() {
			delIDs = append(delIDs, id)
		}
		req := domain.ThreadSyncRequest{
			Threads:    domain.NonEmptyThreads(threads.Get()),
			DeletedIDs: delIDs,
			SinceRev:   syncRev.Get(),
		}
		go func() {
			defer syncInFlight.Set(false)
			var res domain.ThreadSyncResponse
			if code, err := mRequest(http.MethodPost, "/api/threads/sync", req, &res); err == nil && code == http.StatusOK {
				for _, id := range delIDs {
					delete(pendingDeletes.Get(), id)
				}
				applySyncedThreads(res)
			}
		}()
	}
	pollThreadSync := func() {
		if conn.Get().State != domain.ConnOnline || syncInFlight.Get() {
			return
		}
		if syncRev.Get() == 0 || len(pendingDeletes.Get()) > 0 {
			syncThreadsFull()
			return
		}
		syncInFlight.Set(true)
		rev := syncRev.Get()
		go func() {
			defer syncInFlight.Set(false)
			var res domain.ThreadSyncResponse
			if code, err := mRequest(http.MethodGet, "/api/threads?since_rev="+strconv.FormatInt(rev, 10), nil, &res); err == nil && code == http.StatusOK {
				applySyncedThreads(res)
			}
		}()
	}
	setConn := func(state domain.ConnState) {
		prev := conn.Get()
		next := view.ConnVM{State: state, Waking: prev.Waking}
		if state.Retrying() && !retryAt.Get().IsZero() {
			next.RetryInSec = int(time.Until(retryAt.Get()).Round(time.Second).Seconds())
		}
		if next != prev {
			conn.Set(next)
		}
		if prev.State != state {
			switch state {
			case domain.ConnOnline:
				refreshStatus()
				loadMemories()
				syncThreadsFull()
			case domain.ConnSignedOut:
				pairBusy.Set(false)
			}
		}
	}
	probe := func() domain.ConnState {
		var h domain.GatewayHealth
		code, err := mRequest(http.MethodGet, "/gateway/health", nil, &h)
		return domain.ClassifyConnection(domain.ConnProbe{NetworkOnline: networkOnline(), Reached: err == nil, StatusCode: code, Health: h})
	}
	wake := func(then func()) {
		if conn.Get().Waking {
			return
		}
		c := conn.Get()
		c.Waking = true
		conn.Set(c)
		go func() {
			code, err := mRequest(http.MethodPost, "/gateway/wake", map[string]any{}, nil)
			c := conn.Get()
			c.Waking = false
			conn.Set(c)
			if err != nil || code != http.StatusOK {
				pushToast(view.ToastVM{Tone: "error", Title: view.Msg("mobile.conn.laptopOffline")})
			} else if then != nil {
				then()
			}
			probeSoon()
		}()
	}

	// ---- Chat turns -----------------------------------------------------------
	composerOpts := func() domain.ComposerOptions {
		return domain.ComposerOptions{
			ReasoningEffort: "low", SearchEnabled: true, AppsEnabled: true, MCPEnabled: true,
			FSEnabled: false, BrowserEnabled: false, // laptop-only tools stay off remotely
			AutoSpeak: autoSpeak.Get(),
		}
	}
	startTurn := func(t domain.Thread) {
		mRunner.Run(t, status.Get(), composerOpts(), memorySummary.Get(), domain.BrowserState{}, mVoice, ChatCallbacks{
			OnThreadUpdate:     upsert,
			OnThreadLiveUpdate: upsertLive,
			OnThreadPatch:      patchThread,
			OnStatusSync:       refreshStatus,
			OnMemorySync:       loadMemories,
			OnVoiceChanged:     refreshStatus,
			OnNotify: func(title, msg string) {
				pushToast(view.ToastVM{Title: view.RawText(title), Message: view.RawText(msg)})
			},
			OnError: func(msg string) { pushToast(view.ToastVM{Tone: "error", Title: view.RawText(msg)}) },
		})
	}
	submit := func(textOverride string, cutOff bool) {
		raw := strings.TrimSpace(textOverride)
		if raw == "" {
			raw = strings.TrimSpace(getElementValue(view.ComposerInputID))
		}
		if raw == "" {
			raw = strings.TrimSpace(promptText.Get())
		}
		atts := attachments.Get()
		if raw == "" && len(atts) == 0 {
			return
		}
		state := conn.Get().State
		if !state.CanChat() {
			setPrompt(raw)
			pushToast(view.ToastVM{Tone: "error", Title: view.Msg("mobile.chat.offlineQueued")})
			probeSoon()
			return
		}
		t := currentThread()
		if cutOff {
			mVoice.StopSpeech()
			mRunner.Abort(t.ID)
		} else if mRunner.IsRunning(t.ID) {
			return
		}
		mVoice.StopSpeech()
		setPrompt("")
		attachments.Set(nil)
		t.Messages = append(t.Messages, domain.BuildUserMessage(makeID("user"), raw, atts))
		if len(t.Messages) == 1 && !t.TitleCustom {
			t.Title = domain.SanitizeTitle(raw)
		}
		t.UpdatedAt = time.Now().UnixMilli()
		upsert(t)
		chatStick.Set(true)
		if state == domain.ConnLaptopOffline {
			wake(func() { startTurn(t) })
			return
		}
		startTurn(t)
	}
	deleteThread := func(id string) {
		cur := threads.Get()
		idx := -1
		var removed domain.Thread
		kept := make([]domain.Thread, 0, len(cur))
		for i, t := range cur {
			if t.ID == id {
				idx, removed = i, t
				continue
			}
			kept = append(kept, t)
		}
		if idx < 0 {
			return
		}
		mRunner.Abort(id)
		threads.Set(kept)
		persist(kept)
		if len(removed.Messages) > 0 {
			pushDeleteThread(id)
		}
		pushToast(view.ToastVM{Tone: "success", Title: view.Msg("mobile.toast.chatDeleted"), ActionLabel: view.Msg("common.undo"),
			OnAction: func() {
				now := threads.Get()
				pos := idx
				if pos > len(now) {
					pos = len(now)
				}
				if ts := time.Now().UnixMilli(); ts > removed.UpdatedAt {
					removed.UpdatedAt = ts
				}
				restored := append(append(append([]domain.Thread(nil), now[:pos]...), removed), now[pos:]...)
				threads.Set(restored)
				persist(restored)
				pushThread(removed)
			}})
	}

	// ---- Voice controller bindings (refreshed each render) --------------------
	mVoice.serverWakeFollowup = true
	mVoice.onUIChange = func(next VoiceUIState) { voiceUI.Set(next) }
	mVoice.onPromptSet = setPrompt
	mVoice.onNotify = func(title, msg view.Txt) { pushToast(view.ToastVM{Title: title, Message: msg}) }
	mVoice.onError = func(msg view.Txt) {
		clientFailure("voice.failed", diagnosticID())
		pushToast(view.ToastVM{Tone: "error", Title: msg})
	}
	mVoice.onCutOff = func() { mRunner.Abort(currentID.Get()) }
	mVoice.onSubmit = func(txt string, cutOff bool) {
		if screen.Get() != view.ScreenChat {
			newChat()
		}
		submit(txt, cutOff)
	}
	mVoice.getProfile = func() domain.VoiceProfile {
		st := status.Get()
		var vs *domain.VoiceSettings
		if st.Settings != nil {
			vs = &st.Settings.Voice
		}
		return domain.ActiveVoiceProfile(vs, st.Voice, false)
	}
	mVoice.getWakeWord = func() string {
		st := status.Get()
		if st.Settings != nil && st.Settings.Voice.WakeWord != "" {
			return st.Settings.Voice.WakeWord
		}
		if st.Voice.Wake.WakeWord != "" {
			return st.Voice.Wake.WakeWord
		}
		return "Computer"
	}
	mVoice.getWakeSens = func() float64 {
		if st := status.Get(); st.Settings != nil && st.Settings.Voice.WakeSensitivity > 0 {
			return st.Settings.Voice.WakeSensitivity
		}
		return 0.35
	}
	mVoice.getAutoSend = func() bool { st := status.Get(); return st.Settings != nil && st.Settings.Voice.AutoSendVoice }
	mVoice.getFillers = func() bool { st := status.Get(); return st.Settings == nil || st.Settings.Voice.ThinkingFillers }

	// ---- Lifecycle --------------------------------------------------------------
	ui.UseEffect(func() func() {
		hideBootScreen()
		state := js.Global().Get("Object").New()
		state.Set("screen", view.ScreenChats)
		js.Global().Get("history").Call("replaceState", state, "")
		done := make(chan struct{})

		// Connection manager: probe, settle, back off, and wake early on
		// network/foreground changes or an explicit retry.
		go func() {
			for {
				st := probe()
				var wait time.Duration
				if st.Retrying() {
					wait = domain.ReconnectDelay(attempt.Get(), rand.Float64())
					attempt.Set(attempt.Get() + 1)
					retryAt.Set(time.Now().Add(wait))
				} else {
					attempt.Set(0)
					retryAt.Set(time.Time{})
					wait = domain.HealthPollInterval(st)
				}
				setConn(st)
				select {
				case <-done:
					return
				case <-kick:
				case <-time.After(wait):
				}
			}
		}()
		// While online: model status for the header, settings and load progress;
		// while retrying: a one-second countdown for the banner.
		go func() {
			lastStatus := time.Time{}
			tick := time.NewTicker(time.Second)
			defer tick.Stop()
			for {
				select {
				case <-done:
					return
				case <-tick.C:
				}
				c := conn.Get()
				switch {
				case c.State == domain.ConnOnline && time.Since(lastStatus) >= mStatusPoll:
					lastStatus = time.Now()
					refreshStatus()
					pollThreadSync()
				case c.State.Retrying() && !retryAt.Get().IsZero():
					if n := int(time.Until(retryAt.Get()).Round(time.Second).Seconds()); n != c.RetryInSec && n >= 0 {
						c.RetryInSec = n
						conn.Set(c)
					}
				}
			}
		}()

		onlineCb := js.FuncOf(func(js.Value, []js.Value) any { attempt.Set(0); probeSoon(); return nil })
		visibleCb := js.FuncOf(func(js.Value, []js.Value) any {
			if js.Global().Get("document").Get("visibilityState").String() == "visible" {
				attempt.Set(0)
				probeSoon()
				if conn.Get().State == domain.ConnOnline {
					pollThreadSync()
				}
			} else {
				persist(threads.Get())
				saveAnchors()
			}
			return nil
		})
		popCb := js.FuncOf(func(_ js.Value, args []js.Value) any {
			next := view.ScreenChats
			if len(args) > 0 {
				if st := args[0].Get("state"); st.Truthy() && st.Get("screen").Truthy() {
					next = st.Get("screen").String()
				}
			}
			screen.Set(next)
			return nil
		})
		pageHideCb := js.FuncOf(func(js.Value, []js.Value) any {
			persist(threads.Get())
			saveAnchors()
			mVoice.StopSpeech()
			mVoice.CancelDictation(false)
			mVoice.StopWakeListening()
			return nil
		})
		chatScrollCb := js.FuncOf(func(_ js.Value, args []js.Value) any {
			if len(args) == 0 {
				return nil
			}
			el := args[0].Get("target")
			if !el.Truthy() || el.Get("id").String() != view.ChatScrollID {
				return nil
			}
			top, gap := scrollMetrics(el)
			if gap <= 48 {
				chatStick.Set(true)
			} else if top < chatTop.Get()-2 {
				chatStick.Set(false)
			}
			chatTop.Set(top)
			return nil
		})
		win, doc := js.Global().Get("window"), js.Global().Get("document")
		win.Call("addEventListener", "online", onlineCb)
		win.Call("addEventListener", "offline", onlineCb)
		win.Call("addEventListener", "popstate", popCb)
		win.Call("addEventListener", "pagehide", pageHideCb)
		doc.Call("addEventListener", "visibilitychange", visibleCb)
		doc.Call("addEventListener", "scroll", chatScrollCb, true)
		stopReaderWatch := watchReaderScroll(view.ChatScrollID, func() { chatStick.Set(false) })
		stopAppletBridge := installAppletBridge(
			func(title, msg string) {
				pushToast(view.ToastVM{Title: view.RawText(title), Message: view.RawText(msg)})
			},
			func(action string, payload map[string]any) (map[string]any, error) {
				if conn.Get().State != domain.ConnOnline {
					return map[string]any{"ok": false, "error": "Laptop offline"}, nil
				}
				var res map[string]any
				code, err := mRequest(http.MethodPost, "/api/applets/actions/"+url.PathEscape(action)+"/run", map[string]any{"payload": payload}, &res)
				if err != nil {
					return nil, err
				}
				if code >= 400 {
					return map[string]any{"ok": false, "error": "HTTP " + strconv.Itoa(code)}, nil
				}
				return res, nil
			},
		)
		return func() {
			close(done)
			win.Call("removeEventListener", "online", onlineCb)
			win.Call("removeEventListener", "offline", onlineCb)
			win.Call("removeEventListener", "popstate", popCb)
			win.Call("removeEventListener", "pagehide", pageHideCb)
			doc.Call("removeEventListener", "visibilitychange", visibleCb)
			doc.Call("removeEventListener", "scroll", chatScrollCb, true)
			stopReaderWatch()
			stopAppletBridge()
			for _, f := range []js.Func{onlineCb, visibleCb, popCb, pageHideCb, chatScrollCb} {
				f.Release()
			}
		}
	}, true)

	ui.UseEffect(func() func() {
		applyDocumentPrefs(locale.Get(), string(i18n.DirectionForLocale(locale.Get())), theme.Get(), "system")
		return nil
	}, locale.Get(), theme.Get())

	// Keep a followed transcript pinned to its end after every commit.
	ui.UseLayoutEffect(func() func() {
		if chatStick.Get() && screen.Get() == view.ScreenChat {
			top, followed := followToEnd(view.ChatScrollID, chatTop.Get())
			chatTop.Set(top)
			if !followed {
				chatStick.Set(false)
			}
		}
		return nil
	})

	// ---- View model -----------------------------------------------------------
	st := status.Get()
	c := conn.Get()
	effective := screen.Get()
	if c.State == domain.ConnSignedOut {
		effective = view.ScreenPair
	}
	active := domain.Thread{}
	if t, ok := findThread(currentID.Get()); ok {
		active = t
	}
	running := active.ID != "" && mRunner.IsRunning(active.ID)
	now := time.Now().UnixMilli()
	turns := threads.useTurns(active, effective == view.ScreenChat, running)
	var rows []view.MobileThreadVM
	if effective != view.ScreenChat && effective != view.ScreenSettings && effective != view.ScreenPair {
		for _, t := range threads.Get() {
			if t.Archived || len(t.Messages) == 0 {
				continue
			}
			rows = append(rows, view.MobileThreadVM{ID: t.ID, Title: displayTitle(t), Preview: threadPreview(t), UpdatedAt: t.UpdatedAt, Running: mRunner.IsRunning(t.ID)})
		}
	}
	vui := voiceUI.Get()
	voiceVM := view.VoiceVM{
		Phase: vui.Phase, Label: vui.Label, Detail: vui.Detail, ElapsedSec: vui.ElapsedSec,
		CooldownActive: vui.CooldownActive, CooldownProgress: vui.CooldownProgress, CooldownImminent: vui.CooldownImminent,
		AudioDucked: vui.AudioDucked, WakeMode: vui.WakeMode, SpeakingMsgID: vui.SpeakingMsgID, SpeakingDucked: vui.SpeakingDucked,
	}
	var origin, version string
	if effective == view.ScreenSettings {
		origin, version = pageOrigin(), metaContent("inkling-version")
	}
	model := modelVM(st)
	hour := time.Now().Hour()
	greeting := "evening"
	if hour >= 5 && hour < 12 {
		greeting = "morning"
	} else if hour >= 12 && hour < 18 {
		greeting = "afternoon"
	}
	loadModel := func() {
		go func() {
			_, _ = mRequest(http.MethodPost, "/api/model/load", map[string]any{}, nil)
			refreshStatus()
		}()
	}

	// addAttachments takes picked files and photos (already scaled down for
	// the trip to the laptop) into the composer, within the image limit.
	addAttachments := func(incoming []domain.Attachment) {
		merged, dropped := domain.MergeAttachments(attachments.Get(), incoming)
		attachments.Set(merged)
		if dropped > 0 {
			pushToast(view.ToastVM{Title: view.Msg("toast.imageLimit"),
				Message: view.Msg("toast.imageLimitBody", view.Args{"max": domain.MaxImageAttachments, "skipped": dropped})})
		}
	}

	return draft.Provide(promptText, view.MobileRoot(view.MobileRootProps{
		Locale: locale,
		App: view.MobileProps{
			Screen:    effective,
			Prefs:     view.Preferences{Locale: locale.Get(), Theme: theme.Get(), Motion: "system"},
			Conn:      c,
			Announcer: announcer.Region(),
			Pair: view.PairVM{
				Code: pairCode.Get(), Error: pairErr.Get(), Busy: pairBusy.Get(),
				OnInput: func(v string) {
					pairCode.Set(v)
					if !pairErr.Get().IsZero() {
						pairErr.Set(view.Txt{})
					}
				},
				OnSubmit: func() {
					code := domain.NormalizePairingCode(pairCode.Get())
					if !domain.ValidPairingCode(code) {
						return
					}
					pairBusy.Set(true)
					go func() {
						status, err := mRequest(http.MethodPost, "/gateway/pair", map[string]string{"code": code}, nil)
						pairBusy.Set(false)
						switch {
						case err != nil || status >= 500:
							pairErr.Set(view.Msg("mobile.pair.unreachable"))
						case status == http.StatusTooManyRequests:
							pairErr.Set(view.Msg("mobile.pair.rateLimited"))
						case status != http.StatusOK:
							pairErr.Set(view.Msg("mobile.pair.wrong"))
						default:
							pairCode.Set("")
							attempt.Set(0)
							navigate(view.ScreenChats, false)
							probeSoon()
						}
					}()
				},
			},
			Threads:   rows,
			Now:       now,
			ChatTitle: displayTitle(active),
			Chat: view.ChatProps{
				ThreadID: active.ID, Anchor: scrollAnchors.Get()[active.ID],
				OnAnchor: func(a domain.ScrollAnchor) { noteAnchor(active.ID, a) },
				Turns:    turns, Running: running, Model: model, Voice: voiceVM,
				TTSAvailable: st.Voice.TTS.Available, Greeting: greeting,
				OnQuickStart: func(prompt string) { setPrompt(prompt); focusElement(view.ComposerInputID) },
				OnLoadModel:  loadModel,
				OnCopy: func(text string) bool {
					if !copyToClipboard(text) {
						pushToast(view.ToastVM{Tone: "error", Title: view.Msg("toast.copyFailed"), Message: view.Msg("toast.copyFailedBody")})
						return false
					}
					announcer.Polite(tx("announce.copied"))
					return true
				},
				OnRetry: func(id string) {
					if !conn.Get().State.CanChat() {
						return
					}
					t := currentThread()
					if trimmed, ok := domain.TrimMessagesForRetry(t.Messages, id); ok {
						t.Messages = trimmed
						t.UpdatedAt = time.Now().UnixMilli()
						upsert(t)
						startTurn(t)
					}
				},
				OnFork: func(id string) {
					if forked, ok := domain.ForkThreadAt(currentThread(), id, makeID("thread"), time.Now().UnixMilli()); ok {
						upsert(forked)
						openThread(forked.ID)
					}
				},
				OnSpeak: func(id string) {
					t := currentThread()
					for _, turn := range domain.GroupMessagesForRender(t.Messages) {
						if turn.Anchor.ID == id {
							threadID := t.ID
							mVoice.SpeakFullMessage(id, turn.Content, func(msgID string, sec float64, eng string) {
								patchThread(threadID, func(cur *domain.Thread) {
									for i := range cur.Messages {
										if cur.Messages[i].ID == msgID {
											cur.Messages[i].Metrics = domain.WithTTSMetrics(cur.Messages[i].Metrics, sec, eng)
											return
										}
									}
								})
							})
							return
						}
					}
				},
				LoadPreset: func(name string, done func(string, error)) {
					go func() {
						var res struct {
							HTML string `json:"html"`
						}
						_, err := mRequest(http.MethodGet, "/api/applets/preset/"+name, nil, &res)
						done(res.HTML, err)
					}()
				},
			},
			Composer: view.MobileComposerVM{
				Text: promptText.Get(), Attachments: attachments.Get(), Running: running,
				CanSend: c.State.CanChat(), STTAvailable: st.Voice.STT.Available, ModelState: st.State, Voice: voiceVM,
				OnInput:  func(v string) { promptText.Set(v) },
				OnSubmit: func() { submit("", false) },
				OnStop: func() {
					mRunner.Abort(currentID.Get())
					mVoice.StopSpeech()
				},
				OnMic:        func() { mVoice.ToggleDictation(promptText.Get()) },
				OnAttach:     func() { triggerHiddenFileInput("gwc-file-picker") },
				OnTakePhoto:  func() { triggerHiddenFileInput(CameraInputID) },
				OnPickPhotos: func() { triggerHiddenFileInput(PhotoInputID) },
				OnRemoveAttach: func(id string) {
					var kept []domain.Attachment
					for _, a := range attachments.Get() {
						if a.ID != id {
							kept = append(kept, a)
						}
					}
					attachments.Set(kept)
				},
			},
			Settings: view.MobileSettingsVM{
				Model: model, Origin: origin, Version: version,
				AutoSpeak: autoSpeak.Get(), TTSAvailable: st.Voice.TTS.Available,
				WakeAvailable: st.Voice.Wake.Available, WakeOn: vui.WakeMode != "" && vui.WakeMode != "off", WakeWord: mVoice.getWakeWord(),
				OnAutoSpeak: func(on bool) {
					autoSpeak.Set(on)
					localStorageSet(mAutoSpeakKey, map[bool]string{true: "1", false: "0"}[on])
				},
				OnWake:      func() { mVoice.ToggleWakeListening() },
				OnLoadModel: loadModel,
				OnUnloadModel: func() {
					go func() {
						_, _ = mRequest(http.MethodPost, "/api/model/unload", map[string]any{}, nil)
						refreshStatus()
					}()
				},
				OnSignOut: func() {
					go func() {
						_, _ = mRequest(http.MethodPost, "/gateway/sign-out", map[string]any{}, nil)
						mVoice.StopWakeListening()
						mVoice.StopSpeech()
						pushToast(view.ToastVM{Title: view.Msg("mobile.toast.signedOut")})
						probeSoon()
					}()
				},
				OnTheme: func(v string) {
					theme.Set(v)
					localStorageSet(mThemeKey, v)
				},
				OnLocale: func(v string) { locale.Set(v) },
			},
			FilePicker: ui.Fragment(
				filePicker(addAttachments),
				photoPicker(PhotoInputID, false, addAttachments),
				photoPicker(CameraInputID, true, addAttachments),
			),
			Toasts: toasts.Get(),
			OnNav:  func(next string) { navigate(next, false) },
			OnBack: func() { js.Global().Get("history").Call("back") },
			OnOpen: openThread,
			OnNewChat: func() {
				newChat()
			},
			OnDelete:    deleteThread,
			OnRetry:     func() { attempt.Set(0); probeSoon() },
			OnWake:      func() { wake(nil) },
			OnDismissTo: dismissToast,
		},
	}))
}

func main() {
	ui.Render(ui.CreateElement(MobileApp), "#app")
	select {}
}
