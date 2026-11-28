//go:build js && wasm && !inkling_mobile

// Inkling Studio — GoWebComponents v8 (Go + WebAssembly) desktop & web client.
//
// This file is the application host: it owns state, backend I/O and browser
// integration, and maps them onto the pure presentation layer in
// frontend/view (natively testable for accessibility and i18n). Domain rules
// live in internal/domain; translations live in internal/l10n.
package main

import (
	"bytes"
	"encoding/json"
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
	storageThreadsKey   = "inkling-studio-gwc-threads-v1"
	storageScrollKey    = "inkling-studio-scroll-v1"
	storageAutoSpeakKey = "inkling-studio-auto-speak"
	storageDialogKey    = "inkling-studio-dialog-mode"
	storageLocaleKey    = "inkling-studio-locale"
	storageThemeKey     = "inkling-studio-theme"
	storageMotionKey    = "inkling-studio-motion"

	// legacyDefaultTitle is the English placeholder stored by earlier builds;
	// it is displayed through the localized "untitled" string instead.
	legacyDefaultTitle = "New conversation"
	narrowQuery        = "(max-width: 860px)"
	// overlayPanelQuery matches widths where the browser panel overlays the chat.
	overlayPanelQuery = "(max-width: 1100px)"
	// autoLoadRetryAfter throttles typing-triggered reload attempts after a failed load.
	autoLoadRetryAfter = 15 * time.Second
)

var (
	sharedVoice  = NewVoiceController()
	sharedRunner = NewChatRunner()
)

// composerDraft is a thread's unsent composer state while another thread is open.
type composerDraft struct {
	Text        string
	Attachments []domain.Attachment
}

func newEmptyThread() domain.Thread {
	now := time.Now().UnixMilli()
	return domain.Thread{ID: makeID("thread"), CreatedAt: now, UpdatedAt: now}
}

func loadInitialThreads() []domain.Thread {
	loaded := domain.UnmarshalThreads(localStorageGet(storageThreadsKey))
	if len(loaded) == 0 {
		return []domain.Thread{newEmptyThread()}
	}
	return loaded
}

func storedChoice(key, fallback string, allowed ...string) string {
	v := localStorageGet(key)
	for _, a := range allowed {
		if v == a {
			return v
		}
	}
	return fallback
}

func matchesMedia(query string) bool {
	mm := js.Global().Get("matchMedia")
	if mm.IsUndefined() || mm.IsNull() {
		return false
	}
	return js.Global().Call("matchMedia", query).Get("matches").Bool()
}

func greetingForHour(h int) string {
	switch {
	case h >= 5 && h < 12:
		return "morning"
	case h >= 12 && h < 18:
		return "afternoon"
	}
	return "evening"
}

// App owns client state and wires it to the views.
func App() ui.Node {
	// ---- Preferences (client-only) ----------------------------------------
	locale := i18n.UseLocale(i18n.LocaleOptions{
		SupportedLocales: l10n.Codes(),
		FallbackLocale:   l10n.SourceLocale,
		PersistenceKey:   storageLocaleKey,
		DetectBrowser:    true,
	})
	theme := useInitialState(func() string { return storedChoice(storageThemeKey, "system", "system", "dark", "light") })
	motion := useInitialState(func() string { return storedChoice(storageMotionKey, "system", "system", "reduce") })
	narrow := ui.UseMediaQuery(narrowQuery)
	announcer := ui.UseAnnouncer()

	tx := func(full string, args ...view.Args) string {
		ns, key, _ := strings.Cut(full, ".")
		var a i18n.Arguments
		if len(args) > 0 {
			a = args[0]
		}
		return view.Bundle().Translate(locale.Get(), ns, key, a, l10n.SourceLocale)
	}

	// ---- Workspace state -------------------------------------------------
	threads := useThreadList(loadInitialThreads)
	currentThreadID := ui.UseState(threads.Get()[0].ID)
	sidebarOpen := useInitialState(func() bool { return !matchesMedia(narrowQuery) })
	sidebarOpenedAt := ui.UseRef(time.Time{})
	archivedOpen := ui.UseState(false)
	threadFilter := ui.UseState("")
	renamingID := ui.UseState("")
	renameText := ui.UseState("")

	status := ui.UseState(domain.StudioStatus{State: view.ModelChecking})
	lastStatusJSON := ui.UseRef("")
	autoLoadRequested := ui.UseRef(false)
	autoLoadAt := ui.UseRef(time.Time{})
	browserOpenedAt := ui.UseRef(time.Time{})
	// chatStick: the transcript follows new content until the reader scrolls
	// up, and resumes once they return to the end (see the scroll listener).
	// scrollAnchors: where the reader was in each thread (persisted), so a
	// thread reopens where it was left instead of at the top or the end.
	scrollAnchors := useScrollAnchors(storageScrollKey)
	anchorSave := ui.UseRef((*time.Timer)(nil))
	chatStick := ui.UseRef(!scrollAnchors.Get()[currentThreadID.Get()].Restores())
	chatTop := ui.UseRef(0.0)
	// drafts holds each thread's unsent composer text and attachments while
	// another thread is open, so nothing leaks into the wrong conversation.
	drafts := ui.UseRef(map[string]composerDraft{})
	syncRev := ui.UseRef(int64(0))
	syncInFlight := ui.UseRef(false)
	pendingDeletes := ui.UseRef(map[string]bool{})
	rtInfo := ui.UseState(domain.RuntimeInfo{Mode: "web", BackendURL: "http://127.0.0.1:8297", MCPURL: "http://127.0.0.1:8297/mcp"})
	busy := ui.UseState(view.Txt{})
	errMsg := ui.UseState(view.Txt{})
	toasts := ui.UseState([]view.ToastVM(nil))

	promptText := draft.UsePrompt(func(text string) bool { return strings.TrimSpace(text) != "" })
	promptHistory := ui.UseState([]string(nil))
	historyIdx := ui.UseRef(-1)
	historyDraft := ui.UseRef("")
	attachments := ui.UseState([]domain.Attachment(nil))
	composerOpts := useInitialState(func() domain.ComposerOptions {
		return domain.ComposerOptions{
			ReasoningEffort: "low",
			BrowserEnabled:  true,
			SearchEnabled:   true,
			FSEnabled:       true,
			AppsEnabled:     true,
			MCPEnabled:      true,
			AutoSpeak:       localStorageGet(storageAutoSpeakKey) == "1",
			DialogMode:      localStorageGet(storageDialogKey) == "1",
		}
	})
	voiceUI := ui.UseState(VoiceUIState{Phase: "idle", WakeMode: "off"})

	activeView := ui.UseState("chat")
	settingsOpen := ui.UseState(false)
	settingsTab := ui.UseState("appearance")
	settingsDraft := ui.UseState(domain.Settings{})
	settingsInitialized := ui.UseState(false)
	mcpText := ui.UseState("[]")
	memories := ui.UseState([]domain.MemoryItem(nil))
	memorySummary := ui.UseState("")

	browserOpen := ui.UseState(false)
	browserState := ui.UseState(domain.BrowserState{})
	browserURLInput := ui.UseState("")
	browserTab := ui.UseState("page")
	browserInspector := ui.UseState("")
	browserConsoleExpr := ui.UseState("")
	browserShotRev := ui.UseState(1)
	browserScrollPending := ui.UseRef(0)
	browserScrollTimer := ui.UseRef((*time.Timer)(nil))

	deckQuery := ui.UseState("")
	deckHits := ui.UseState([]domain.SearchHit(nil))
	deckBusy := ui.UseState(false)

	// ---- Helpers -----------------------------------------------------------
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

	// Persist structural changes; storage is compacted (and failures contained)
	// so a full quota can never crash the runtime.
	persist := func(next []domain.Thread) {
		raw, _ := domain.CompactThreadsForStorage(next, domain.MaxStoredThreadBytes)
		localStorageSet(storageThreadsKey, raw)
	}
	saveThreads := func(next []domain.Thread) {
		threads.Set(next)
		persist(next)
	}
	replaceThread := func(updated domain.Thread) []domain.Thread {
		cur := threads.Get()
		next := make([]domain.Thread, len(cur))
		found := false
		for i, t := range cur {
			if t.ID == updated.ID {
				next[i] = updated
				found = true
			} else {
				next[i] = t
			}
		}
		if !found {
			next = append([]domain.Thread{updated}, next...)
		}
		return next
	}
	// Follow the transcript only when the reader is already near the end, so
	// scrolling back to read is never yanked away by streaming tokens.
	// The scroll itself happens after the commit (effect below), once the new
	// content is laid out; here we only decide whether to keep following.
	followScroll := func() {
		if !chatStick.Get() && isNearBottom(view.ChatScrollID, 160) {
			chatStick.Set(true)
		}
	}
	stickToEnd := func() {
		chatStick.Set(true)
		top, _ := followToEnd(view.ChatScrollID, 0)
		chatTop.Set(top)
	}
	pushThread := func(t domain.Thread) {
		if t.ID == "" || len(t.Messages) == 0 {
			return
		}
		delete(pendingDeletes.Get(), t.ID)
		go func() {
			var res domain.ThreadUpsertResponse
			if err := httpJSON(http.MethodPut, "/api/threads/"+url.PathEscape(t.ID), t, &res); err == nil {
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
		go func() {
			var res domain.ThreadDeleteResponse
			if err := httpJSON(http.MethodDelete, "/api/threads/"+url.PathEscape(id), nil, &res); err == nil {
				delete(pendingDeletes.Get(), id)
				if res.Rev > syncRev.Get() {
					syncRev.Set(res.Rev)
				}
			}
		}()
	}
	upsertThread := func(updated domain.Thread) {
		saveThreads(replaceThread(updated))
		pushThread(updated)
		followScroll()
	}
	// In-memory update while tokens stream; persisted on the final update.
	upsertThreadLive := func(updated domain.Thread) {
		threads.Set(replaceThread(updated))
		followScroll()
	}
	saveAnchors := func() {
		live := map[string]bool{}
		for _, t := range threads.Get() {
			live[t.ID] = true
		}
		localStorageSet(storageScrollKey, domain.EncodeScrollAnchors(scrollAnchors.Get(), func(id string) bool { return live[id] }))
	}
	// noteAnchor records the reader's position; storage writes are debounced
	// because scroll events arrive every frame.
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
		return domain.Thread{}, false
	}
	// patchThread edits the latest stored copy of a thread (late results such
	// as TTS timings or a refined title must never replace newer messages).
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
		saveThreads(replaceThread(t))
		pushThread(t)
	}
	findCurrentThread := func() domain.Thread {
		if t, ok := findThread(currentThreadID.Get()); ok {
			return t
		}
		if all := threads.Get(); len(all) > 0 {
			return all[0]
		}
		return newEmptyThread()
	}
	displayTitle := func(t domain.Thread) string {
		if strings.TrimSpace(t.Title) == "" || t.Title == legacyDefaultTitle {
			return tx("app.untitled")
		}
		return t.Title
	}
	setError := func(t view.Txt) { errMsg.Set(t) }
	setPrompt := func(val string) {
		promptText.Set(val)
		setElementValue(view.ComposerInputID, val)
	}
	focusComposer := func() {
		time.AfterFunc(40*time.Millisecond, func() { focusElement(view.ComposerInputID) })
	}
	// openThread makes id the current thread, parking the composer draft of
	// the thread being left and restoring the one being opened.
	openThread := func(id string) {
		cur := currentThreadID.Get()
		if cur == id {
			return
		}
		d := drafts.Get()
		if txt, atts := promptText.Get(), attachments.Get(); strings.TrimSpace(txt) != "" || len(atts) > 0 {
			d[cur] = composerDraft{Text: txt, Attachments: atts}
		} else {
			delete(d, cur)
		}
		next := d[id]
		delete(d, id)
		setPrompt(next.Text)
		attachments.Set(next.Attachments)
		historyIdx.Set(-1)
		currentThreadID.Set(id)
		chatStick.Set(!scrollAnchors.Get()[id].Restores())
	}

	applySyncedThreads := func(res domain.ThreadSyncResponse) {
		if res.Rev > syncRev.Get() {
			syncRev.Set(res.Rev)
		}
		if !res.Changed {
			return
		}
		cur := threads.Get()
		merged := domain.MergeSyncedThreads(cur, res.Threads, res.DeletedIDs, sharedRunner.RunningIDs(), true)
		if len(merged) == 0 {
			merged = []domain.Thread{newEmptyThread()}
		}
		if !domain.ThreadsEqual(cur, merged) {
			saveThreads(merged)
			curID := currentThreadID.Get()
			found := false
			for _, t := range merged {
				if t.ID == curID {
					found = true
					break
				}
			}
			if !found {
				openThread(merged[0].ID)
			}
		}
	}
	syncThreadsFull := func() {
		if syncInFlight.Get() {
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
			if err := httpJSON(http.MethodPost, "/api/threads/sync", req, &res); err == nil {
				for _, id := range delIDs {
					delete(pendingDeletes.Get(), id)
				}
				applySyncedThreads(res)
			}
		}()
	}
	pollThreadSync := func() {
		if syncInFlight.Get() {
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
			if err := httpJSON(http.MethodGet, "/api/threads?since_rev="+strconv.FormatInt(rev, 10), nil, &res); err == nil {
				applySyncedThreads(res)
			}
		}()
	}

	loadMemories := func() {
		go func() {
			var res struct {
				Items   []domain.MemoryItem `json:"items"`
				Summary string              `json:"summary"`
			}
			if err := httpJSON(http.MethodGet, "/api/memory", nil, &res); err == nil {
				memories.Set(res.Items)
				memorySummary.Set(res.Summary)
			}
		}()
	}

	// Only publish status when it actually changed: an unchanged poll must not
	// re-render the whole application every 2.5 seconds.
	applyStatus := func(next domain.StudioStatus) {
		raw, _ := json.Marshal(next)
		if s := string(raw); s != lastStatusJSON.Get() {
			lastStatusJSON.Set(s)
			status.Set(next)
		}
		if next.Settings != nil && !settingsInitialized.Get() {
			settingsDraft.Set(*next.Settings)
			mcpText.Set(formatMCPJSON(next.Settings.McpServers))
			settingsInitialized.Set(true)
			if next.Settings.Generation.ReasoningEffort != "" {
				co := composerOpts.Get()
				co.ReasoningEffort = next.Settings.Generation.ReasoningEffort
				composerOpts.Set(co)
			}
		} else if next.Settings != nil && !settingsOpen.Get() {
			// Keep voice switcher state synced with server-side changes (e.g. voice_set tool or another tab)
			// without overwriting unsaved edits while the Settings dialog is open.
			cur := settingsDraft.Get()
			if cur.Voice != next.Settings.Voice {
				cur.Voice = next.Settings.Voice
				settingsDraft.Set(cur)
			}
		}
	}
	refreshStatus := func() {
		go func() {
			var next domain.StudioStatus
			if err := httpJSON(http.MethodGet, "/api/status", nil, &next); err == nil {
				applyStatus(next)
			}
		}()
	}

	refreshBrowser := func() {
		go func() {
			var bs domain.BrowserState
			if err := httpJSON(http.MethodGet, "/api/browser/status", nil, &bs); err == nil {
				if bs.Open {
					bs.Message = bs.Title
					if bs.Message == "" {
						bs.Message = bs.URL
					}
					browserURLInput.Set(bs.URL)
				}
				browserState.Set(bs)
				browserShotRev.Set(browserShotRev.Get() + 1)
			}
		}()
	}

	// Keep the live shared-browser viewport fresh while the page tab is visible.
	ui.UseEffect(func() func() {
		if !browserOpen.Get() || !browserState.Get().Open || browserTab.Get() != "page" {
			return nil
		}
		done := make(chan struct{})
		go func() {
			tk := time.NewTicker(2 * time.Second)
			defer tk.Stop()
			for {
				select {
				case <-done:
					return
				case <-tk.C:
					var bs domain.BrowserState
					if err := httpJSON(http.MethodGet, "/api/browser/status", nil, &bs); err == nil {
						if bs.Open {
							bs.Message = bs.Title
							if bs.Message == "" {
								bs.Message = bs.URL
							}
							if bs.URL != browserState.Get().URL {
								browserURLInput.Set(bs.URL)
							}
						}
						browserState.Set(bs)
						if bs.Open {
							browserShotRev.Set(browserShotRev.Get() + 1)
						}
					}
				}
			}
		}()
		return func() { close(done) }
	}, browserOpen.Get(), browserState.Get().Open, browserTab.Get())

	doAction := func(busyKey, method, path string, body any, onOK func()) {
		busy.Set(view.Msg(busyKey))
		errMsg.Set(view.Txt{})
		go func() {
			defer busy.Set(view.Txt{})
			if err := httpJSON(method, path, body, nil); err != nil {
				setError(view.RawText(err.Error()))
			} else if onOK != nil {
				onOK()
			}
			refreshStatus()
		}()
	}

	// ---- Conversations ------------------------------------------------------
	startTurn := func(t domain.Thread) {
		sharedRunner.Run(t, status.Get(), composerOpts.Get(), memorySummary.Get(), browserState.Get(), sharedVoice, ChatCallbacks{
			OnThreadUpdate:     upsertThread,
			OnThreadLiveUpdate: upsertThreadLive,
			OnThreadPatch:      patchThread,
			OnBrowserOpen: func(bs domain.BrowserState) {
				if bs.Open && bs.Message == "" {
					bs.Message = bs.Title
					if bs.Message == "" {
						bs.Message = bs.URL
					}
				}
				browserOpen.Set(true)
				browserState.Set(bs)
				if bs.URL != "" {
					browserURLInput.Set(bs.URL)
				}
				browserShotRev.Set(browserShotRev.Get() + 1)
			},
			OnVoiceChanged: refreshStatus,
			OnStatusSync:   refreshStatus,
			OnMemorySync:   loadMemories,
			// Tool notifications originate from the model/tools and are shown verbatim.
			OnNotify: func(title, msg string) {
				pushToast(view.ToastVM{Title: view.RawText(title), Message: view.RawText(msg)})
			},
			OnError: func(msg string) { setError(view.RawText(msg)) },
		})
	}

	submitPrompt := func(textOverride string, cutOffFirst bool) {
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
		active := findCurrentThread()
		if cutOffFirst {
			sharedVoice.StopSpeech()
			sharedRunner.Abort(active.ID)
		} else if sharedRunner.IsRunning(active.ID) {
			return
		}
		sharedVoice.StopSpeech()
		errMsg.Set(view.Txt{})
		setPrompt("")
		attachments.Set(nil)
		historyIdx.Set(-1)
		promptHistory.Set(domain.PushPromptHistory(promptHistory.Get(), raw))

		active.Messages = append(active.Messages, domain.BuildUserMessage(makeID("user"), raw, atts))
		if len(active.Messages) == 1 && !active.TitleCustom {
			active.Title = domain.SanitizeTitle(raw)
		}
		active.UpdatedAt = time.Now().UnixMilli()
		upsertThread(active)
		stickToEnd()
		// The runner wakes the model first when it is asleep; the transcript
		// shows inline load progress instead of a blocking error.
		startTurn(active)
	}

	selectThread := func(id string) {
		openThread(id)
		activeView.Set("chat")
		if narrow {
			sidebarOpen.Set(false)
		}
		if t, ok := findThread(id); ok {
			announcer.Polite(tx("announce.threadSelected", view.Args{"title": displayTitle(t)}))
		}
		// No delayed scroll-to-bottom here: openThread set chatStick, and the
		// post-commit pin follows the new thread's end. A timer could fire
		// before the switch renders and scroll (and re-save) the old thread.
	}
	newThread := func() {
		t := newEmptyThread()
		saveThreads(append([]domain.Thread{t}, threads.Get()...))
		openThread(t.ID)
		activeView.Set("chat")
		if narrow {
			sidebarOpen.Set(false)
		}
		announcer.Polite(tx("announce.newThread"))
		focusComposer()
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
		sharedRunner.Abort(id)
		sharedRunner.CancelThreadReminders(id)
		if len(kept) == 0 {
			kept = []domain.Thread{newEmptyThread()}
		}
		saveThreads(kept)
		if len(removed.Messages) > 0 {
			pushDeleteThread(id)
		}
		if currentThreadID.Get() == id {
			openThread(kept[0].ID) // the deleted thread's draft comes back with Undo
		}
		pushToast(view.ToastVM{
			Tone: "success", Title: view.Msg("toast.threadDeleted"),
			ActionLabel: view.Msg("common.undo"),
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
				saveThreads(restored)
				pushThread(removed)
				openThread(removed.ID)
			},
		})
	}
	setArchived := func(id string, archived bool) {
		t, ok := findThread(id)
		if !ok {
			return
		}
		t.Archived = archived
		t.UpdatedAt = time.Now().UnixMilli()
		saveThreads(replaceThread(t))
		pushThread(t)
		if archived {
			pushToast(view.ToastVM{
				Tone: "success", Title: view.Msg("toast.threadArchived"),
				ActionLabel: view.Msg("common.undo"),
				OnAction: func() {
					if u, ok := findThread(id); ok {
						u.Archived = false
						u.UpdatedAt = time.Now().UnixMilli()
						saveThreads(replaceThread(u))
						pushThread(u)
					}
				},
			})
		}
	}

	// ---- Reminder delivery bindings (refreshed each render) -----------------
	showReminderToast := func(rem domain.ScheduledReminder) {
		toast := view.ToastVM{
			Title:   view.RawText(rem.Title),
			Message: view.RawText(rem.Message),
		}
		if currentThreadID.Get() != rem.ThreadID || activeView.Get() != "chat" {
			targetID := rem.ThreadID
			toast.ActionLabel = view.Msg("toast.openThread")
			toast.OnAction = func() { selectThread(targetID) }
		}
		pushToast(toast)
	}
	sharedRunner.SetOnReminderAlert(showReminderToast)
	sharedRunner.SetOnReminderFired(func(rem domain.ScheduledReminder, firedAt time.Time, alreadyAlerted bool) {
		if !alreadyAlerted {
			showReminderToast(rem)
		}
		t, ok := findThread(rem.ThreadID)
		if !ok {
			return
		}
		t.Messages = append([]domain.ChatMessage(nil), t.Messages...)
		t.Messages = append(t.Messages, domain.BuildReminderMessage(makeID("rem"), rem, firedAt))
		t.UpdatedAt = firedAt.UnixMilli()
		upsertThread(t)
		if currentThreadID.Get() == t.ID && activeView.Get() == "chat" {
			stickToEnd()
		}
		startTurn(t)
	})

	// ---- Voice controller bindings (refreshed each render) ------------------
	sharedVoice.onUIChange = func(next VoiceUIState) { voiceUI.Set(next) }
	sharedVoice.onPromptSet = func(txt string) { setPrompt(txt) }
	sharedVoice.onNotify = func(title, msg view.Txt) { pushToast(view.ToastVM{Title: title, Message: msg}) }
	sharedVoice.onError = func(msg view.Txt) { clientFailure("voice.failed", diagnosticID()); setError(msg) }
	sharedVoice.onCutOff = func() { sharedRunner.Abort(findCurrentThread().ID) }
	sharedVoice.onSubmit = func(txt string, cutOff bool) { submitPrompt(txt, cutOff) }
	sharedVoice.getProfile = func() domain.VoiceProfile {
		st := status.Get()
		var vs *domain.VoiceSettings
		if settingsInitialized.Get() {
			v := settingsDraft.Get().Voice
			vs = &v
		} else if st.Settings != nil {
			vs = &st.Settings.Voice
		}
		return domain.ActiveVoiceProfile(vs, st.Voice, composerOpts.Get().DialogMode)
	}
	sharedVoice.getWakeWord = func() string {
		if settingsInitialized.Get() && settingsDraft.Get().Voice.WakeWord != "" {
			return settingsDraft.Get().Voice.WakeWord
		}
		if w := status.Get().Voice.Wake.WakeWord; w != "" {
			return w
		}
		return "computer"
	}
	sharedVoice.getWakeSens = func() float64 {
		if settingsInitialized.Get() && settingsDraft.Get().Voice.WakeSensitivity > 0 {
			return settingsDraft.Get().Voice.WakeSensitivity
		}
		return 0.35
	}
	sharedVoice.getAutoSend = func() bool { return settingsInitialized.Get() && settingsDraft.Get().Voice.AutoSendVoice }
	sharedVoice.getFillers = func() bool { return !settingsInitialized.Get() || settingsDraft.Get().Voice.ThinkingFillers }

	// ---- Lifecycle ---------------------------------------------------------
	ui.UseEffect(func() func() {
		hideBootScreen()
		refreshStatus()
		loadMemories()
		syncThreadsFull()
		go func() {
			var info domain.RuntimeInfo
			if err := httpJSON(http.MethodGet, "/_gwc/runtime", nil, &info); err == nil && info.Mode != "" {
				rtInfo.Set(info)
			}
		}()

		escCb := js.FuncOf(func(this js.Value, args []js.Value) any {
			if len(args) == 0 || args[0].Get("key").String() != "Escape" || args[0].Get("defaultPrevented").Bool() {
				return nil
			}
			if voiceUI.Get().Phase != "idle" {
				args[0].Call("preventDefault")
				sharedVoice.CancelDictation(true)
			} else if matchesMedia(narrowQuery) && sidebarOpen.Get() && !settingsOpen.Get() {
				sidebarOpen.Set(false)
			} else if matchesMedia(overlayPanelQuery) && browserOpen.Get() && !settingsOpen.Get() {
				args[0].Call("preventDefault")
				browserOpen.Set(false)
			}
			return nil
		})
		js.Global().Get("document").Call("addEventListener", "keydown", escCb)

		pasteCb := js.FuncOf(func(this js.Value, args []js.Value) any {
			if len(args) == 0 {
				return nil
			}
			cd := args[0].Get("clipboardData")
			if cd.IsUndefined() || cd.IsNull() {
				return nil
			}
			files := cd.Get("files")
			if !files.IsUndefined() && !files.IsNull() && files.Get("length").Int() > 0 {
				readJSFileList(files, func(incoming []domain.Attachment) {
					merged, dropped := domain.MergeAttachments(attachments.Get(), incoming)
					attachments.Set(merged)
					if dropped > 0 {
						pushToast(view.ToastVM{Title: view.Msg("toast.imageLimit"),
							Message: view.Msg("toast.imageLimitBody", view.Args{"max": domain.MaxImageAttachments, "skipped": dropped})})
					}
				})
			}
			return nil
		})
		js.Global().Get("document").Call("addEventListener", "paste", pasteCb)

		// Follow the transcript unless the reader scrolled up; content growth
		// and a shrinking viewport (voice bar, dictation) fire no scroll
		// events, so they never switch following off.
		chatScrollCb := js.FuncOf(func(this js.Value, args []js.Value) any {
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
		js.Global().Get("document").Call("addEventListener", "scroll", chatScrollCb, true)
		stopReaderWatch := watchReaderScroll(view.ChatScrollID, func() { chatStick.Set(false) })
		stopAppletBridge := installAppletBridge(
			func(title, msg string) {
				pushToast(view.ToastVM{Title: view.RawText(title), Message: view.RawText(msg)})
			},
			func(action string, payload map[string]any) (map[string]any, error) {
				var res map[string]any
				err := httpJSON(http.MethodPost, "/api/applets/actions/"+url.PathEscape(action)+"/run", map[string]any{"payload": payload}, &res)
				return res, err
			},
		)

		// Window close: flush threads (a streaming reply may not have been
		// persisted yet) and release the mic, wake socket and speech. Hidden
		// tabs/minimised windows only flush, so the wake word keeps working
		// from the desktop tray.
		pageHideCb := js.FuncOf(func(this js.Value, args []js.Value) any {
			persist(threads.Get())
			saveAnchors()
			sharedVoice.StopSpeech()
			sharedVoice.CancelDictation(false)
			sharedVoice.StopWakeListening()
			return nil
		})
		visibilityCb := js.FuncOf(func(this js.Value, args []js.Value) any {
			if js.Global().Get("document").Get("visibilityState").String() == "hidden" {
				persist(threads.Get())
				saveAnchors()
			} else {
				pollThreadSync()
			}
			return nil
		})
		js.Global().Call("addEventListener", "pagehide", pageHideCb)
		js.Global().Get("document").Call("addEventListener", "visibilitychange", visibilityCb)

		done := make(chan struct{})
		go func() {
			ticker := time.NewTicker(2500 * time.Millisecond)
			defer ticker.Stop()
			for {
				select {
				case <-done:
					return
				case <-ticker.C:
					var next domain.StudioStatus
					if err := httpJSON(http.MethodGet, "/api/status", nil, &next); err == nil {
						applyStatus(next)
					}
					pollThreadSync()
				}
			}
		}()
		return func() {
			close(done)
			js.Global().Get("document").Call("removeEventListener", "keydown", escCb)
			js.Global().Get("document").Call("removeEventListener", "paste", pasteCb)
			js.Global().Get("document").Call("removeEventListener", "scroll", chatScrollCb, true)
			stopReaderWatch()
			stopAppletBridge()
			js.Global().Call("removeEventListener", "pagehide", pageHideCb)
			js.Global().Get("document").Call("removeEventListener", "visibilitychange", visibilityCb)
			escCb.Release()
			pasteCb.Release()
			chatScrollCb.Release()
			pageHideCb.Release()
			visibilityCb.Release()
		}
	}, true)

	// After every commit, keep a followed transcript pinned to its end (new
	// messages, streaming tokens, voice UI resizing the viewport).
	ui.UseLayoutEffect(func() func() {
		if chatStick.Get() && activeView.Get() == "chat" {
			top, followed := followToEnd(view.ChatScrollID, chatTop.Get())
			chatTop.Set(top)
			if !followed {
				chatStick.Set(false)
			}
		}
		return nil
	})

	// Locale and appearance onto <html> (portal overlays inherit them too).
	ui.UseEffect(func() func() {
		applyDocumentPrefs(locale.Get(), string(i18n.DirectionForLocale(locale.Get())), theme.Get(), motion.Get())
		return nil
	}, locale.Get(), theme.Get(), motion.Get())

	// GWC can reset a <select>'s value while patching its options; re-assert the
	// composer select's live value only when effort or active view changes.
	ui.UseEffect(func() func() {
		setElementValue("effort-select", composerOpts.Get().ReasoningEffort)
		return nil
	}, composerOpts.Get().ReasoningEffort, activeView.Get())

	// Announce meaningful model transitions once, politely.
	prevModelState := ui.UseRef("")
	ui.UseEffect(func() func() {
		cur, prev := status.Get().State, prevModelState.Get()
		if prev != "" && prev != cur {
			switch {
			case cur == view.ModelLoaded && prev == view.ModelLoading:
				pushToast(view.ToastVM{Tone: "success", Title: view.Msg("toast.modelReady")})
				announcer.Polite(tx("announce.modelReady"))
			case cur == view.ModelUnloaded:
				announcer.Polite(tx("announce.modelAsleep"))
			}
		}
		prevModelState.Set(cur)
		return nil
	}, status.Get().State)

	// ---- Derived view state ------------------------------------------------
	st := status.Get()
	co := composerOpts.Get()
	vui := voiceUI.Get()
	activeThread := findCurrentThread()
	running := sharedRunner.IsRunning(activeThread.ID)
	turns := threads.useTurns(activeThread, activeView.Get() != "deck", running)
	title := displayTitle(activeThread)
	setDocumentTitle(ui.UseMemo(func() string { return tx("app.docTitle", view.Args{"title": title}) }, title, locale.Get()))

	// Announce completion of a reply (not every streamed token).
	wasRunning := ui.UseRef(false)
	ui.UseEffect(func() func() {
		if wasRunning.Get() && !running {
			announcer.Polite(tx("announce.replied"))
		}
		wasRunning.Set(running)
		return nil
	}, running, activeThread.ID)

	model := view.ModelVM{State: st.State}
	if st.LoadProgress != nil {
		model.Stage = st.LoadProgress.Stage
		model.Percent = st.LoadProgress.Percent
	}
	if st.GPUMemory != nil {
		model.HasGPU, model.GPUUsedGiB, model.GPUTotalGiB = true, st.GPUMemory.AllocatedGiB, st.GPUMemory.DedicatedGiB
	}
	if st.SystemMemory != nil {
		model.HasSystemRAM, model.RAMAvailGiB, model.CommitGiB = true, st.SystemMemory.PhysicalAvailableGiB, st.SystemMemory.CommitAvailableGiB
	}
	if st.Error != nil {
		model.Error = *st.Error
	}

	now := time.Now().UnixMilli()
	var liveThreads, archived []view.ThreadVM
	for _, t := range threads.Get() {
		vm := view.ThreadVM{ID: t.ID, Title: displayTitle(t), UpdatedAt: t.UpdatedAt, Running: sharedRunner.IsRunning(t.ID), Active: t.ID == activeThread.ID, Archived: t.Archived}
		if t.Archived {
			archived = append(archived, vm)
		} else {
			liveThreads = append(liveThreads, vm)
		}
	}

	voiceVM := view.VoiceVM{
		Phase: vui.Phase, Label: vui.Label, Detail: vui.Detail, ElapsedSec: vui.ElapsedSec,
		CooldownActive: vui.CooldownActive, CooldownProgress: vui.CooldownProgress, CooldownImminent: vui.CooldownImminent,
		AudioDucked: vui.AudioDucked, WakeMode: vui.WakeMode, SpeakingMsgID: vui.SpeakingMsgID, SpeakingDucked: vui.SpeakingDucked,
	}

	activeEngine := st.Voice.TTS.Engine
	if settingsInitialized.Get() && settingsDraft.Get().Voice.TTSEngine != "" {
		activeEngine = settingsDraft.Get().Voice.TTSEngine
	}
	if activeEngine == "" {
		activeEngine = "magpie"
	}
	var engines []string
	for _, e := range []string{"magpie", "kokoro", "qwen3"} {
		if _, ok := st.Voice.TTS.Engines[e]; ok || len(st.Voice.TTS.Engines) == 0 {
			engines = append(engines, e)
		}
	}
	voices := []string{"Aria", "Jason", "John", "Leo", "Sofia"}
	if info, ok := st.Voice.TTS.Engines[activeEngine]; ok && len(info.Voices) > 0 {
		voices = info.Voices
	}

	onQuickVoice := func(engine, voice string) {
		prev := settingsDraft.Get()
		d := prev
		d.Voice.TTSEngine = engine
		if voice != "" {
			switch engine {
			case "magpie":
				d.Voice.MagpieVoice = voice
			case "kokoro":
				d.Voice.KokoroVoice = voice
			case "qwen3":
				d.Voice.TTSSpeaker = voice
			}
		}
		settingsDraft.Set(d)
		body := map[string]any{"engine": engine}
		if voice != "" {
			body["voice"] = voice
		}
		busy.Set(view.Msg("busy.switchVoice"))
		errMsg.Set(view.Txt{})
		go func() {
			defer busy.Set(view.Txt{})
			if err := httpJSON(http.MethodPut, "/api/voice/config", body, nil); err != nil {
				settingsDraft.Set(prev)
				setError(view.RawText(err.Error()))
			}
			refreshStatus()
		}()
	}
	onLoadModel := func() {
		autoLoadRequested.Set(true)
		doAction("busy.loading", http.MethodPost, "/api/model/load", map[string]any{}, nil)
	}
	onUnloadModel := func() {
		autoLoadRequested.Set(false)
		doAction("busy.unloading", http.MethodPost, "/api/model/unload", map[string]any{}, nil)
	}
	maybeAutoLoadOnInput := func() {
		state := status.Get().State
		if state == view.ModelError && time.Since(autoLoadAt.Get()) > autoLoadRetryAfter {
			autoLoadRequested.Set(false) // a failed load may be retried, but not on every keystroke
		}
		if (state == view.ModelUnloaded || state == view.ModelError) && !autoLoadRequested.Get() {
			autoLoadRequested.Set(true)
			autoLoadAt.Set(time.Now())
			go func() {
				if err := httpJSON(http.MethodPost, "/api/model/load", map[string]any{}, nil); err != nil {
					autoLoadRequested.Set(false)
				}
				refreshStatus()
			}()
		}
	}
	onWarmSTT := func() { doAction("busy.warmSTT", http.MethodPost, "/api/voice/stt/load", map[string]any{}, nil) }
	onWarmTTS := func() {
		doAction("busy.warmTTS", http.MethodPost, "/api/voice/tts/load", map[string]any{"engine": activeEngine}, nil)
	}
	onUnloadVoice := func() {
		sharedVoice.StopSpeech()
		sharedVoice.CancelDictation(false)
		doAction("busy.unloadVoice", http.MethodPost, "/api/voice/unload", map[string]any{"target": "all"}, nil)
	}
	browserAction := func(name string, args map[string]any, out any) error {
		return httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": name, "arguments": args}, out)
	}
	// browserStep runs a navigation action, reports failures, then refreshes.
	browserStep := func(name string) {
		go func() {
			if err := browserAction(name, map[string]any{}, nil); err != nil {
				setError(view.RawText(err.Error()))
			}
			refreshBrowser()
		}()
	}
	settingsDirty := func() bool {
		st := status.Get()
		if st.Settings == nil || !settingsInitialized.Get() {
			return false
		}
		a, _ := json.Marshal(settingsDraft.Get())
		b, _ := json.Marshal(*st.Settings)
		return !bytes.Equal(a, b) || strings.TrimSpace(mcpText.Get()) != strings.TrimSpace(formatMCPJSON(st.Settings.McpServers))
	}

	dirty := settingsOpen.Get() && settingsDirty()

	errorAction := ""
	var onErrorAction func()
	if st.State == view.ModelError {
		errorAction, onErrorAction = "common.tryAgain", onLoadModel
	}

	shell := view.ShellProps{
		Prefs: view.Preferences{Locale: locale.Get(), Theme: theme.Get(), Motion: motion.Get()},
		View:  activeView.Get(),
		Header: view.HeaderProps{
			Title: title, SidebarOpen: sidebarOpen.Get(), View: activeView.Get(), BrowserOpen: browserOpen.Get(),
			Busy: busy.Get(), Model: model,
			OnToggleSidebar: func() {
				if !sidebarOpen.Get() {
					sidebarOpenedAt.Set(time.Now())
				}
				sidebarOpen.Set(!sidebarOpen.Get())
			},
			OnShowChat: func() { activeView.Set("chat") },
			OnShowDeck: func() { activeView.Set("deck") },
			OnToggleBrowser: func() {
				next := !browserOpen.Get()
				browserOpen.Set(next)
				if next {
					browserOpenedAt.Set(time.Now())
					refreshBrowser()
				}
			},
			OnLoadModel:    onLoadModel,
			OnOpenSettings: func() { settingsOpen.Set(true) },
		},
		Sidebar: view.SidebarProps{
			Open: sidebarOpen.Get(), Threads: liveThreads, Archived: archived, ArchivedOpen: archivedOpen.Get(),
			Filter: threadFilter.Get(), RenamingID: renamingID.Get(), RenameText: renameText.Get(), Now: now,
			OnNewThread: newThread,
			OnSelect:    selectThread,
			OnStartRename: func(id string) {
				if t, ok := findThread(id); ok {
					renamingID.Set(id)
					renameText.Set(displayTitle(t))
					time.AfterFunc(30*time.Millisecond, func() { focusElement("rename-" + id) })
				}
			},
			OnRenameInput: func(v string) { renameText.Set(v) },
			OnRenameCommit: func() {
				id := renamingID.Get()
				if id == "" {
					return
				}
				detachBlurAndBlur("rename-" + id)
				if t, ok := findThread(id); ok {
					if name := domain.SanitizeTitle(renameText.Get()); strings.TrimSpace(name) != "" {
						t.Title, t.TitleCustom = name, true
						t.UpdatedAt = time.Now().UnixMilli()
						saveThreads(replaceThread(t))
						pushThread(t)
					}
				}
				renamingID.Set("")
			},
			OnRenameCancel: func() {
				if id := renamingID.Get(); id != "" {
					detachBlurAndBlur("rename-" + id)
				}
				renamingID.Set("")
			},
			OnMove:       func(id string, delta int) { saveThreads(domain.ReorderThreads(threads.Get(), id, delta)) },
			OnArchive:    func(id string) { setArchived(id, true) },
			OnRestore:    func(id string) { setArchived(id, false) },
			OnDelete:     deleteThread,
			OnToggleArch: func() { archivedOpen.Set(!archivedOpen.Get()) },
			OnFilter:     func(v string) { threadFilter.Set(v) },
			OnClose: func() {
				// The drawer's scrim appears under the pointer while the opening
				// click is still being delivered; ignore that click-through.
				if time.Since(sidebarOpenedAt.Get()) < 350*time.Millisecond {
					return
				}
				sidebarOpen.Set(false)
			},
		},
		Chat: view.ChatProps{
			ThreadID: activeThread.ID, Anchor: scrollAnchors.Get()[activeThread.ID],
			OnAnchor: func(a domain.ScrollAnchor) { noteAnchor(activeThread.ID, a) },
			Turns:    turns, Running: running, Model: model, Voice: voiceVM,
			TTSAvailable: st.Voice.TTS.Available, Greeting: greetingForHour(time.Now().Hour()),
			OnQuickStart: func(prompt string) {
				setPrompt(prompt)
				maybeAutoLoadOnInput()
				focusComposer()
			},
			OnLoadModel: onLoadModel,
			OnCopy: func(text string) bool {
				if !copyToClipboard(text) {
					pushToast(view.ToastVM{Tone: "error", Title: view.Msg("toast.copyFailed"), Message: view.Msg("toast.copyFailedBody")})
					return false
				}
				announcer.Polite(tx("announce.copied"))
				return true
			},
			OnRetry: func(id string) {
				t := findCurrentThread()
				if trimmed, ok := domain.TrimMessagesForRetry(t.Messages, id); ok {
					t.Messages = trimmed
					t.UpdatedAt = time.Now().UnixMilli()
					upsertThread(t)
					startTurn(t)
				}
			},
			OnFork: func(id string) {
				if forked, ok := domain.ForkThreadAt(findCurrentThread(), id, makeID("thread"), time.Now().UnixMilli()); ok {
					saveThreads(append([]domain.Thread{forked}, threads.Get()...))
					pushThread(forked)
					openThread(forked.ID)
				}
			},
			OnSpeak: func(id string) {
				t := findCurrentThread()
				for _, turn := range domain.GroupMessagesForRender(t.Messages) {
					if turn.Anchor.ID != id {
						continue
					}
					threadID := t.ID
					sharedVoice.SpeakFullMessage(id, turn.Content, func(msgID string, sec float64, eng string) {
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
			},
			LoadPreset: func(name string, done func(string, error)) {
				go func() {
					var res struct {
						HTML string `json:"html"`
					}
					err := httpJSON(http.MethodGet, "/api/applets/preset/"+name, nil, &res)
					done(res.HTML, err)
				}()
			},
		},
		Composer: view.ComposerProps{
			Text: promptText.Get(), Attachments: attachments.Get(), Running: running, Options: co,
			MCPToolCount: st.MCP.ToolCount, TTSAvailable: st.Voice.TTS.Available, STTAvailable: st.Voice.STT.Available,
			WakeAvailable: st.Voice.Wake.Available, WakeWord: sharedVoice.getWakeWord(),
			Engines: engines, ActiveEngine: activeEngine, Voices: voices, ActiveVoice: sharedVoice.getProfile().Speaker,
			Voice: voiceVM, ModelState: st.State,
			OnInput: func(v string) {
				promptText.Set(v)
				historyIdx.Set(-1)
				if strings.TrimSpace(v) != "" {
					maybeAutoLoadOnInput()
				}
			},
			OnSubmit: func() { submitPrompt("", false) },
			OnStop: func() {
				sharedRunner.Abort(activeThread.ID)
				sharedVoice.StopSpeech()
			},
			OnHistory: func(delta int) bool {
				h, idx := promptHistory.Get(), historyIdx.Get()
				if len(h) == 0 {
					return false
				}
				if delta < 0 {
					if idx < 0 {
						if strings.TrimSpace(promptText.Get()) != "" {
							return false // let the caret move inside a draft
						}
						historyDraft.Set(promptText.Get())
						idx = len(h)
					}
					if idx > 0 {
						idx--
					}
					historyIdx.Set(idx)
					setPrompt(h[idx])
					return true
				}
				if idx < 0 {
					return false
				}
				if idx < len(h)-1 {
					historyIdx.Set(idx + 1)
					setPrompt(h[idx+1])
				} else {
					historyIdx.Set(-1)
					setPrompt(historyDraft.Get())
				}
				return true
			},
			OnAttach: func() { triggerHiddenFileInput("gwc-file-picker") },
			OnRemoveAttach: func(id string) {
				var kept []domain.Attachment
				for _, a := range attachments.Get() {
					if a.ID != id {
						kept = append(kept, a)
					}
				}
				attachments.Set(kept)
			},
			OnOptions: func(next domain.ComposerOptions) {
				composerOpts.Set(next)
				localStorageSet(storageAutoSpeakKey, boolFlag(next.AutoSpeak))
				localStorageSet(storageDialogKey, boolFlag(next.DialogMode))
			},
			OnEngine:      func(e string) { onQuickVoice(e, "") },
			OnVoice:       func(v string) { onQuickVoice(activeEngine, v) },
			OnMic:         func() { sharedVoice.ToggleDictation(promptText.Get()) },
			OnWake:        func() { sharedVoice.ToggleWakeListening() },
			OnCancelVoice: func() { sharedVoice.CancelDictation(true) },
		},
		Settings: view.SettingsProps{
			Open: settingsOpen.Get(), Tab: settingsTab.Get(),
			Prefs: view.Preferences{Locale: locale.Get(), Theme: theme.Get(), Motion: motion.Get()},
			Model: model, Status: st, Draft: settingsDraft.Get(), Dirty: dirty, MCPText: mcpText.Get(),
			Memories: memories.Get(), Busy: !busy.Get().IsZero(),
			Error: errMsg.Get(), OnDismissError: func() { errMsg.Set(view.Txt{}) },
			OnClose: func() {
				// Closing without saving discards the staged edits, so reopening
				// shows the saved values; the toast offers to bring them back.
				if settingsDirty() {
					keptDraft, keptMCP := settingsDraft.Get(), mcpText.Get()
					saved := *status.Get().Settings
					settingsDraft.Set(saved)
					mcpText.Set(formatMCPJSON(saved.McpServers))
					pushToast(view.ToastVM{Title: view.Msg("toast.settingsDiscarded"), Message: view.Msg("toast.settingsDiscardedBody"),
						ActionLabel: view.Msg("common.undo"), OnAction: func() {
							settingsDraft.Set(keptDraft)
							mcpText.Set(keptMCP)
							settingsOpen.Set(true)
						}})
				}
				errMsg.Set(view.Txt{})
				settingsOpen.Set(false)
				// Restore focus explicitly: a locale switch re-renders the trigger.
				focusElementWhenReady(view.SettingsTriggerID)
			},
			OnTab: func(tab string) { settingsTab.Set(tab) },
			OnPrefs: func(next view.Preferences) {
				if next.Locale != locale.Get() {
					locale.Set(next.Locale)
				}
				theme.Set(next.Theme)
				motion.Set(next.Motion)
				localStorageSet(storageThemeKey, next.Theme)
				localStorageSet(storageMotionKey, next.Motion)
			},
			OnDraftChange:   func(next domain.Settings) { settingsDraft.Set(next) },
			OnMCPTextChange: func(v string) { mcpText.Set(v) },
			OnSave: func() {
				servers, err := parseMCPJSON(mcpText.Get())
				if err != nil {
					setError(view.Msg("errors.mcpJSON", view.Args{"error": err.Error()}))
					return
				}
				d := settingsDraft.Get()
				d.McpServers = servers
				settingsDraft.Set(d)
				doAction("busy.saving", http.MethodPut, "/api/settings", d, func() {
					settingsInitialized.Set(false) // re-sync the draft from the saved server state
					pushToast(view.ToastVM{Tone: "success", Title: view.Msg("toast.settingsSaved"), Message: view.Msg("toast.settingsSavedBody")})
				})
			},
			OnLoadModel: onLoadModel, OnUnloadModel: onUnloadModel,
			OnWarmSTT: onWarmSTT, OnWarmTTS: onWarmTTS, OnUnloadVoice: onUnloadVoice,
			OnQuickVoice: onQuickVoice,
			OnDeleteMemory: func(id string) {
				go func() {
					_ = httpJSON(http.MethodDelete, "/api/memory/"+id, nil, nil)
					loadMemories()
				}()
			},
			OnReconnectMCP: func() {
				doAction("busy.reconnectMCP", http.MethodPost, "/api/mcp/refresh", map[string]any{}, nil)
			},
		},
		Browser: view.BrowserProps{
			Open: browserOpen.Get(), State: browserState.Get(), URLInput: browserURLInput.Get(),
			ScreenshotRev: browserShotRev.Get(), ActiveTab: browserTab.Get(), InspectorText: browserInspector.Get(),
			ConsoleExpr: browserConsoleExpr.Get(), AllowChatCtrl: co.BrowserEnabled,
			OnClose: func() {
				// Ignore the opening click landing on the freshly mounted scrim.
				if time.Since(browserOpenedAt.Get()) < 350*time.Millisecond {
					return
				}
				browserOpen.Set(false)
			},
			OnURLInput: func(v string) { browserURLInput.Set(v) },
			OnOpenURL: func() {
				u := strings.TrimSpace(browserURLInput.Get())
				if u == "" {
					return
				}
				go func() {
					var res domain.BrowserState
					if err := browserAction("browser_open", map[string]any{"url": u}, &res); err != nil {
						setError(view.RawText(err.Error()))
						return
					}
					next := composerOpts.Get() // read at completion time, not render time
					next.BrowserEnabled = true
					composerOpts.Set(next)
					refreshBrowser()
				}()
			},
			OnBack:   func() { browserStep("browser_back") },
			OnReload: func() { browserStep("browser_reload") },
			OnEndSession: func() {
				go func() {
					if err := httpJSON(http.MethodPost, "/api/browser/close", map[string]any{}, nil); err != nil {
						setError(view.RawText(err.Error()))
						return
					}
					browserState.Set(domain.BrowserState{})
				}()
			},
			OnToggleChat: func(v bool) {
				next := composerOpts.Get()
				next.BrowserEnabled = v
				composerOpts.Set(next)
			},
			OnSelectTab: func(tab string) {
				browserTab.Set(tab)
				name, field := "", ""
				switch tab {
				case "dom":
					name, field = "browser_dom", "text"
				case "console":
					name, field = "browser_console", "messages"
				default:
					return
				}
				go func() {
					var res map[string]any
					if err := browserAction(name, map[string]any{}, &res); err != nil {
						browserInspector.Set("")
						setError(view.RawText(err.Error()))
						return
					}
					browserInspector.Set(stringify(res[field]))
				}()
			},
			OnConsoleInput: func(v string) { browserConsoleExpr.Set(v) },
			OnRunConsole: func() {
				expr := strings.TrimSpace(browserConsoleExpr.Get())
				if expr == "" {
					return
				}
				go func() {
					var res map[string]any
					if err := browserAction("browser_evaluate", map[string]any{"expression": expr}, &res); err != nil {
						// Keep the expression so it can be fixed; show why it failed.
						browserInspector.Set(err.Error())
						setError(view.RawText(err.Error()))
						return
					}
					browserInspector.Set(stringify(res))
					browserConsoleExpr.Set("")
					setElementValue("browser-console", "")
				}()
			},
			OnViewportClick: func(x, y float64, button string, clickCount int) {
				go func() {
					var res domain.BrowserState
					err := browserAction("browser_click_at", map[string]any{
						"x":           x,
						"y":           y,
						"button":      button,
						"click_count": clickCount,
					}, &res)
					if err != nil {
						setError(view.RawText(err.Error()))
						return
					}
					if res.URL != "" {
						res.Open = true
						res.Message = res.Title
						if res.Message == "" {
							res.Message = res.URL
						}
						browserState.Set(res)
						browserURLInput.Set(res.URL)
						browserShotRev.Set(browserShotRev.Get() + 1)
					} else {
						refreshBrowser()
					}
				}()
			},
			OnViewportScroll: func(deltaY int) {
				browserScrollPending.Set(browserScrollPending.Get() + deltaY)
				if prev := browserScrollTimer.Get(); prev != nil {
					prev.Stop()
				}
				browserScrollTimer.Set(time.AfterFunc(80*time.Millisecond, func() {
					dy := browserScrollPending.Get()
					browserScrollPending.Set(0)
					if dy == 0 {
						return
					}
					if dy > 4000 {
						dy = 4000
					} else if dy < -4000 {
						dy = -4000
					}
					if err := browserAction("browser_scroll", map[string]any{"pixels": dy}, nil); err != nil {
						setError(view.RawText(err.Error()))
						return
					}
					browserShotRev.Set(browserShotRev.Get() + 1)
				}))
			},
			OnViewportKey: func(key string) {
				go func() {
					var res domain.BrowserState
					if err := browserAction("browser_key", map[string]any{"key": key}, &res); err != nil {
						setError(view.RawText(err.Error()))
						return
					}
					if res.URL != "" {
						res.Open = true
						res.Message = res.Title
						if res.Message == "" {
							res.Message = res.URL
						}
						browserState.Set(res)
						browserURLInput.Set(res.URL)
						browserShotRev.Set(browserShotRev.Get() + 1)
					} else {
						refreshBrowser()
					}
				}()
			},
		},
		Deck: view.DeckProps{
			Model: model, Status: st, Runtime: rtInfo.Get(), Busy: !busy.Get().IsZero(),
			SearchQuery: deckQuery.Get(), SearchHits: deckHits.Get(), SearchBusy: deckBusy.Get(),
			OnBack: func() { activeView.Set("chat") }, OnLoadModel: onLoadModel, OnUnloadModel: onUnloadModel,
			OnWarmSTT: onWarmSTT, OnWarmTTS: onWarmTTS, OnUnloadVoice: onUnloadVoice,
			OnSearchInput: func(v string) { deckQuery.Set(v) },
			OnRunSearch: func() {
				q := strings.TrimSpace(deckQuery.Get())
				if q == "" || deckBusy.Get() {
					return
				}
				deckBusy.Set(true)
				go func() {
					defer deckBusy.Set(false)
					var res struct {
						Results []domain.SearchHit `json:"results"`
					}
					if err := httpJSON(http.MethodPost, "/api/search/call", map[string]any{
						"name":      "web_search",
						"arguments": map[string]any{"query": q, "max_results": 5},
					}, &res); err != nil {
						setError(view.RawText(err.Error()))
						return
					}
					deckHits.Set(res.Results)
				}()
			},
		},
		Error:          errMsg.Get(),
		ErrorActionKey: errorAction,
		OnErrorAction:  onErrorAction,
		OnDismissError: func() { errMsg.Set(view.Txt{}) },
		Toasts:         toasts.Get(),
		OnDismissToast: dismissToast,
		Announcer:      announcer.Region(),
	}

	return ui.Fragment(
		draft.Provide(promptText, ui.CreateElement(view.Root, view.RootProps{Locale: locale, Shell: shell})),
		filePicker(func(incoming []domain.Attachment) {
			merged, dropped := domain.MergeAttachments(attachments.Get(), incoming)
			attachments.Set(merged)
			if dropped > 0 {
				pushToast(view.ToastVM{Title: view.Msg("toast.imageLimit"),
					Message: view.Msg("toast.imageLimitBody", view.Args{"max": domain.MaxImageAttachments, "skipped": dropped})})
			}
		}),
	)
}

func boolFlag(b bool) string {
	if b {
		return "1"
	}
	return "0"
}

func stringify(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	default:
		raw, err := json.MarshalIndent(x, "", "  ")
		if err != nil {
			return ""
		}
		return string(raw)
	}
}

func main() {
	ui.Render(ui.CreateElement(App), "#app")
	select {}
}
