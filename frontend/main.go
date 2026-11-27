//go:build js && wasm

// Inkling Studio — 100% GoWebComponents v8 (Go + WebAssembly) Desktop & Web Client.
// Pure presentation shell + state wiring; all domain logic lives in internal/domain,
// audio/voice transport in frontend/voice.go, and chat/tool transport in frontend/chat_service.go.
package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"syscall/js"
	"time"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

const (
	storageThreadsKey   = "inkling-studio-gwc-threads-v1"
	storageAutoSpeakKey = "inkling-studio-auto-speak"
	storageDialogKey    = "inkling-studio-dialog-mode"
)

var (
	sharedVoice  = NewVoiceController()
	sharedRunner = NewChatRunner()
)

func newEmptyThread() domain.Thread {
	now := time.Now().UnixMilli()
	return domain.Thread{
		ID:        makeID("thread"),
		Title:     "New conversation",
		CreatedAt: now,
		UpdatedAt: now,
	}
}

func loadInitialThreads() []domain.Thread {
	loaded := domain.UnmarshalThreads(localStorageGet(storageThreadsKey))
	if len(loaded) == 0 {
		return []domain.Thread{newEmptyThread()}
	}
	return loaded
}

func App() ui.Node {
	// Core workspace state
	threads := ui.UseState(loadInitialThreads())
	currentThreadID := ui.UseState(threads.Get()[0].ID)
	sidebarOpen := ui.UseState(true)
	archivedOpen := ui.UseState(false)
	renamingID := ui.UseState("")
	renameText := ui.UseState("")

	// Backend & runtime state
	status := ui.UseState(domain.StudioStatus{State: "checking"})
	rtInfo := ui.UseState(domain.RuntimeInfo{Mode: "web", BackendURL: "http://127.0.0.1:8297", MCPURL: "http://127.0.0.1:8297/mcp"})
	busyAction := ui.UseState("")
	errMsg := ui.UseState("")
	toasts := ui.UseState([]domain.ToastNotification(nil))
	autoLoadRequested := ui.UseState(false)

	// Composer & feature toggles
	promptText := ui.UseState("")
	promptHistory := ui.UseState([]string(nil))
	historyIdx := ui.UseState(-1)
	attachments := ui.UseState([]domain.Attachment(nil))
	composerOpts := ui.UseState(domain.ComposerOptions{
		ReasoningEffort: "low",
		SearchEnabled:   true,
		FSEnabled:       true,
		AppsEnabled:     true,
		MCPEnabled:      true,
		AutoSpeak:       localStorageGet(storageAutoSpeakKey) == "1",
		DialogMode:      localStorageGet(storageDialogKey) == "1",
	})

	// Voice reactive UI snapshot
	voiceUI := ui.UseState(VoiceUIState{Phase: "idle", WakeMode: "off"})

	// Drawers & subviews
	activeView := ui.UseState("chat") // "chat" | "deck"
	settingsOpen := ui.UseState(false)
	settingsDraft := ui.UseState(domain.Settings{})
	settingsInitialized := ui.UseState(false)
	mcpText := ui.UseState("[]")
	memories := ui.UseState([]domain.MemoryItem(nil))
	memorySummary := ui.UseState("")

	browserOpen := ui.UseState(false)
	browserState := ui.UseState(domain.BrowserState{Message: "Open a website to start an isolated browser session."})
	browserURLInput := ui.UseState("")
	browserTab := ui.UseState("page")
	browserInspector := ui.UseState("")
	browserConsoleExpr := ui.UseState("")
	browserShotRev := ui.UseState(1)

	deckSearchQuery := ui.UseState("GoWebComponents v8")
	deckSearchHits := ui.UseState([]domain.SearchHit(nil))
	deckSearchBusy := ui.UseState(false)

	addToast := func(title, message string) {
		id := makeID("toast")
		next := append(append([]domain.ToastNotification(nil), toasts.Get()...), domain.ToastNotification{
			ID:      id,
			Title:   title,
			Message: message,
		})
		toasts.Set(next)
		go func(tid string) {
			time.Sleep(4500 * time.Millisecond)
			cur := toasts.Get()
			filtered := make([]domain.ToastNotification, 0, len(cur))
			for _, t := range cur {
				if t.ID != tid {
					filtered = append(filtered, t)
				}
			}
			toasts.Set(filtered)
		}(id)
	}

	saveThreads := func(next []domain.Thread) {
		threads.Set(next)
		localStorageSet(storageThreadsKey, domain.MarshalThreads(next))
	}

	replaceThreadSlice := func(updated domain.Thread) []domain.Thread {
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

	upsertThread := func(updated domain.Thread) {
		saveThreads(replaceThreadSlice(updated))
		scrollElementToBottom("chat-scroll")
	}

	// Fast in-memory thread update during token streaming (avoids marshaling all
	// threads + base64 images synchronously to localStorage 20 times per second).
	upsertThreadLive := func(updated domain.Thread) {
		threads.Set(replaceThreadSlice(updated))
		scrollElementToBottom("chat-scroll")
	}

	findCurrentThread := func() domain.Thread {
		curID := currentThreadID.Get()
		for _, t := range threads.Get() {
			if t.ID == curID {
				return t
			}
		}
		if len(threads.Get()) > 0 {
			return threads.Get()[0]
		}
		return newEmptyThread()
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

	refreshStatus := func() {
		go func() {
			var next domain.StudioStatus
			if err := httpJSON(http.MethodGet, "/api/status", nil, &next); err == nil {
				status.Set(next)
				if next.Settings != nil && !settingsInitialized.Get() {
					settingsDraft.Set(*next.Settings)
					mcpText.Set(formatMCPJSON(next.Settings.McpServers))
					settingsInitialized.Set(true)
					co := composerOpts.Get()
					if next.Settings.Generation.ReasoningEffort != "" {
						co.ReasoningEffort = next.Settings.Generation.ReasoningEffort
					}
					composerOpts.Set(co)
				}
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

	maybeAutoLoadOnInput := func() {
		st := status.Get()
		if st.State == "unloaded" && !autoLoadRequested.Get() {
			autoLoadRequested.Set(true)
			go func() {
				if err := httpJSON(http.MethodPost, "/api/model/load", map[string]any{}, nil); err != nil {
					autoLoadRequested.Set(false)
				}
				refreshStatus()
			}()
		}
	}

	startTurnForThread := func(t domain.Thread) {
		st := status.Get()
		if st.State == "unloaded" {
			autoLoadRequested.Set(true)
		}
		sharedRunner.Run(t, st, composerOpts.Get(), memorySummary.Get(), browserState.Get(), sharedVoice, ChatCallbacks{
			OnThreadUpdate:     upsertThread,
			OnThreadLiveUpdate: upsertThreadLive,
			OnBrowserOpen: func(bs domain.BrowserState) {
				browserOpen.Set(true)
				browserState.Set(bs)
				browserURLInput.Set(bs.URL)
				browserShotRev.Set(browserShotRev.Get() + 1)
			},
			OnVoiceChanged: refreshStatus,
			OnStatusSync:   refreshStatus,
			OnMemorySync:   loadMemories,
			OnNotify:       addToast,
			OnError:        func(msg string) { errMsg.Set(msg) },
		})
	}

	submitPrompt := func(textOverride string, cutOffFirst bool) {
		rawPrompt := strings.TrimSpace(textOverride)
		if rawPrompt == "" {
			rawPrompt = strings.TrimSpace(promptText.Get())
		}
		atts := attachments.Get()
		if rawPrompt == "" && len(atts) == 0 {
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

		errMsg.Set("")
		promptText.Set("")
		attachments.Set(nil)
		historyIdx.Set(-1)
		promptHistory.Set(domain.PushPromptHistory(promptHistory.Get(), rawPrompt))

		userMsg := domain.BuildUserMessage(makeID("user"), rawPrompt, atts)
		active.Messages = append(active.Messages, userMsg)
		if len(active.Messages) == 1 && !active.TitleCustom {
			active.Title = domain.SanitizeTitle(rawPrompt)
		}
		active.UpdatedAt = time.Now().UnixMilli()
		upsertThread(active)
		startTurnForThread(active)
	}

	// Keep VoiceController callbacks synced with latest Go closures on each render.
	sharedVoice.onUIChange = func(next VoiceUIState) { voiceUI.Set(next) }
	sharedVoice.onPromptSet = func(txt string) { promptText.Set(txt) }
	sharedVoice.onNotify = addToast
	sharedVoice.onError = func(msg string) { errMsg.Set(msg) }
	sharedVoice.onCutOff = func() {
		active := findCurrentThread()
		sharedRunner.Abort(active.ID)
	}
	sharedVoice.onSubmit = func(txt string, cutOff bool) {
		submitPrompt(txt, cutOff)
	}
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
		if status.Get().Voice.Wake.WakeWord != "" {
			return status.Get().Voice.Wake.WakeWord
		}
		return "computer"
	}
	sharedVoice.getWakeSens = func() float64 {
		if settingsInitialized.Get() && settingsDraft.Get().Voice.WakeSensitivity > 0 {
			return settingsDraft.Get().Voice.WakeSensitivity
		}
		return 0.35
	}
	sharedVoice.getAutoSend = func() bool {
		return settingsInitialized.Get() && settingsDraft.Get().Voice.AutoSendVoice
	}
	sharedVoice.getFillers = func() bool {
		if !settingsInitialized.Get() {
			return true
		}
		return settingsDraft.Get().Voice.ThinkingFillers
	}

	// Mount lifecycle: initial status, runtime info, memories, polling, global Esc + paste handlers
	ui.UseEffect(func() func() {
		refreshStatus()
		loadMemories()
		go func() {
			var info domain.RuntimeInfo
			if err := httpJSON(http.MethodGet, "/_gwc/runtime", nil, &info); err == nil && info.Mode != "" {
				rtInfo.Set(info)
			}
		}()

		// Global Escape handler (cancels dictation & restores ducked audio, or closes settings)
		escCb := js.FuncOf(func(this js.Value, args []js.Value) any {
			if len(args) == 0 {
				return nil
			}
			if args[0].Get("key").String() == "Escape" {
				if voiceUI.Get().Phase != "idle" {
					args[0].Call("preventDefault")
					sharedVoice.CancelDictation(true)
				} else if settingsOpen.Get() {
					settingsOpen.Set(false)
				}
			}
			return nil
		})
		js.Global().Get("document").Call("addEventListener", "keydown", escCb)

		// Global clipboard image paste handler (Ctrl+V up to 10 images)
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
						addToast("Image limit", fmt.Sprintf("Maximum %d images per message (%d skipped).", domain.MaxImageAttachments, dropped))
					}
				})
			}
			return nil
		})
		js.Global().Get("document").Call("addEventListener", "paste", pasteCb)

		done := make(chan struct{})
		go func() {
			ticker := time.NewTicker(2500 * time.Millisecond)
			defer ticker.Stop()
			var lastStatusJSON string
			for {
				select {
				case <-done:
					return
				case <-ticker.C:
					var next domain.StudioStatus
					if err := httpJSON(http.MethodGet, "/api/status", nil, &next); err == nil {
						raw, _ := json.Marshal(next)
						s := string(raw)
						if s != lastStatusJSON {
							lastStatusJSON = s
							status.Set(next)
						}
					}
				}
			}
		}()

		return func() {
			close(done)
			js.Global().Get("document").Call("removeEventListener", "keydown", escCb)
			js.Global().Get("document").Call("removeEventListener", "paste", pasteCb)
			escCb.Release()
			pasteCb.Release()
		}
	}, true)

	doAction := func(label, method, path string, body any) {
		busyAction.Set(label)
		errMsg.Set("")
		go func() {
			defer busyAction.Set("")
			if err := httpJSON(method, path, body, nil); err != nil {
				errMsg.Set(err.Error())
			}
			refreshStatus()
		}()
	}

	onLoadModel := func() {
		autoLoadRequested.Set(true)
		doAction("Loading model…", http.MethodPost, "/api/model/load", map[string]any{})
	}
	onUnloadModel := func() {
		autoLoadRequested.Set(false)
		doAction("Unloading model…", http.MethodPost, "/api/model/unload", map[string]any{})
	}
	onWarmSTT := func() { doAction("Warming STT…", http.MethodPost, "/api/voice/stt/load", map[string]any{}) }
	onWarmTTS := func() {
		eng := status.Get().Voice.TTS.Engine
		if eng == "" {
			eng = "magpie"
		}
		doAction("Warming TTS…", http.MethodPost, "/api/voice/tts/load", map[string]any{"engine": eng})
	}
	onUnloadVoice := func() {
		sharedVoice.StopSpeech()
		sharedVoice.CancelDictation(false)
		doAction("Unloading voice…", http.MethodPost, "/api/voice/unload", map[string]any{"target": "all"})
	}
	onQuickVoice := func(engine, voice string) {
		d := settingsDraft.Get()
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
		doAction("Switching voice…", http.MethodPut, "/api/voice/config", body)
	}

	// Render state snapshots
	st := status.Get()
	rt := rtInfo.Get()
	co := composerOpts.Get()
	vui := voiceUI.Get()
	activeThread := findCurrentThread()
	threadRunning := sharedRunner.IsRunning(activeThread.ID)
	setDocumentTitle(activeThread.Title + " · Inkling Studio")

	// Status pill formatting
	stateClass := "pill"
	stateLabel := "Checking…"
	switch st.State {
	case "loaded":
		stateClass = "pill ready"
		stateLabel = "Inkling Ready"
	case "loading":
		stateClass = "pill loading"
		stateLabel = "Loading…"
		if st.LoadProgress != nil && st.LoadProgress.Percent != nil {
			stateLabel = fmt.Sprintf("Loading %.0f%%", *st.LoadProgress.Percent)
		}
	case "unloaded":
		stateLabel = "Model Unloaded"
	case "error":
		stateClass = "pill error"
		stateLabel = "Model Error"
	}

	// Sidebar active & archived threads
	var activeItems, archivedItems []ui.Node
	archivedCount := 0
	for _, t := range threads.Get() {
		th := t
		if th.Archived {
			archivedCount++
			archivedItems = append(archivedItems, Div(
				ClassStr("thread-row"),
				Button(ClassStr("thread-pick"), OnClick(func() {
					currentThreadID.Set(th.ID)
					activeView.Set("chat")
				}), th.Title),
				Button(ClassStr("mini-btn"), Title("Restore"), OnClick(func() {
					th.Archived = false
					upsertThread(th)
				}), "↩"),
				Button(ClassStr("mini-btn"), Title("Delete"), OnClick(func() {
					var kept []domain.Thread
					for _, x := range threads.Get() {
						if x.ID != th.ID {
							kept = append(kept, x)
						}
					}
					if len(kept) == 0 {
						kept = []domain.Thread{newEmptyThread()}
					}
					saveThreads(kept)
					if currentThreadID.Get() == th.ID {
						currentThreadID.Set(kept[0].ID)
					}
				}), "×"),
			))
			continue
		}

		isCurrent := th.ID == activeThread.ID
		rowCls := "thread-row"
		if isCurrent {
			rowCls = "thread-row active"
		}
		if renamingID.Get() == th.ID {
			activeItems = append(activeItems, Div(
				ClassStr(rowCls),
				Input(ClassStr("text-input"), Type("text"), Value(renameText.Get()),
					OnInput(func(e ui.Event) { renameText.Set(e.GetValue()) }),
					OnKeyDown(func(e ui.Event) {
						if e.GetKey() == "Enter" {
							th.Title = domain.SanitizeTitle(renameText.Get())
							th.TitleCustom = true
							upsertThread(th)
							renamingID.Set("")
						} else if e.GetKey() == "Escape" {
							renamingID.Set("")
						}
					})),
			))
		} else {
			runningDot := ui.Node(nil)
			if sharedRunner.IsRunning(th.ID) {
				runningDot = Span(ClassStr("running-dot"))
			}
			activeItems = append(activeItems, Div(
				ClassStr(rowCls),
				Button(ClassStr("thread-pick"), OnClick(func() {
					currentThreadID.Set(th.ID)
					activeView.Set("chat")
				}), runningDot, Span(th.Title)),
				Div(
					ClassStr("thread-actions"),
					Button(ClassStr("mini-btn"), Title("Rename"), OnClick(func() { renamingID.Set(th.ID); renameText.Set(th.Title) }), "✎"),
					Button(ClassStr("mini-btn"), Title("Move up"), OnClick(func() { saveThreads(domain.ReorderThreads(threads.Get(), th.ID, -1)) }), "↑"),
					Button(ClassStr("mini-btn"), Title("Move down"), OnClick(func() { saveThreads(domain.ReorderThreads(threads.Get(), th.ID, 1)) }), "↓"),
					Button(ClassStr("mini-btn"), Title("Archive"), OnClick(func() { th.Archived = true; upsertThread(th) }), "⤓"),
					Button(ClassStr("mini-btn"), Title("Delete"), OnClick(func() {
						sharedRunner.Abort(th.ID)
						var kept []domain.Thread
						for _, x := range threads.Get() {
							if x.ID != th.ID {
								kept = append(kept, x)
							}
						}
						if len(kept) == 0 {
							kept = []domain.Thread{newEmptyThread()}
						}
						saveThreads(kept)
						if currentThreadID.Get() == th.ID {
							currentThreadID.Set(kept[0].ID)
						}
					}), "×"),
				),
			))
		}
	}

	// Render Chat Messages
	var chatBody ui.Node
	if len(activeThread.Messages) == 0 {
		chatBody = Div(
			ClassStr("empty-state"),
			Div(ClassStr("orb"), Img(Src("/agent-icon.png"), Attr("alt", "Inkling"))),
			H1("Think in any direction."),
			P("100% GoWebComponents v8 Desktop & Web workspace connected locally to Inkling 2 Mini."),
			Div(
				ClassStr("suggestions"),
				Button(ClassStr("suggest-btn"), OnClick(func() { promptText.Set("Help me think through a GoWebComponents architecture."); submitPrompt("Help me think through a GoWebComponents architecture.", false) }), "Explore an idea ↗"),
				Button(ClassStr("suggest-btn"), OnClick(func() { promptText.Set("Search the web for the latest Go release highlights."); submitPrompt("Search the web for the latest Go release highlights.", false) }), "Live web search ↗"),
				Button(ClassStr("suggest-btn"), OnClick(func() { promptText.Set("Build a sleek Pomodoro timer applet for me."); submitPrompt("Build a sleek Pomodoro timer applet for me.", false) }), "Launch an applet ↗"),
			),
		)
	} else {
		turns := domain.GroupMessagesForRender(activeThread.Messages)
		msgNodes := make([]ui.Node, 0, len(turns))
		for _, turn := range turns {
			msg := turn.Anchor
			isAsst := turn.Role == "assistant"
			isSpeaking := isAsst && vui.SpeakingMsgID == msg.ID
			bubbleCls := "msg-row user"
			if isAsst {
				bubbleCls = "msg-row assistant"
				if isSpeaking {
					bubbleCls += " is-speaking"
					if vui.SpeakingDucked {
						bubbleCls += " is-ducked"
					}
				}
			}

			var imgGrid ui.Node
			if len(turn.Images) > 0 {
				thumbs := make([]ui.Node, 0, len(turn.Images))
				for idx, src := range turn.Images {
					thumbs = append(thumbs, Div(
						ClassStr("msg-img-card"),
						Img(Src(src), Attr("alt", fmt.Sprintf("Image %d", idx+1))),
						Span(ClassStr("img-badge"), fmt.Sprintf("#%d", idx+1)),
					))
				}
				imgGrid = Div(ClassStr("message-image-grid"), thumbs)
			}

			var reasoningNode ui.Node
			if turn.Reasoning != "" {
				sec := float64(turn.ReasoningMs) / 1000.0
				reasoningNode = Details(
					ClassStr("reasoning-box"),
					Summary(fmt.Sprintf("Thought for %.1fs", sec)),
					Pre(ClassStr("reasoning-text"), turn.Reasoning),
				)
			}

			var toolNodes ui.Node
			if len(turn.ToolRuns) > 0 {
				pills := make([]ui.Node, 0, len(turn.ToolRuns))
				for _, tr := range turn.ToolRuns {
					cls := "tool-pill " + tr.State
					label := tr.Name
					if tr.Summary != "" {
						label += " · " + tr.Summary
					}
					pills = append(pills, Span(ClassStr(cls), label))
				}
				toolNodes = Div(ClassStr("tool-pill-row"), pills)
			}

			var statsNode ui.Node
			if turn.Metrics != nil && (turn.Metrics.TTFT > 0 || turn.Metrics.TPS > 0 || turn.Metrics.TTSRenderSeconds > 0) {
				var parts []string
				if turn.Metrics.TTFT > 0 {
					parts = append(parts, fmt.Sprintf("TTFT %.2fs", turn.Metrics.TTFT))
				}
				if turn.Metrics.TPS > 0 {
					parts = append(parts, fmt.Sprintf("%.1f tok/s", turn.Metrics.TPS))
				}
				if turn.Metrics.TTSRenderSeconds > 0 {
					parts = append(parts, fmt.Sprintf("TTS %.2fs (%s)", turn.Metrics.TTSRenderSeconds, turn.Metrics.TTSEngine))
				}
				statsNode = Span(ClassStr("msg-stats"), strings.Join(parts, " · "))
			}

			turnContent := turn.Content
			var speakBtn ui.Node
			if isAsst && st.Voice.TTS.Available && strings.TrimSpace(turnContent) != "" {
				btnCls := "speak-btn"
				lbl := "Listen"
				if isSpeaking {
					btnCls += " playing"
					lbl = "Stop"
					if vui.SpeakingDucked {
						btnCls += " ducked"
						lbl = "Ducked"
					}
				}
				speakBtn = Button(ClassStr(btnCls), Type("button"), OnClick(func() {
					sharedVoice.SpeakFullMessage(msg.ID, turnContent, func(id string, sec float64, eng string) {
						t := findCurrentThread()
						for idx := range t.Messages {
							if t.Messages[idx].ID == id {
								if t.Messages[idx].Metrics == nil {
									t.Messages[idx].Metrics = &domain.GenerationMetrics{}
								}
								t.Messages[idx].Metrics.TTSRenderSeconds = sec
								t.Messages[idx].Metrics.TTSEngine = eng
								upsertThread(t)
								break
							}
						}
					})
				}), lbl)
			}

			var bodyContent ui.Node
			if isAsst {
				if turnContent == "" && threadRunning && turn.IsLast {
					bodyContent = Div(ClassStr("typing-dots"), Span(), Span(), Span())
				} else {
					bodyContent = renderMarkdownBlocks(turnContent)
				}
			} else {
				bodyContent = Div(ClassStr("user-text"), turnContent)
			}

			avatar := ui.Node(nil)
			if isAsst {
				avatar = Div(ClassStr("avatar-agent"), Img(Src("/agent-icon.png"), Attr("alt", "Inkling")))
			}

			msgNodes = append(msgNodes, Div(
				ClassStr(bubbleCls),
				avatar,
				Div(
					ClassStr("msg-card"),
					imgGrid,
					reasoningNode,
					toolNodes,
					bodyContent,
					Div(
						ClassStr("msg-foot"),
						Div(
							ClassStr("msg-actions"),
							speakBtn,
							Button(ClassStr("mini-btn"), Type("button"), OnClick(func() { copyToClipboard(turnContent) }), "Copy"),
							Button(ClassStr("mini-btn"), Type("button"), Disabled(threadRunning), OnClick(func() {
								t := findCurrentThread()
								if trimmed, ok := domain.TrimMessagesForRetry(t.Messages, msg.ID); ok {
									t.Messages = trimmed
									upsertThread(t)
									startTurnForThread(t)
								}
							}), "Retry"),
							Button(ClassStr("mini-btn"), Type("button"), OnClick(func() {
								if forked, ok := domain.ForkThreadAt(findCurrentThread(), msg.ID, makeID("thread"), time.Now().UnixMilli()); ok {
									saveThreads(append([]domain.Thread{forked}, threads.Get()...))
									currentThreadID.Set(forked.ID)
								}
							}), "Fork"),
						),
						statsNode,
					),
				),
			))
		}
		chatBody = Div(ClassStr("messages"), msgNodes)
	}

	// Voice status bar (with 2s aurora comet fuse + radial SVG countdown + ducked hold)
	var voiceBar ui.Node
	if vui.Phase != "idle" {
		barCls := "voice-status-bar " + vui.Phase
		if vui.CooldownActive {
			barCls += " cooling-down"
		}
		if vui.CooldownImminent {
			barCls += " imminent"
		}
		if vui.AudioDucked {
			barCls += " audio-ducked"
		}
		cancelLabel := "Cancel"
		if vui.AudioDucked {
			cancelLabel = "Resume audio"
		}
		dashOffset := fmt.Sprintf("%.2f", 56.55*(1.0-vui.CooldownProgress))
		fillScale := fmt.Sprintf("scaleX(%.4f)", vui.CooldownProgress)
		voiceBar = Div(
			ClassStr(barCls),
			Div(ClassStr("voice-eq"), Span(), Span(), Span(), Span(), Span()),
			Div(ClassStr("voice-status-copy"), Strong(vui.Label), Span(vui.Detail)),
			If(vui.CooldownActive, Div(
				ClassStr("voice-cooldown-pill"),
				Span(ClassStr("cooldown-ring-wrap"), fmt.Sprintf("%.1fs", float64(vui.CooldownRemainMs)/1000.0)),
				Attr("data-offset", dashOffset),
			)),
			Span(ClassStr("voice-timer"), fmt.Sprintf("%d:%02d", vui.ElapsedSec/60, vui.ElapsedSec%60)),
			Button(ClassStr("voice-cancel"), Type("button"), OnClick(func() { sharedVoice.CancelDictation(true) }), cancelLabel),
			Div(ClassStr("voice-cooldown-track"), Div(ID("voice-cooldown-fill"), ClassStr("voice-cooldown-fill"), Style(map[string]string{"transform": fillScale}))),
		)
	}

	// Attachments bar (images with #1..#N thumbnails + data files)
	var attBar ui.Node
	if len(attachments.Get()) > 0 {
		chips := make([]ui.Node, 0, len(attachments.Get()))
		imgIdx := 0
		for _, a := range attachments.Get() {
			att := a
			var thumb ui.Node
			if att.Kind == "image" {
				imgIdx++
				thumb = Div(ClassStr("att-thumb"), Img(Src(att.DataURL), Attr("alt", att.Name)), Span(ClassStr("img-badge"), fmt.Sprintf("#%d", imgIdx)))
			}
			chips = append(chips, Div(
				ClassStr("att-chip"),
				thumb,
				Span(att.Name),
				Button(ClassStr("mini-btn"), Type("button"), OnClick(func() {
					var kept []domain.Attachment
					for _, x := range attachments.Get() {
						if x.ID != att.ID {
							kept = append(kept, x)
						}
					}
					attachments.Set(kept)
				}), "×"),
			))
		}
		attBar = Div(ClassStr("attachment-bar"), chips)
	}

	// Quick TTS Engine & Voice selectors
	activeEngine := st.Voice.TTS.Engine
	if settingsInitialized.Get() && settingsDraft.Get().Voice.TTSEngine != "" {
		activeEngine = settingsDraft.Get().Voice.TTSEngine
	}
	if activeEngine == "" {
		activeEngine = "magpie"
	}
	voicesForEngine := []string{"Aria", "Jason", "John", "Leo", "Sofia"}
	if info, ok := st.Voice.TTS.Engines[activeEngine]; ok && len(info.Voices) > 0 {
		voicesForEngine = info.Voices
	}
	activeVoice := sharedVoice.getProfile().Speaker

	wakeBtnCls := "quick-wake"
	if vui.WakeMode != "off" {
		wakeBtnCls += " " + vui.WakeMode
	}
	micBtnCls := "mic-btn"
	if vui.Phase != "idle" {
		micBtnCls += " " + vui.Phase
	}
	composerCls := "composer"
	if vui.Phase == "recording" || vui.Phase == "connecting" {
		composerCls += " voice-listening"
	}
	if vui.WakeMode == "triggered" {
		composerCls += " wake-triggered"
	}

	// Toast stack
	var toastStack ui.Node
	if len(toasts.Get()) > 0 {
		items := make([]ui.Node, 0, len(toasts.Get()))
		for _, t := range toasts.Get() {
			items = append(items, Div(ClassStr("toast"), Strong(t.Title), P(t.Message)))
		}
		toastStack = Div(ClassStr("toast-stack"), items)
	}

	// Main workspace view (Chat or Control Deck)
	var mainContent ui.Node
	if activeView.Get() == "deck" {
		mainContent = ui.CreateElement(ControlDeckView, ControlDeckProps{
			Status:        st,
			Runtime:       rt,
			BusyAction:    busyAction.Get(),
			SearchQuery:   deckSearchQuery.Get(),
			SearchHits:    deckSearchHits.Get(),
			SearchBusy:    deckSearchBusy.Get(),
			OnClose:       func() { activeView.Set("chat") },
			OnLoadModel:   onLoadModel,
			OnUnloadModel: onUnloadModel,
			OnWarmSTT:     onWarmSTT,
			OnWarmTTS:     onWarmTTS,
			OnUnloadVoice: onUnloadVoice,
			OnSearchInput: func(v string) { deckSearchQuery.Set(v) },
			OnRunSearch: func() {
				q := strings.TrimSpace(deckSearchQuery.Get())
				if q == "" || deckSearchBusy.Get() {
					return
				}
				deckSearchBusy.Set(true)
				go func() {
					defer deckSearchBusy.Set(false)
					var res struct {
						Results []domain.SearchHit `json:"results"`
					}
					if err := httpJSON(http.MethodPost, "/api/search/call", map[string]any{
						"name":      "web_search",
						"arguments": map[string]any{"query": q, "max_results": 5},
					}, &res); err != nil {
						errMsg.Set(err.Error())
						return
					}
					deckSearchHits.Set(res.Results)
				}()
			},
		})
	} else {
		var loadBanner ui.Node
		if st.State == "loading" && st.LoadProgress != nil {
			pct := 0.0
			pctLabel := ""
			if st.LoadProgress.Percent != nil {
				pct = *st.LoadProgress.Percent
				pctLabel = fmt.Sprintf("%.0f%%", pct)
			}
			loadBanner = Div(
				ClassStr("load-banner"),
				Div(ClassStr("row between"), Span(st.LoadProgress.Stage), Span(pctLabel)),
				Progress(Attr("max", "100"), Attr("value", fmt.Sprintf("%.0f", pct))),
			)
		}

		mainContent = Div(
			ClassStr("chat-workspace"),
			loadBanner,
			If(errMsg.Get() != "", Div(ClassStr("error-banner mx"), Span(errMsg.Get()), Button(ClassStr("mini-btn"), OnClick(func() { errMsg.Set("") }), "×"))),
			Section(ID("chat-scroll"), ClassStr("chat-area"), chatBody),
			Div(
				ClassStr("composer-wrap"),
				Div(
					ClassStr(composerCls),
					voiceBar,
					attBar,
					Textarea(
						ClassStr("prompt-box"),
						Rows(2),
						Placeholder("Message Inkling… (Enter to send, Shift+Enter newline, ↑ history, Ctrl+V paste images)"),
						Value(promptText.Get()),
						OnInput(func(e ui.Event) {
							val := e.GetValue()
							promptText.Set(val)
							historyIdx.Set(-1)
							if strings.TrimSpace(val) != "" {
								maybeAutoLoadOnInput()
							}
						}),
						OnKeyDown(func(e ui.Event) {
							k := e.GetKey()
							if k == "Enter" {
								e.PreventDefault()
								submitPrompt("", false)
							} else if k == "ArrowUp" && strings.TrimSpace(promptText.Get()) == "" {
								h := promptHistory.Get()
								if len(h) > 0 {
									idx := historyIdx.Get()
									if idx < 0 {
										idx = len(h) - 1
									} else if idx > 0 {
										idx--
									}
									historyIdx.Set(idx)
									promptText.Set(h[idx])
								}
							}
						}),
					),
					Input(
						ID("gwc-file-picker"),
						Type("file"),
						Attr("multiple", true),
						Attr("accept", "image/*,.csv,.tsv,.json,.jsonl,.txt,.md,.xml,.yaml,.yml,.log,.py,.go,.sql,.html,.css"),
						Style(map[string]string{"display": "none"}),
						OnChange(func(e ui.Event) {
							el := js.Global().Get("document").Call("getElementById", "gwc-file-picker")
							if !el.IsNull() && !el.IsUndefined() {
								readJSFileList(el.Get("files"), func(incoming []domain.Attachment) {
									merged, dropped := domain.MergeAttachments(attachments.Get(), incoming)
									attachments.Set(merged)
									if dropped > 0 {
										addToast("Image limit", fmt.Sprintf("Max %d images (%d skipped).", domain.MaxImageAttachments, dropped))
									}
								})
							}
						}),
					),
					Div(
						ClassStr("composer-bottom"),
						Div(
							ClassStr("composer-tools"),
							Button(ClassStr("attach-btn"), Type("button"), Title("Attach up to 10 images or data files"), OnClick(func() { triggerHiddenFileInput("gwc-file-picker") }), "＋"),
							Label(
								ClassStr("quick-select"),
								Span("Effort"),
								Select(Value(co.ReasoningEffort),
									OnChange(func(e ui.Event) { next := co; next.ReasoningEffort = e.GetValue(); composerOpts.Set(next) }),
									optionList([]string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}, co.ReasoningEffort)),
							),
							Label(ClassStr("quick-toggle"), Input(Type("checkbox"), Checked(co.SearchEnabled), OnChange(func(e ui.Event) { next := co; next.SearchEnabled = e.IsChecked(); composerOpts.Set(next) })), Span("Web Search")),
							Label(ClassStr("quick-toggle"), Input(Type("checkbox"), Checked(co.BrowserEnabled), OnChange(func(e ui.Event) { next := co; next.BrowserEnabled = e.IsChecked(); composerOpts.Set(next) })), Span("Browser")),
							Label(ClassStr("quick-toggle"), Input(Type("checkbox"), Checked(co.FSEnabled), OnChange(func(e ui.Event) { next := co; next.FSEnabled = e.IsChecked(); composerOpts.Set(next) })), Span("Files")),
							Label(ClassStr("quick-toggle"), Input(Type("checkbox"), Checked(co.AppsEnabled), OnChange(func(e ui.Event) { next := co; next.AppsEnabled = e.IsChecked(); composerOpts.Set(next) })), Span("Apps")),
							If(st.Voice.TTS.Available, Label(ClassStr("quick-toggle"), Input(Type("checkbox"), Checked(co.AutoSpeak), OnChange(func(e ui.Event) {
								next := co
								next.AutoSpeak = e.IsChecked()
								composerOpts.Set(next)
								if next.AutoSpeak {
									localStorageSet(storageAutoSpeakKey, "1")
								} else {
									localStorageSet(storageAutoSpeakKey, "0")
								}
							})), Span("Auto-speak"))),
							If(st.Voice.TTS.Available, Label(ClassStr("quick-toggle dialog"), Input(Type("checkbox"), Checked(co.DialogMode), OnChange(func(e ui.Event) {
								next := co
								next.DialogMode = e.IsChecked()
								if next.DialogMode {
									next.AutoSpeak = true
									localStorageSet(storageAutoSpeakKey, "1")
									localStorageSet(storageDialogKey, "1")
								} else {
									localStorageSet(storageDialogKey, "0")
								}
								composerOpts.Set(next)
							})), Span("Dialog"))),
							If(st.Voice.TTS.Available, Div(
								ClassStr("quick-select"),
								Select(Value(activeEngine),
									OnChange(func(e ui.Event) { onQuickVoice(e.GetValue(), "") }),
									optionList([]string{"magpie", "kokoro", "qwen3"}, activeEngine)),
								Select(Value(activeVoice),
									OnChange(func(e ui.Event) { onQuickVoice(activeEngine, e.GetValue()) }),
									optionList(voicesForEngine, activeVoice)),
							)),
							If(st.Voice.Wake.Available, Button(ClassStr(wakeBtnCls), Type("button"),
								Title("Hands-free wake word (stays armed while speaking — say it to duck & interrupt)"),
								OnClick(func() { sharedVoice.ToggleWakeListening() }),
								Span(ClassStr("wake-dot")), Span("“"+strings.Title(sharedVoice.getWakeWord())+"”"))),
							If(st.MCP.ToolCount > 0, Label(ClassStr("quick-toggle"), Input(Type("checkbox"), Checked(co.MCPEnabled), OnChange(func(e ui.Event) { next := co; next.MCPEnabled = e.IsChecked(); composerOpts.Set(next) })), Span(fmt.Sprintf("MCP (%d)", st.MCP.ToolCount)))),
						),
						Div(
							ClassStr("composer-actions"),
							If(st.Voice.STT.Available, Button(ClassStr(micBtnCls), Type("button"), Title("Speak to Inkling (local Nemotron ASR)"), OnClick(func() { sharedVoice.ToggleDictation(promptText.Get()) }), "🎙")),
							If(threadRunning, Button(ClassStr("btn danger"), Type("button"), OnClick(func() { sharedRunner.Abort(activeThread.ID); sharedVoice.StopSpeech() }), "Stop")),
							Button(ClassStr("send-btn"), Type("button"), Disabled(threadRunning), OnClick(func() { submitPrompt("", false) }), "↑"),
						),
					),
				),
				Div(ClassStr("composer-note"), "100% GoWebComponents v8 · Python CUDA Inference · Local & Private"),
			),
		)
	}

	modeTag := "GWC Web"
	if rt.Mode == "desktop" {
		modeTag = "Desktop + Tray"
	}

	return Div(
		ClassStr("studio-shell"),
		If(sidebarOpen.Get(), Aside(
			ClassStr("sidebar"),
			Div(
				ClassStr("brand"),
				Img(Src("/agent-icon.png"), Attr("alt", "Inkling Studio")),
				Div(Strong("Inkling Studio"), Span(ClassStr("gwc-tag"), modeTag)),
			),
			Button(ClassStr("new-chat-btn"), Type("button"), OnClick(func() {
				t := newEmptyThread()
				saveThreads(append([]domain.Thread{t}, threads.Get()...))
				currentThreadID.Set(t.ID)
				activeView.Set("chat")
			}), "＋ New conversation"),
			Div(ClassStr("section-heading"), "Conversations"),
			Nav(ClassStr("thread-list"), activeItems),
			If(archivedCount > 0, Div(
				ClassStr("archived-box"),
				Button(ClassStr("archived-toggle"), Type("button"), OnClick(func() { archivedOpen.Set(!archivedOpen.Get()) }), fmt.Sprintf("Archived (%d)", archivedCount)),
				If(archivedOpen.Get(), Div(ClassStr("thread-list"), archivedItems)),
			)),
			Div(
				ClassStr("sidebar-foot"),
				Span(ClassStr(stateClass), Span(ClassStr("dot")), stateLabel),
				Button(ClassStr("icon-btn"), Type("button"), Title("Settings"), OnClick(func() { settingsOpen.Set(true) }), "⚙"),
			),
		)),
		Main(
			ClassStr("workspace"),
			Header(
				ClassStr("topbar"),
				Div(
					ClassStr("topbar-left"),
					Button(ClassStr("icon-btn"), Type("button"), Title("Toggle sidebar"), OnClick(func() { sidebarOpen.Set(!sidebarOpen.Get()) }), "☰"),
					Div(Strong(activeThread.Title), Span(ClassStr("topbar-sub"), "Inkling 2 Mini · Pure GoWebComponents v8")),
				),
				Div(
					ClassStr("topbar-right"),
					If(busyAction.Get() != "", Span(ClassStr("pill loading"), busyAction.Get())),
					If(st.GPUMemory != nil, Span(ClassStr("pill"), fmt.Sprintf("%.1f/%.0f GiB", safeAlloc(st.GPUMemory), safeDed(st.GPUMemory)))),
					Button(ClassStr(miniTabCls(activeView.Get() == "deck")), Type("button"), OnClick(func() {
						if activeView.Get() == "deck" {
							activeView.Set("chat")
						} else {
							activeView.Set("deck")
						}
					}), "Control Deck"),
					Button(ClassStr(miniTabCls(browserOpen.Get())), Type("button"), OnClick(func() {
						next := !browserOpen.Get()
						browserOpen.Set(next)
						if next {
							refreshBrowser()
						}
					}), "Browser"),
					If(st.State == "unloaded", Button(ClassStr("btn primary"), Type("button"), Disabled(busyAction.Get() != ""), OnClick(onLoadModel), "Load Model")),
					Button(ClassStr("icon-btn"), Type("button"), Title("Settings"), OnClick(func() { settingsOpen.Set(true) }), "⚙"),
				),
			),
			Div(
				ClassStr("workspace-body"),
				mainContent,
				ui.CreateElement(BrowserDrawer, BrowserPanelProps{
					Open:          browserOpen.Get(),
					State:         browserState.Get(),
					URLInput:      browserURLInput.Get(),
					ScreenshotRev: browserShotRev.Get(),
					ActiveTab:     browserTab.Get(),
					InspectorText: browserInspector.Get(),
					ConsoleExpr:   browserConsoleExpr.Get(),
					AllowChatCtrl: co.BrowserEnabled,
					OnClose:       func() { browserOpen.Set(false) },
					OnURLInput:    func(v string) { browserURLInput.Set(v) },
					OnToggleChat:  func(v bool) { next := co; next.BrowserEnabled = v; composerOpts.Set(next) },
					OnOpenURL: func() {
						u := strings.TrimSpace(browserURLInput.Get())
						if u == "" {
							return
						}
						go func() {
							var res domain.BrowserState
							if err := httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": "browser_open", "arguments": map[string]any{"url": u}}, &res); err != nil {
								errMsg.Set(err.Error())
								return
							}
							next := co
							next.BrowserEnabled = true
							composerOpts.Set(next)
							refreshBrowser()
						}()
					},
					OnBack: func() {
						go func() {
							_ = httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": "browser_back", "arguments": map[string]any{}}, nil)
							refreshBrowser()
						}()
					},
					OnReload:      refreshBrowser,
					OnRefreshView: refreshBrowser,
					OnEndSession: func() {
						go func() {
							_ = httpJSON(http.MethodPost, "/api/browser/close", map[string]any{}, nil)
							browserState.Set(domain.BrowserState{Message: "Browser session closed."})
						}()
					},
					OnSelectTab: func(tab string) {
						browserTab.Set(tab)
						if tab == "dom" {
							go func() {
								var res map[string]any
								if err := httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": "browser_dom", "arguments": map[string]any{}}, &res); err == nil {
									browserInspector.Set(fmt.Sprintf("%v", res["text"]))
								}
							}()
						} else if tab == "console" {
							go func() {
								var res map[string]any
								if err := httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": "browser_console", "arguments": map[string]any{}}, &res); err == nil {
									browserInspector.Set(fmt.Sprintf("%v", res["messages"]))
								}
							}()
						}
					},
					OnConsoleInput: func(v string) { browserConsoleExpr.Set(v) },
					OnRunConsole: func() {
						expr := strings.TrimSpace(browserConsoleExpr.Get())
						if expr == "" {
							return
						}
						go func() {
							var res map[string]any
							if err := httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": "browser_evaluate", "arguments": map[string]any{"expression": expr}}, &res); err == nil {
								browserInspector.Set(fmt.Sprintf("%v", res))
							}
						}()
					},
				}),
			),
		),
		ui.CreateElement(SettingsDrawer, SettingsPanelProps{
			Open:            settingsOpen.Get(),
			Status:          st,
			Draft:           settingsDraft.Get(),
			MCPText:         mcpText.Get(),
			Memories:        memories.Get(),
			BusyAction:      busyAction.Get(),
			OnClose:         func() { settingsOpen.Set(false) },
			OnDraftChange:   func(next domain.Settings) { settingsDraft.Set(next) },
			OnMCPTextChange: func(v string) { mcpText.Set(v) },
			OnSaveSettings: func() {
				servers, err := parseMCPJSON(mcpText.Get())
				if err != nil {
					errMsg.Set("Invalid MCP servers JSON: " + err.Error())
					return
				}
				d := settingsDraft.Get()
				d.McpServers = servers
				settingsDraft.Set(d)
				doAction("Saving settings…", http.MethodPut, "/api/settings", d)
				addToast("Settings saved", "Your settings have been written to settings.json.")
			},
			OnLoadModel:   onLoadModel,
			OnUnloadModel: onUnloadModel,
			OnWarmSTT:     onWarmSTT,
			OnWarmTTS:     onWarmTTS,
			OnUnloadVoice: onUnloadVoice,
			OnQuickVoice:  onQuickVoice,
			OnDeleteMemory: func(id string) {
				go func() {
					_ = httpJSON(http.MethodDelete, "/api/memory/"+id, nil, nil)
					loadMemories()
				}()
			},
			OnReconnectMCP: func() { doAction("Reconnecting MCP…", http.MethodPost, "/api/mcp/refresh", map[string]any{}) },
		}),
		toastStack,
	)
}

func main() {
	// Hide boot banner once GoWebComponents v8 mounts.
	if b := js.Global().Get("document").Call("getElementById", "boot-banner"); !b.IsNull() && !b.IsUndefined() {
		b.Set("hidden", true)
	}
	ui.Render(ui.CreateElement(App), "#app")
	select {}
}
