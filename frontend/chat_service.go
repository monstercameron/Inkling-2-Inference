//go:build js && wasm

// Browser-side chat/tool-loop transport adapter. Delegates all prompt assembly,
// skill selection, attachment rules, and tool summarization to internal/domain.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"inkling-studio/internal/domain"
)

type ChatCallbacks struct {
	OnThreadUpdate     func(thread domain.Thread)
	OnThreadLiveUpdate func(thread domain.Thread)
	// OnThreadPatch applies fn to the latest stored copy of a thread. Work that
	// lands after the turn (TTS metrics, title refinement) must use it: the
	// runner's snapshot is stale once the user sends another message.
	OnThreadPatch  func(threadID string, fn func(*domain.Thread))
	OnBrowserOpen  func(state domain.BrowserState)
	OnVoiceChanged func()
	OnStatusSync   func()
	OnMemorySync   func()
	OnNotify       func(title, msg string)
	OnError        func(err string)
}

type firedReminder struct {
	rem     domain.ScheduledReminder
	firedAt time.Time
}

type ChatRunner struct {
	mu               sync.Mutex
	cancels          map[string]context.CancelFunc
	staticTools      map[string][]map[string]any
	reminders        *domain.ReminderManager
	pendingReminders map[string][]firedReminder
	onReminderAlert  func(rem domain.ScheduledReminder)
	onReminderFired  func(rem domain.ScheduledReminder, firedAt time.Time, alreadyAlerted bool)
}

func NewChatRunner() *ChatRunner {
	cr := &ChatRunner{
		cancels:          map[string]context.CancelFunc{},
		staticTools:      map[string][]map[string]any{},
		pendingReminders: map[string][]firedReminder{},
	}
	cr.reminders = domain.NewReminderManager(cr.handleReminderFired)
	return cr
}

func (cr *ChatRunner) SetOnReminderAlert(fn func(rem domain.ScheduledReminder)) {
	cr.mu.Lock()
	cr.onReminderAlert = fn
	cr.mu.Unlock()
}

func (cr *ChatRunner) SetOnReminderFired(fn func(rem domain.ScheduledReminder, firedAt time.Time, alreadyAlerted bool)) {
	cr.mu.Lock()
	cr.onReminderFired = fn
	cr.mu.Unlock()
}

func (cr *ChatRunner) CancelThreadReminders(threadID string) {
	if cr.reminders != nil {
		cr.reminders.CancelThread(threadID)
	}
	cr.mu.Lock()
	delete(cr.pendingReminders, threadID)
	cr.mu.Unlock()
}

func (cr *ChatRunner) handleReminderFired(rem domain.ScheduledReminder, firedAt time.Time) {
	if rem.Sound {
		playWakeChime("send")
	}
	browserNotify(rem.Title, rem.Message)

	cr.mu.Lock()
	_, busy := cr.cancels[rem.ThreadID]
	alertFn := cr.onReminderAlert
	firedFn := cr.onReminderFired
	if busy {
		cr.pendingReminders[rem.ThreadID] = append(cr.pendingReminders[rem.ThreadID], firedReminder{
			rem:     rem,
			firedAt: firedAt,
		})
	}
	cr.mu.Unlock()

	if busy {
		if alertFn != nil {
			alertFn(rem)
		}
		return
	}
	if firedFn != nil {
		firedFn(rem, firedAt, false)
	} else if alertFn != nil {
		alertFn(rem)
	}
}

func argString(args map[string]any, key string) string {
	v, ok := args[key]
	if !ok || v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprint(v)
}

func argFloat(args map[string]any, key string) (float64, bool) {
	v, ok := args[key]
	if !ok || v == nil {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	}
	return 0, false
}

func argBool(args map[string]any, key string, fallback bool) bool {
	v, ok := args[key]
	if !ok || v == nil {
		return fallback
	}
	if b, ok := v.(bool); ok {
		return b
	}
	return fallback
}

func (cr *ChatRunner) IsRunning(threadID string) bool {
	cr.mu.Lock()
	defer cr.mu.Unlock()
	_, ok := cr.cancels[threadID]
	return ok
}

func (cr *ChatRunner) RunningIDs() map[string]bool {
	cr.mu.Lock()
	defer cr.mu.Unlock()
	out := make(map[string]bool, len(cr.cancels))
	for id := range cr.cancels {
		out[id] = true
	}
	return out
}

func (cr *ChatRunner) Abort(threadID string) bool {
	cr.mu.Lock()
	cancel, ok := cr.cancels[threadID]
	if ok {
		delete(cr.cancels, threadID)
	}
	cr.mu.Unlock()
	if ok && cancel != nil {
		cancel()
		return true
	}
	return false
}

func (cr *ChatRunner) Run(
	thread domain.Thread,
	st domain.StudioStatus,
	opts domain.ComposerOptions,
	memorySummary string,
	browserState domain.BrowserState,
	vc *VoiceController,
	cb ChatCallbacks,
) {
	if cr.IsRunning(thread.ID) {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	cr.mu.Lock()
	cr.cancels[thread.ID] = cancel
	cr.mu.Unlock()

	if cb.OnThreadPatch == nil {
		cb.OnThreadPatch = func(string, func(*domain.Thread)) {}
	}
	go func() {
		defer func() {
			cr.mu.Lock()
			delete(cr.cancels, thread.ID)
			var nextRem *firedReminder
			if q := cr.pendingReminders[thread.ID]; len(q) > 0 {
				item := q[0]
				nextRem = &item
				if len(q) == 1 {
					delete(cr.pendingReminders, thread.ID)
				} else {
					cr.pendingReminders[thread.ID] = q[1:]
				}
			}
			firedFn := cr.onReminderFired
			cr.mu.Unlock()
			cancel()
			if nextRem != nil && firedFn != nil {
				go firedFn(nextRem.rem, nextRem.firedAt, true)
			}
		}()

		respMsg := domain.ChatMessage{ID: makeID("msg"), Role: "assistant"}
		thread.Messages = append(thread.Messages, respMsg)
		thread.UpdatedAt = time.Now().UnixMilli()
		cb.OnThreadUpdate(thread)

		// Auto-load Inkling 2 Mini on GPU transparently if unloaded or still loading.
		if st.State != "loaded" {
			if st.State != "loading" {
				go func() {
					_ = httpJSON(http.MethodPost, "/api/model/load", map[string]any{}, nil)
					if cb.OnStatusSync != nil {
						cb.OnStatusSync()
					}
				}()
			}
			for {
				if ctx.Err() != nil {
					return
				}
				var latest domain.StudioStatus
				if err := httpJSON(http.MethodGet, "/api/status", nil, &latest); err == nil {
					st = latest
					if latest.State == "loaded" {
						if cb.OnStatusSync != nil {
							cb.OnStatusSync()
						}
						break
					}
					if latest.State == "error" {
						msg := "Model failed to load."
						if latest.Error != nil && *latest.Error != "" {
							msg = *latest.Error
						}
						cur := &thread.Messages[len(thread.Messages)-1]
						cur.Content = msg
						cur.Error = true
						cb.OnThreadUpdate(thread)
						if cb.OnError != nil {
							cb.OnError(msg)
						}
						return
					}
				}
				select {
				case <-ctx.Done():
					return
				case <-time.After(150 * time.Millisecond):
				}
			}
		}

		var speech *SpeechRun
		wantVoice := (opts.AutoSpeak || opts.DialogMode) && st.Voice.TTS.Available && vc != nil
		onSpeechMetrics := func(msgID string, sec float64, engine string) {
			// Keep the runner's copy in step (it is republished while the turn
			// runs), and patch the stored thread, which may have moved on.
			for idx := range thread.Messages {
				if thread.Messages[idx].ID == msgID {
					thread.Messages[idx].Metrics = domain.WithTTSMetrics(thread.Messages[idx].Metrics, sec, engine)
					break
				}
			}
			cb.OnThreadPatch(thread.ID, func(t *domain.Thread) {
				for idx := range t.Messages {
					if t.Messages[idx].ID == msgID {
						t.Messages[idx].Metrics = domain.WithTTSMetrics(t.Messages[idx].Metrics, sec, engine)
						return
					}
				}
			})
		}
		if wantVoice {
			var latestPrompt string
			var recentHistory []string
			for i := len(thread.Messages) - 2; i >= 0; i-- {
				m := thread.Messages[i]
				if m.Error || m.Role == "tool" {
					continue
				}
				txt := strings.TrimSpace(m.Content)
				if txt == "" {
					continue
				}
				if latestPrompt == "" && m.Role == "user" {
					latestPrompt = txt
					continue
				}
				if latestPrompt != "" && len(recentHistory) < 2 {
					roleLabel := "User"
					if m.Role == "assistant" {
						roleLabel = "Assistant"
					}
					recentHistory = append([]string{roleLabel + ": " + domain.PreviewText(txt, 220)}, recentHistory...)
				}
			}
			speech = vc.StartStreamingSpeech(respMsg.ID, onSpeechMetrics)
			speech.StartThinkingMask(vc, latestPrompt, recentHistory, opts.DialogMode)
		}

		// Gather enabled tool schemas concurrently; static backend tool catalogs are cached
		// after the first fetch so subsequent turns incur zero pre-send HTTP round-trips.
		type toolResp struct {
			Tools []map[string]any `json:"tools"`
		}
		fetchTools := func(path string, cacheable bool) []map[string]any {
			if cacheable {
				cr.mu.Lock()
				cached, ok := cr.staticTools[path]
				cr.mu.Unlock()
				if ok {
					return cached
				}
			}
			var tr toolResp
			if err := httpJSON(http.MethodGet, path, nil, &tr); err == nil {
				if cacheable && len(tr.Tools) > 0 {
					cr.mu.Lock()
					cr.staticTools[path] = tr.Tools
					cr.mu.Unlock()
				}
				return tr.Tools
			}
			return nil
		}
		var browserTools, fsTools, mcpTools, notifyTools, appletTools, memoryTools, journalTools, notepadTools, statsTools, mathTools, voiceTools, searchTools, extTools []map[string]any
		var wg sync.WaitGroup
		fetchAsync := func(enabled bool, path string, cacheable bool, dst *[]map[string]any) {
			if !enabled {
				return
			}
			if cacheable {
				cr.mu.Lock()
				cached, ok := cr.staticTools[path]
				cr.mu.Unlock()
				if ok {
					*dst = cached
					return
				}
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				*dst = fetchTools(path, cacheable)
			}()
		}
		fetchAsync(opts.BrowserEnabled, "/api/browser/tools", true, &browserTools)
		if opts.BrowserEnabled {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var live domain.BrowserState
				if err := httpJSON(http.MethodGet, "/api/browser/status", nil, &live); err == nil {
					browserState = live
				}
			}()
		}
		fetchAsync(opts.FSEnabled && st.FS.ToolCount > 0, "/api/fs/tools", true, &fsTools)
		fetchAsync(opts.MCPEnabled && st.MCP.ToolCount > 0, "/api/mcp/tools", false, &mcpTools)
		fetchAsync(st.Notify.ToolCount > 0, "/api/notify/tools", true, &notifyTools)
		fetchAsync(opts.AppsEnabled && st.Applets.ToolCount > 0, "/api/applets/tools", true, &appletTools)
		fetchAsync(st.Memory.ToolCount > 0, "/api/memory/tools", true, &memoryTools)
		fetchAsync(st.Journal.ToolCount > 0, "/api/journal/tools", true, &journalTools)
		fetchAsync(st.Notepad.ToolCount > 0, "/api/notepad/tools", true, &notepadTools)
		fetchAsync(st.Stats.ToolCount > 0, "/api/stats/tools", true, &statsTools)
		fetchAsync(st.Math.ToolCount > 0, "/api/math/tools", true, &mathTools)
		fetchAsync(st.Voice.ToolCount > 0, "/api/voice/tools", true, &voiceTools)
		fetchAsync(opts.SearchEnabled && st.Search.ToolCount > 0, "/api/search/tools", true, &searchTools)
		fetchAsync(st.Extensions.ToolCount > 0, "/api/extensions/tools", false, &extTools)
		wg.Wait()

		nameSet := func(list []map[string]any) map[string]bool {
			m := map[string]bool{}
			for _, t := range list {
				if fn, ok := t["function"].(map[string]any); ok {
					if name, ok := fn["name"].(string); ok {
						m[name] = true
					}
				}
			}
			return m
		}
		browserSet := nameSet(browserTools)
		fsSet := nameSet(fsTools)
		mcpSet := nameSet(mcpTools)
		notifySet := nameSet(notifyTools)
		appletSet := nameSet(appletTools)
		memorySet := nameSet(memoryTools)
		journalSet := nameSet(journalTools)
		notepadSet := nameSet(notepadTools)
		statsSet := nameSet(statsTools)
		mathSet := nameSet(mathTools)
		voiceSet := nameSet(voiceTools)
		searchSet := nameSet(searchTools)
		extSet := nameSet(extTools)

		allTools := make([]map[string]any, 0)
		for _, g := range [][]map[string]any{browserTools, fsTools, mcpTools, notifyTools, appletTools, memoryTools, journalTools, notepadTools, statsTools, mathTools, voiceTools, searchTools, extTools} {
			allTools = append(allTools, g...)
		}

		maxRounds := 5
		if len(browserTools) > 0 {
			maxRounds = 8
		}
		turnStartIdx := len(thread.Messages) - 1
		sysPrompt := ""
		if st.Settings != nil {
			sysPrompt = st.Settings.Generation.SystemPrompt
		}
		completedCleanly := false

		for round := 0; round <= maxRounds; round++ {
			if ctx.Err() != nil {
				break
			}
			sysMsgs := domain.BuildSystemMessages(
				sysPrompt,
				memorySummary,
				opts,
				len(searchTools) > 0,
				len(fsTools) > 0,
				len(browserTools) > 0,
				len(mathTools) > 0,
				browserState,
			)
			apiMsgs := append([]map[string]any(nil), sysMsgs...)
			for idx := 0; idx < len(thread.Messages)-1; idx++ {
				m := thread.Messages[idx]
				if m.Error {
					continue
				}
				apiMsgs = append(apiMsgs, domain.BuildOpenAIMessage(m, idx >= turnStartIdx))
			}
			if round == maxRounds && len(allTools) > 0 {
				apiMsgs = append(apiMsgs, map[string]any{
					"role":    "system",
					"content": "You have gathered enough tool data. Deliver your complete answer now without further tool calls.",
				})
			}

			skills := domain.BuildSkills(
				opts,
				len(searchTools) > 0,
				len(fsTools) > 0,
				len(notifyTools) > 0,
				len(memoryTools) > 0,
				len(journalTools) > 0,
				len(notepadTools) > 0,
				len(statsTools) > 0,
				len(mathTools) > 0,
				len(voiceTools) > 0,
			)
			activeModel := strings.TrimSpace(st.ActiveModel)
			if activeModel == "" {
				activeModel = "inkling-2-mini"
			}
			body := map[string]any{
				"model":            activeModel,
				"messages":         apiMsgs,
				"stream":           true,
				"reasoning_effort": opts.ReasoningEffort,
				"skills":           skills,
			}
			if len(allTools) > 0 && round < maxRounds {
				body["tools"] = allTools
			} else if len(allTools) > 0 {
				body["tool_choice"] = "none"
			}

			var calls []domain.ToolCall
			var reasonStart time.Time
			reasonDone := false
			lastRender := time.Time{}
			var contentBuf, reasonBuf strings.Builder

			err := fetchSSEStream(ctx, "/v1/chat/completions", body, func(line string) error {
				var ev struct {
					Error *struct {
						Message string `json:"message"`
					} `json:"error"`
					Choices []struct {
						Delta struct {
							Content          string `json:"content"`
							ReasoningContent string `json:"reasoning_content"`
							ToolCalls        []struct {
								Index    int    `json:"index"`
								ID       string `json:"id"`
								Type     string `json:"type"`
								Function struct {
									Name      string `json:"name"`
									Arguments string `json:"arguments"`
								} `json:"function"`
							} `json:"tool_calls"`
						} `json:"delta"`
					} `json:"choices"`
					Metrics *domain.GenerationMetrics `json:"metrics"`
				}
				if err := json.Unmarshal([]byte(line), &ev); err != nil {
					return nil
				}
				if ev.Error != nil && ev.Error.Message != "" {
					return fmt.Errorf("%s", ev.Error.Message)
				}
				cur := &thread.Messages[len(thread.Messages)-1]
				if len(ev.Choices) > 0 {
					d := ev.Choices[0].Delta
					if d.ReasoningContent != "" {
						if reasonStart.IsZero() {
							reasonStart = time.Now()
						}
						reasonBuf.WriteString(d.ReasoningContent)
						cur.ReasoningMs = time.Since(reasonStart).Milliseconds()
					}
					if d.Content != "" {
						if !reasonStart.IsZero() && !reasonDone {
							cur.ReasoningMs = time.Since(reasonStart).Milliseconds()
							reasonDone = true
						}
						contentBuf.WriteString(d.Content)
						if speech != nil {
							speech.Feed(contentBuf.String())
						}
					}
					for _, tc := range d.ToolCalls {
						for len(calls) <= tc.Index {
							calls = append(calls, domain.ToolCall{Type: "function"})
						}
						calls[tc.Index].ID += tc.ID
						calls[tc.Index].Function.Name += tc.Function.Name
						calls[tc.Index].Function.Arguments += tc.Function.Arguments
					}
				}
				if ev.Metrics != nil {
					// TTS timing may already have landed on this message.
					m := *ev.Metrics
					if cur.Metrics != nil {
						m.TTSRenderSeconds, m.TTSEngine = cur.Metrics.TTSRenderSeconds, cur.Metrics.TTSEngine
					}
					cur.Metrics = &m
				}
				if time.Since(lastRender) >= 16*time.Millisecond {
					cur.Content = contentBuf.String()
					cur.Reasoning = reasonBuf.String()
					lastRender = time.Now()
					if cb.OnThreadLiveUpdate != nil {
						cb.OnThreadLiveUpdate(thread)
					} else {
						cb.OnThreadUpdate(thread)
					}
				}
				return nil
			})
			{
				cur := &thread.Messages[len(thread.Messages)-1]
				cur.Content = contentBuf.String()
				cur.Reasoning = reasonBuf.String()
			}
			if err != nil {
				if ctx.Err() == nil {
					cur := &thread.Messages[len(thread.Messages)-1]
					cur.Content = strings.TrimSpace(cur.Content + "\n" + err.Error())
					cur.Error = true
					cb.OnError(err.Error())
				}
				if speech != nil {
					vc.StopSpeech()
					speech = nil
				}
				cb.OnThreadUpdate(thread)
				return
			}

			cb.OnThreadUpdate(thread)
			if len(calls) == 0 {
				completedCleanly = true
				break
			}

			// Execute tool calls in this round
			cur := &thread.Messages[len(thread.Messages)-1]
			cur.ToolCalls = calls
			cur.ToolRuns = make([]domain.ToolRunInfo, len(calls))
			for idx, c := range calls {
				cur.ToolRuns[idx] = domain.ToolRunInfo{Name: c.Function.Name, State: "running"}
			}
			cb.OnThreadUpdate(thread)

			// Execute independent read/remote tool calls concurrently when multiple calls arrive in one round.
			type toolOutcome struct {
				runInfo domain.ToolRunInfo
				msg     domain.ChatMessage
			}
			outcomes := make([]toolOutcome, len(calls))
			allParallelSafe := len(calls) > 1
			for _, c := range calls {
				if browserSet[c.Function.Name] || voiceSet[c.Function.Name] || notifySet[c.Function.Name] {
					allParallelSafe = false
					break
				}
			}
			execOne := func(idx int, c domain.ToolCall) {
				started := time.Now()
				args := map[string]any{}
				_ = json.Unmarshal([]byte(c.Function.Arguments), &args)
				result := map[string]any{}
				var toolErr error
				switch {
				case searchSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/search/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case fsSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/fs/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case mcpSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/mcp/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case memorySet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/memory/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
					if cb.OnMemorySync != nil {
						cb.OnMemorySync()
					}
				case journalSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/journal/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case notepadSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/notepad/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case statsSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/stats/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case mathSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/math/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
				case voiceSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/voice/call", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
					if c.Function.Name == "voice_set" && cb.OnVoiceChanged != nil {
						cb.OnVoiceChanged()
						if speech != nil && vc != nil && vc.getProfile != nil {
							speech.RefreshProfile(vc.getProfile())
						}
					}
				case browserSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/browser/action", map[string]any{"name": c.Function.Name, "arguments": args}, &result)
					if toolErr == nil {
						if urlStr, ok := result["url"].(string); ok && urlStr != "" {
							browserState.Open = true
							browserState.URL = urlStr
							if titleStr, ok := result["title"].(string); ok {
								browserState.Title = titleStr
							}
						} else {
							var live domain.BrowserState
							if err := httpJSON(http.MethodGet, "/api/browser/status", nil, &live); err == nil {
								browserState = live
							}
						}
						if browserState.Open {
							browserState.Message = browserState.Title
							if browserState.Message == "" {
								browserState.Message = browserState.URL
							}
							if cb.OnBrowserOpen != nil {
								cb.OnBrowserOpen(browserState)
							}
						}
					}
				case notifySet[c.Function.Name]:
					nowISO := time.Now().Format(time.RFC3339)
					switch c.Function.Name {
					case "notify_schedule":
						title := argString(args, "title")
						msg := argString(args, "message")
						ctxNote := argString(args, "context")
						delaySec, _ := argFloat(args, "delay_seconds")
						sound := argBool(args, "sound", true)
						rem, err := cr.reminders.Schedule(domain.ScheduleReminderRequest{
							ThreadID:     thread.ID,
							Title:        title,
							Message:      msg,
							Context:      ctxNote,
							DelaySeconds: delaySec,
							Sound:        sound,
						})
						if err != nil {
							toolErr = err
						} else {
							result = map[string]any{
								"ok":                true,
								"id":                rem.ID,
								"thread_id":         rem.ThreadID,
								"title":             rem.Title,
								"message":           rem.Message,
								"context":           rem.Context,
								"delay_seconds":     rem.DelaySeconds,
								"scheduled_seconds": rem.DelaySeconds,
								"sound":             rem.Sound,
								"current_time_iso":  rem.ScheduledAtISO,
								"fire_at_iso":       rem.FireAtISO,
								"fires_in_thread":   true,
							}
						}
					case "notify_list":
						allThreads := argBool(args, "all_threads", false)
						items := cr.reminders.List(thread.ID, allThreads)
						result = map[string]any{
							"ok":               true,
							"count":            len(items),
							"reminders":        items,
							"current_time_iso": nowISO,
						}
					case "notify_update":
						req := domain.UpdateReminderRequest{
							ID:       argString(args, "id"),
							ThreadID: thread.ID,
						}
						if v, ok := argFloat(args, "adjust_seconds"); ok {
							req.AdjustSeconds = &v
						}
						if v, ok := argFloat(args, "delay_seconds"); ok {
							req.DelaySeconds = &v
						}
						if _, ok := args["title"]; ok {
							s := argString(args, "title")
							req.Title = &s
						}
						if _, ok := args["message"]; ok {
							s := argString(args, "message")
							req.Message = &s
						}
						if _, ok := args["context"]; ok {
							s := argString(args, "context")
							req.Context = &s
						}
						if _, ok := args["sound"]; ok {
							b := argBool(args, "sound", true)
							req.Sound = &b
						}
						rem, err := cr.reminders.Update(req)
						if err != nil {
							toolErr = err
						} else {
							result = map[string]any{
								"ok":                true,
								"id":                rem.ID,
								"thread_id":         rem.ThreadID,
								"title":             rem.Title,
								"message":           rem.Message,
								"context":           rem.Context,
								"delay_seconds":     rem.DelaySeconds,
								"remaining_seconds": rem.RemainingSeconds,
								"sound":             rem.Sound,
								"current_time_iso":  nowISO,
								"fire_at_iso":       rem.FireAtISO,
							}
						}
					case "notify_cancel":
						id := argString(args, "id")
						all := argBool(args, "all", false)
						cancelled, err := cr.reminders.Cancel(id, thread.ID, all)
						if err != nil {
							toolErr = err
						} else {
							ids := make([]string, 0, len(cancelled))
							for _, item := range cancelled {
								ids = append(ids, item.ID)
							}
							result = map[string]any{
								"ok":               true,
								"cancelled_count":  len(cancelled),
								"cancelled_ids":    ids,
								"current_time_iso": nowISO,
							}
						}
					default: // notify_send
						title := argString(args, "title")
						msg := argString(args, "message")
						sound := argBool(args, "sound", true)
						if sound {
							playWakeChime("send")
						}
						browserNotify(title, msg)
						if cb.OnNotify != nil {
							cb.OnNotify(title, msg)
						}
						result = map[string]any{
							"ok":               true,
							"title":            title,
							"message":          msg,
							"current_time_iso": nowISO,
						}
					}
				case appletSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/applets/call", map[string]any{
						"name":      c.Function.Name,
						"arguments": args,
					}, &result)
				case extSet[c.Function.Name]:
					toolErr = httpJSON(http.MethodPost, "/api/extensions/call", map[string]any{
						"name":      c.Function.Name,
						"arguments": args,
					}, &result)
				default:
					toolErr = fmt.Errorf("tool %s is not enabled", c.Function.Name)
				}
				if toolErr != nil {
					result = map[string]any{"error": toolErr.Error()}
				}
				ok, summary := domain.SummarizeToolResult(c.Function.Name, result)
				stateStr := "done"
				if !ok {
					stateStr = "error"
				}
				rawRes, _ := json.Marshal(result)
				resText := string(rawRes)
				if len(resText) > 12000 {
					resText = resText[:12000]
				}
				outcomes[idx] = toolOutcome{
					runInfo: domain.ToolRunInfo{
						Name:       c.Function.Name,
						State:      stateStr,
						DurationMs: time.Since(started).Milliseconds(),
						Summary:    summary,
					},
					msg: domain.ChatMessage{
						ID:         makeID("tool"),
						Role:       "tool",
						ToolName:   c.Function.Name,
						ToolCallID: c.ID,
						Content:    resText,
					},
				}
			}
			if allParallelSafe {
				var twg sync.WaitGroup
				for idx, c := range calls {
					twg.Add(1)
					go func(i int, tc domain.ToolCall) {
						defer twg.Done()
						execOne(i, tc)
					}(idx, c)
				}
				twg.Wait()
				for idx := range calls {
					cur.ToolRuns[idx] = outcomes[idx].runInfo
					thread.Messages = append(thread.Messages, outcomes[idx].msg)
				}
				cb.OnThreadUpdate(thread)
			} else {
				for idx, c := range calls {
					if ctx.Err() != nil {
						break
					}
					execOne(idx, c)
					cur.ToolRuns[idx] = outcomes[idx].runInfo
					thread.Messages = append(thread.Messages, outcomes[idx].msg)
					cb.OnThreadUpdate(thread)
				}
			}

			// Prepare next assistant message for follow-up round
			nextMsg := domain.ChatMessage{ID: makeID("msg"), Role: "assistant"}
			thread.Messages = append(thread.Messages, nextMsg)
			if speech != nil {
				vc.RetargetSpeech(speech, nextMsg.ID)
			}
			cb.OnThreadUpdate(thread)
		}

		if completedCleanly && speech != nil {
			last := thread.Messages[len(thread.Messages)-1]
			speech.Finish(last.Content)
		} else if speech != nil {
			vc.StopSpeech()
		}

		// Auto-refine title after 3 user turns if not custom
		if completedCleanly && !thread.TitleCustom && !thread.TitleRefined && domain.CountUserTurns(thread) >= 3 {
			thread.TitleRefined = true
			cb.OnThreadPatch(thread.ID, func(t *domain.Thread) { t.TitleRefined = true })
			go func(t domain.Thread) {
				var summary strings.Builder
				for _, m := range t.Messages {
					if m.Role == "user" {
						summary.WriteString("- " + m.Content + "\n")
					}
				}
				var out struct {
					Choices []struct {
						Message struct {
							Content string `json:"content"`
						} `json:"message"`
					} `json:"choices"`
				}
				if err := httpJSON(http.MethodPost, "/v1/chat/completions", map[string]any{
					"model":            "inkling-2-mini",
					"reasoning_effort": "none",
					"max_tokens":       24,
					"stream":           false,
					"messages": []map[string]any{
						{"role": "system", "content": "Generate a concise 3-5 word conversation title. Output only the title."},
						{"role": "user", "content": summary.String()},
					},
				}, &out); err == nil && len(out.Choices) > 0 {
					if refined := domain.SanitizeTitle(out.Choices[0].Message.Content); refined != "New conversation" {
						cb.OnThreadPatch(t.ID, func(latest *domain.Thread) {
							if !latest.TitleCustom { // the user may have renamed it meanwhile
								latest.Title = refined
							}
						})
					}
				}
			}(thread)
		}
	}()
}
