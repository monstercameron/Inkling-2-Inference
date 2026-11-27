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
	OnBrowserOpen      func(state domain.BrowserState)
	OnVoiceChanged     func()
	OnStatusSync       func()
	OnMemorySync       func()
	OnNotify           func(title, msg string)
	OnError            func(err string)
}

type ChatRunner struct {
	mu      sync.Mutex
	cancels map[string]context.CancelFunc
}

func NewChatRunner() *ChatRunner {
	return &ChatRunner{cancels: map[string]context.CancelFunc{}}
}

func (cr *ChatRunner) IsRunning(threadID string) bool {
	cr.mu.Lock()
	defer cr.mu.Unlock()
	_, ok := cr.cancels[threadID]
	return ok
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

	go func() {
		defer func() {
			cr.mu.Lock()
			delete(cr.cancels, thread.ID)
			cr.mu.Unlock()
			cancel()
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
				case <-time.After(450 * time.Millisecond):
				}
			}
		}

		var speech *SpeechRun
		wantVoice := (opts.AutoSpeak || opts.DialogMode) && st.Voice.TTS.Available && vc != nil
		onSpeechMetrics := func(msgID string, sec float64, engine string) {
			for idx := range thread.Messages {
				if thread.Messages[idx].ID == msgID {
					if thread.Messages[idx].Metrics == nil {
						thread.Messages[idx].Metrics = &domain.GenerationMetrics{}
					}
					thread.Messages[idx].Metrics.TTSRenderSeconds = sec
					thread.Messages[idx].Metrics.TTSEngine = engine
					cb.OnThreadUpdate(thread)
					break
				}
			}
		}
		if wantVoice {
			speech = vc.StartStreamingSpeech(respMsg.ID, onSpeechMetrics)
			speech.StartThinkingMask(vc)
		}

		// Gather enabled tool schemas concurrently (eliminates 6-8 sequential round-trips per turn).
		type toolResp struct {
			Tools []map[string]any `json:"tools"`
		}
		fetchTools := func(path string) []map[string]any {
			var tr toolResp
			if err := httpJSON(http.MethodGet, path, nil, &tr); err == nil {
				return tr.Tools
			}
			return nil
		}
		var browserTools, fsTools, mcpTools, notifyTools, appletTools, memoryTools, voiceTools, searchTools []map[string]any
		var wg sync.WaitGroup
		fetchAsync := func(enabled bool, path string, dst *[]map[string]any) {
			if !enabled {
				return
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				*dst = fetchTools(path)
			}()
		}
		fetchAsync(opts.BrowserEnabled, "/api/browser/tools", &browserTools)
		fetchAsync(opts.FSEnabled && st.FS.ToolCount > 0, "/api/fs/tools", &fsTools)
		fetchAsync(opts.MCPEnabled && st.MCP.ToolCount > 0, "/api/mcp/tools", &mcpTools)
		fetchAsync(st.Notify.ToolCount > 0, "/api/notify/tools", &notifyTools)
		fetchAsync(opts.AppsEnabled && st.Applets.ToolCount > 0, "/api/applets/tools", &appletTools)
		fetchAsync(st.Memory.ToolCount > 0, "/api/memory/tools", &memoryTools)
		fetchAsync(st.Voice.ToolCount > 0, "/api/voice/tools", &voiceTools)
		fetchAsync(opts.SearchEnabled && st.Search.ToolCount > 0, "/api/search/tools", &searchTools)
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
		voiceSet := nameSet(voiceTools)
		searchSet := nameSet(searchTools)

		allTools := make([]map[string]any, 0)
		for _, g := range [][]map[string]any{browserTools, fsTools, mcpTools, notifyTools, appletTools, memoryTools, voiceTools, searchTools} {
			allTools = append(allTools, g...)
		}

		maxRounds := 2
		if len(searchTools) > 0 {
			maxRounds = 4
		}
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
				len(voiceTools) > 0,
			)
			body := map[string]any{
				"model":            "inkling-2-mini",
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
						cur.Reasoning += d.ReasoningContent
						cur.ReasoningMs = time.Since(reasonStart).Milliseconds()
					}
					if d.Content != "" {
						if !reasonStart.IsZero() && !reasonDone {
							cur.ReasoningMs = time.Since(reasonStart).Milliseconds()
							reasonDone = true
						}
						cur.Content += d.Content
						if speech != nil {
							speech.Feed(cur.Content)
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
					cur.Metrics = ev.Metrics
				}
				if time.Since(lastRender) >= 60*time.Millisecond {
					lastRender = time.Now()
					if cb.OnThreadLiveUpdate != nil {
						cb.OnThreadLiveUpdate(thread)
					} else {
						cb.OnThreadUpdate(thread)
					}
				}
				return nil
			})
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

			for idx, c := range calls {
				if ctx.Err() != nil {
					break
				}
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
					if urlStr, ok := result["url"].(string); ok {
						browserState.Open = true
						browserState.URL = urlStr
						if titleStr, ok := result["title"].(string); ok {
							browserState.Title = titleStr
						}
						if cb.OnBrowserOpen != nil {
							cb.OnBrowserOpen(browserState)
						}
					}
				case notifySet[c.Function.Name]:
					title := fmt.Sprint(args["title"])
					msg := fmt.Sprint(args["message"])
					delaySec := 0.0
					if v, ok := args["delay_seconds"].(float64); ok {
						delaySec = v
					}
					if c.Function.Name == "notify_schedule" && delaySec > 0 {
						go func(d float64, t, m string) {
							time.Sleep(time.Duration(d * float64(time.Second)))
							playWakeChime("send")
							browserNotify(t, m)
							if cb.OnNotify != nil {
								cb.OnNotify(t, m)
							}
						}(delaySec, title, msg)
						result = map[string]any{"ok": true, "scheduled_seconds": delaySec}
					} else {
						playWakeChime("send")
						browserNotify(title, msg)
						if cb.OnNotify != nil {
							cb.OnNotify(title, msg)
						}
						result = map[string]any{"ok": true}
					}
				case appletSet[c.Function.Name]:
					preset := fmt.Sprint(args["preset"])
					toolErr = httpJSON(http.MethodGet, "/api/applets/preset/"+preset, nil, &result)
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
				cur.ToolRuns[idx] = domain.ToolRunInfo{
					Name:       c.Function.Name,
					State:      stateStr,
					DurationMs: time.Since(started).Milliseconds(),
					Summary:    summary,
				}
				rawRes, _ := json.Marshal(result)
				resText := string(rawRes)
				if len(resText) > 12000 {
					resText = resText[:12000]
				}
				thread.Messages = append(thread.Messages, domain.ChatMessage{
					ID:         makeID("tool"),
					Role:       "tool",
					ToolName:   c.Function.Name,
					ToolCallID: c.ID,
					Content:    resText,
				})
				cb.OnThreadUpdate(thread)
			}

			// Prepare next assistant message for follow-up round
			nextMsg := domain.ChatMessage{ID: makeID("msg"), Role: "assistant"}
			thread.Messages = append(thread.Messages, nextMsg)
			if speech != nil {
				speech.mu.Lock()
				speech.msgID = nextMsg.ID
				speech.cursor = 0
				speech.mu.Unlock()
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
						t.Title = refined
						cb.OnThreadUpdate(t)
					}
				}
			}(thread)
		}
	}()
}
