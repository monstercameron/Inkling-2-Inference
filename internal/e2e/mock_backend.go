package e2e

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"

	"inkling-studio/internal/domain"
)

// MockBackend implements a fast, deterministic in-process Inkling Studio API
// server (REST + SSE + WebSockets) so Playwright E2E tests exercise the real
// GoWebComponents v8 WASM frontend and real Go webhost reverse proxy with zero
// GPU or external network dependencies.
type MockBackend struct {
	Server *httptest.Server

	mu           sync.Mutex
	modelState   string
	modelError   string
	settings     domain.Settings
	memories     []domain.MemoryItem
	browserOpen  bool
	browserURL   string
	browserTitle string
	browserHist  []string
	sttState     string
	ttsState     string
	ttsEngine    string
	ttsCalls     int
	titleCalls   int
	// TTSDelay and TitleDelay hold those responses back, so tests can observe
	// the UI while speech is loading or a title refinement is in flight.
	TTSDelay      time.Duration
	TitleDelay    time.Duration
	// NextApplet is the applet source a "custom-applet" prompt replies with.
	NextApplet string
	loadCalls     int
	unloadCalls   int
	settingsSaves int
	mcpRefreshes  int
	voiceCfgCalls int
	presetCalls   int
	searchQueries []string
	chatPrompts   []string
	deletedMems   []string
	browserCalls  []string
	syncedThreads map[string]domain.Thread
	deletedIDs    map[string]bool
	threadRev     int64

	// WebSocket hooks for Wake Word and Realtime STT tests.
	wakeMu             sync.Mutex
	wakeConn           *websocket.Conn
	wakeReadyCh        chan struct{}
	wakeCancelFollowup int
	wakeAudioBytes     int

	sttMu            sync.Mutex
	sttConnectedCh   chan struct{}
	sttAudioBytes    int
	sttNextDelta     []string
	sttNextCompleted string
}

// NewMockBackend starts a MockBackend listening on a random loopback port.
func NewMockBackend() *MockBackend {
	m := &MockBackend{
		modelState: "loaded",
		settings: domain.Settings{
			Load: domain.LoadSettings{
				ModelPath:           "/models/inkling-2-mini",
				ContextLength:       32768,
				GPUMemoryFraction:   0.70,
				SpeculativeDecoding: true,
				TurboMode:           "off",
			},
			Generation: domain.GenerationSettings{
				SystemPrompt:      "You are Inkling, a helpful local assistant.",
				Temperature:       0.7,
				TopP:              0.9,
				MaxTokens:         2048,
				ReasoningEffort:   "low",
				ResponseFormat:    "text",
				JSONSchema:        "{}",
				ContextCompaction: true,
			},
			Search: domain.SearchSettings{
				Provider:   "duckduckgo",
				MaxResults: 5,
				SafeSearch: "moderate",
			},
			Voice: domain.VoiceSettings{
				TTSEngine:       "magpie",
				MagpieVoice:     "Aria",
				MagpieLanguage:  "en-US",
				MagpieSpeed:     1.4,
				KokoroVoice:     "af_heart",
				KokoroSpeed:     1.0,
				TTSSpeaker:      "Ryan",
				TTSLanguage:     "English",
				ThinkingFillers: false,
				AutoSendVoice:   true,
				WakeWord:        "computer",
				WakeSensitivity: 0.35,
			},
			McpServers: []domain.McpServerConfig{},
		},
		memories: []domain.MemoryItem{
			{ID: "mem_1", Category: "preference", Key: "editor", Content: "Prefers Go and Python"},
			{ID: "mem_2", Category: "project", Key: "workspace", Content: "Working on Inkling Studio"},
		},
		sttState:         "loaded",
		ttsState:         "loaded",
		ttsEngine:        "magpie",
		wakeReadyCh:      make(chan struct{}, 4),
		sttConnectedCh:   make(chan struct{}, 4),
		sttNextDelta:     []string{"List my", " to dos"},
		sttNextCompleted: "List my to dos",
		syncedThreads:    map[string]domain.Thread{},
		deletedIDs:       map[string]bool{},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/status", m.handleStatus)
	mux.HandleFunc("/api/model/load", m.handleModelLoad)
	mux.HandleFunc("/api/model/unload", m.handleModelUnload)
	mux.HandleFunc("/api/settings", m.handleSettings)
	mux.HandleFunc("/api/threads", m.handleThreads)
	mux.HandleFunc("/api/threads/sync", m.handleThreadsSync)
	mux.HandleFunc("/api/threads/", m.handleThreadItem)
	mux.HandleFunc("/api/memory", m.handleMemoryList)
	mux.HandleFunc("/api/memory/", m.handleMemorySub)
	mux.HandleFunc("/api/journal/tools", m.handleStaticTools("journal_list", "journal_save", "journal_delete"))
	mux.HandleFunc("/api/notepad/tools", m.handleStaticTools("notepad_list", "notepad_save", "notepad_delete"))
	mux.HandleFunc("/api/stats/tools", m.handleStaticTools("stats_trends"))
	mux.HandleFunc("/api/math/tools", m.handleStaticTools("math_calc", "math_equation", "math_python"))
	mux.HandleFunc("/api/fs/tools", m.handleStaticTools("fs_list"))
	mux.HandleFunc("/api/notify/tools", m.handleStaticTools("notify_send", "notify_schedule", "notify_list", "notify_update", "notify_cancel"))
	mux.HandleFunc("/api/applets/tools", m.handleStaticTools("applet_presets_list", "applet_preset_source", "applet_action_register", "applet_action_run", "applet_action_list", "applet_action_delete"))
	mux.HandleFunc("/api/applets/preset/", m.handleAppletPreset)
	mux.HandleFunc("/api/voice/tools", m.handleStaticTools("voice_list", "voice_set"))
	mux.HandleFunc("/api/extensions/tools", m.handleStaticTools())
	mux.HandleFunc("/api/search/tools", m.handleStaticTools("web_search"))
	mux.HandleFunc("/api/search/call", m.handleSearchCall)
	mux.HandleFunc("/api/mcp/tools", m.handleStaticTools("mcp_ping"))
	mux.HandleFunc("/api/mcp/refresh", m.handleMCPRefresh)
	mux.HandleFunc("/api/browser/tools", m.handleStaticTools("browser_open", "browser_back", "browser_dom", "browser_console", "browser_evaluate"))
	mux.HandleFunc("/api/browser/status", m.handleBrowserStatus)
	mux.HandleFunc("/api/browser/action", m.handleBrowserAction)
	mux.HandleFunc("/api/browser/close", m.handleBrowserClose)
	mux.HandleFunc("/api/browser/screenshot", m.handleBrowserScreenshot)
	mux.HandleFunc("/api/voice/stt/load", m.handleWarmSTT)
	mux.HandleFunc("/api/voice/tts/load", m.handleWarmTTS)
	mux.HandleFunc("/api/voice/unload", m.handleUnloadVoice)
	mux.HandleFunc("/api/voice/config", m.handleVoiceConfig)
	mux.HandleFunc("/api/voice/tts", m.handleVoiceTTS)
	mux.HandleFunc("/api/voice/thinking-cue", m.handleVoiceThinkingCue)
	mux.HandleFunc("/api/voice/wake", m.handleWakeWS)
	mux.HandleFunc("/api/voice/stt/realtime", m.handleRealtimeSTTWS)
	mux.HandleFunc("/v1/chat/completions", m.handleChatCompletions)
	m.Server = httptest.NewServer(mux)
	return m
}

func (m *MockBackend) Close() {
	m.Server.Close()
}

func (m *MockBackend) SetModelState(state string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.modelState = state
	if state != "error" {
		m.modelError = ""
	}
}

func (m *MockBackend) SetModelError(msg string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.modelState = "error"
	m.modelError = msg
}

func (m *MockBackend) SetNextSTTTranscript(deltas []string, completed string) {
	m.sttMu.Lock()
	defer m.sttMu.Unlock()
	m.sttNextDelta = append([]string(nil), deltas...)
	m.sttNextCompleted = completed
}

func (m *MockBackend) WaitWakeReady(timeout time.Duration) error {
	select {
	case <-m.wakeReadyCh:
		return nil
	case <-time.After(timeout):
		return fmt.Errorf("timed out waiting for wake WebSocket connection")
	}
}

func (m *MockBackend) SendWakeEvent(payload map[string]any) error {
	m.wakeMu.Lock()
	conn := m.wakeConn
	m.wakeMu.Unlock()
	if conn == nil {
		return fmt.Errorf("wake WebSocket not connected")
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	return conn.Write(ctx, websocket.MessageText, raw)
}

func (m *MockBackend) WaitSTTConnected(timeout time.Duration) error {
	select {
	case <-m.sttConnectedCh:
		return nil
	case <-time.After(timeout):
		return fmt.Errorf("timed out waiting for realtime STT WebSocket connection")
	}
}

type BackendStats struct {
	LoadCalls          int
	UnloadCalls        int
	SettingsSaves      int
	MCPRefreshes       int
	VoiceCfgCalls      int
	PresetCalls        int
	TTSCalls           int
	WakeCancelFollowup int
	WakeAudioBytes     int
	STTAudioBytes      int
	SearchQueries      []string
	ChatPrompts        []string
	DeletedMemories    []string
	ActiveEngine       string
	BrowserActions     []string
	Settings           domain.Settings
	ActiveVoice        string
	TitleCalls         int
}

func (m *MockBackend) Stats() BackendStats {
	m.mu.Lock()
	st := BackendStats{
		LoadCalls:       m.loadCalls,
		UnloadCalls:     m.unloadCalls,
		SettingsSaves:   m.settingsSaves,
		MCPRefreshes:    m.mcpRefreshes,
		VoiceCfgCalls:   m.voiceCfgCalls,
		PresetCalls:     m.presetCalls,
		TTSCalls:        m.ttsCalls,
		SearchQueries:   append([]string(nil), m.searchQueries...),
		ChatPrompts:     append([]string(nil), m.chatPrompts...),
		DeletedMemories: append([]string(nil), m.deletedMems...),
		ActiveEngine:    m.settings.Voice.TTSEngine,
		BrowserActions:  append([]string(nil), m.browserCalls...),
		Settings:        m.settings,
		ActiveVoice:     m.settings.Voice.MagpieVoice,
		TitleCalls:      m.titleCalls,
	}
	switch m.settings.Voice.TTSEngine {
	case "kokoro":
		st.ActiveVoice = m.settings.Voice.KokoroVoice
	case "qwen3":
		st.ActiveVoice = m.settings.Voice.TTSSpeaker
	}
	m.mu.Unlock()
	m.wakeMu.Lock()
	st.WakeCancelFollowup = m.wakeCancelFollowup
	st.WakeAudioBytes = m.wakeAudioBytes
	m.wakeMu.Unlock()
	m.sttMu.Lock()
	st.STTAudioBytes = m.sttAudioBytes
	m.sttMu.Unlock()
	return st
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (m *MockBackend) handleStatus(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	defer m.mu.Unlock()
	sCopy := m.settings
	var errPtr *string
	if m.modelError != "" {
		e := m.modelError
		errPtr = &e
	}
	st := domain.StudioStatus{
		State: m.modelState,
		Error: errPtr,
		GPUMemory: &domain.GPUMemory{
			AllocatedGiB: 4.2,
			ReservedGiB:  5.0,
			DedicatedGiB: 128.0,
			BudgetGiB:    89.6,
		},
		SystemMemory: &domain.SystemMemory{
			PhysicalAvailableGiB: 82.5,
			CommitAvailableGiB:   95.0,
		},
		Settings: &sCopy,
	}
	st.Search.Available = true
	st.Search.Provider = m.settings.Search.Provider
	st.Search.ToolCount = 1
	st.FS.ToolCount = 1
	st.Notify.ToolCount = 5
	st.Applets.ToolCount = 1
	st.Memory.ToolCount = 3
	st.Journal.ToolCount = 3
	st.Notepad.ToolCount = 3
	st.Stats.ToolCount = 1
	st.Math.ToolCount = 3
	st.MCP.ToolCount = 1
	st.MCP.Servers = []domain.McpServerState{
		{Name: "demo-mcp", Transport: "http", Enabled: true, Connected: true, ToolCount: 1},
	}
	st.Voice.ToolCount = 2
	st.Voice.STT.Available = true
	st.Voice.STT.State = m.sttState
	st.Voice.TTS.Available = true
	st.Voice.TTS.Engine = m.settings.Voice.TTSEngine
	st.Voice.TTS.State = m.ttsState
	st.Voice.TTS.Engines = map[string]domain.EngineInfo{
		"magpie": {
			Available: true,
			State:     m.ttsState,
			Label:     "MagpieTTS (CUDA · ~15× RT)",
			Voice:     m.settings.Voice.MagpieVoice,
			Voices:    []string{"Aria", "Jason", "John", "Leo", "Sofia"},
			Speed:     m.settings.Voice.MagpieSpeed,
		},
		"kokoro": {
			Available: true,
			State:     "unloaded",
			Label:     "Kokoro-82M (ONNX CPU · 0 VRAM)",
			Voice:     m.settings.Voice.KokoroVoice,
			Voices:    []string{"af_heart", "af_bella", "am_michael"},
			Speed:     m.settings.Voice.KokoroSpeed,
		},
		"qwen3": {
			Available: true,
			State:     "unloaded",
			Label:     "Qwen3-TTS 1.7B (Studio)",
			Voice:     m.settings.Voice.TTSSpeaker,
			Voices:    []string{"Ryan", "Serena", "Vivian"},
			Speed:     1.0,
		},
	}
	st.Voice.Wake.Available = true
	st.Voice.Wake.VADAvail = true
	st.Voice.Wake.WakeWord = m.settings.Voice.WakeWord
	st.Voice.Wake.Sensitivity = m.settings.Voice.WakeSensitivity
	writeJSON(w, http.StatusOK, st)
}

func (m *MockBackend) handleModelLoad(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.loadCalls++
	m.modelState = "loaded"
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"state": "loaded"})
}

func (m *MockBackend) handleModelUnload(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.unloadCalls++
	m.modelState = "unloaded"
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"state": "unloaded"})
}

func (m *MockBackend) handleSettings(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPut {
		var next domain.Settings
		if err := json.NewDecoder(r.Body).Decode(&next); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"detail": err.Error()})
			return
		}
		m.mu.Lock()
		m.settings = next
		m.settingsSaves++
		m.mu.Unlock()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"settings": m.settings})
}

func (m *MockBackend) handleMemoryList(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var parts []string
	for _, it := range m.memories {
		parts = append(parts, fmt.Sprintf("[%s] %s: %s", it.Category, it.Key, it.Content))
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"items":   m.memories,
		"summary": strings.Join(parts, "\n"),
	})
}

func (m *MockBackend) handleMemorySub(w http.ResponseWriter, r *http.Request) {
	rest := strings.TrimPrefix(r.URL.Path, "/api/memory/")
	switch rest {
	case "tools":
		m.handleStaticTools("memory_save", "memory_list")(w, r)
		return
	case "call":
		var body struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body.Name == "memory_save" {
			m.mu.Lock()
			m.memories = append(m.memories, domain.MemoryItem{
				ID:       fmt.Sprintf("mem_%d", len(m.memories)+1),
				Category: fmt.Sprint(body.Arguments["category"]),
				Key:      fmt.Sprint(body.Arguments["key"]),
				Content:  fmt.Sprint(body.Arguments["content"]),
			})
			m.mu.Unlock()
			writeJSON(w, http.StatusOK, map[string]any{"ok": true, "saved": true})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "items": m.memories})
		return
	default:
		if r.Method == http.MethodDelete {
			m.mu.Lock()
			kept := make([]domain.MemoryItem, 0, len(m.memories))
			for _, it := range m.memories {
				if it.ID == rest {
					m.deletedMems = append(m.deletedMems, rest)
					continue
				}
				kept = append(kept, it)
			}
			m.memories = kept
			m.mu.Unlock()
			writeJSON(w, http.StatusOK, map[string]any{"ok": true, "deleted": rest})
			return
		}
	}
	http.NotFound(w, r)
}

func (m *MockBackend) handleStaticTools(names ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		tools := make([]map[string]any, 0, len(names))
		for _, n := range names {
			tools = append(tools, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        n,
					"description": "Mock tool " + n,
					"parameters":  map[string]any{"type": "object", "properties": map[string]any{}},
				},
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{"tools": tools})
	}
}

func (m *MockBackend) handleAppletPreset(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimPrefix(r.URL.Path, "/api/applets/preset/")
	m.mu.Lock()
	m.presetCalls++
	m.mu.Unlock()
	if name == "missing" {
		writeJSON(w, http.StatusNotFound, map[string]any{"detail": "Preset not found: missing"})
		return
	}
	html := fmt.Sprintf("<!doctype html><html><body><h2 id='preset-title'>Preset: %s</h2><p>Interactive demo ready</p></body></html>", name)
	writeJSON(w, http.StatusOK, map[string]any{"name": name, "html": html})
}

func (m *MockBackend) handleSearchCall(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name      string         `json:"name"`
		Arguments map[string]any `json:"arguments"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	q := fmt.Sprint(body.Arguments["query"])
	m.mu.Lock()
	m.searchQueries = append(m.searchQueries, q)
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"results": []domain.SearchHit{
			{
				Title:   "Result for " + q,
				URL:     "https://example.com/search?q=demo",
				Snippet: "Mock DuckDuckGo search snippet matching " + q,
			},
		},
	})
}

func (m *MockBackend) handleMCPRefresh(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.mcpRefreshes++
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (m *MockBackend) handleBrowserStatus(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	defer m.mu.Unlock()
	writeJSON(w, http.StatusOK, domain.BrowserState{
		Open:  m.browserOpen,
		URL:   m.browserURL,
		Title: m.browserTitle,
	})
}

func (m *MockBackend) handleBrowserAction(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name      string         `json:"name"`
		Arguments map[string]any `json:"arguments"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.browserCalls = append(m.browserCalls, body.Name)
	switch body.Name {
	case "browser_reload":
		writeJSON(w, http.StatusOK, domain.BrowserState{Open: m.browserOpen, URL: m.browserURL, Title: m.browserTitle})
	case "browser_click_at", "browser_key", "browser_scroll":
		writeJSON(w, http.StatusOK, domain.BrowserState{Open: m.browserOpen, URL: m.browserURL, Title: m.browserTitle})
	case "browser_open":
		u := fmt.Sprint(body.Arguments["url"])
		if m.browserURL != "" {
			m.browserHist = append(m.browserHist, m.browserURL)
		}
		m.browserOpen = true
		m.browserURL = u
		m.browserTitle = "Example Domain"
		writeJSON(w, http.StatusOK, domain.BrowserState{Open: true, URL: u, Title: m.browserTitle})
	case "browser_back":
		if len(m.browserHist) > 0 {
			m.browserURL = m.browserHist[len(m.browserHist)-1]
			m.browserHist = m.browserHist[:len(m.browserHist)-1]
		}
		writeJSON(w, http.StatusOK, domain.BrowserState{Open: m.browserOpen, URL: m.browserURL, Title: m.browserTitle})
	case "browser_dom":
		writeJSON(w, http.StatusOK, map[string]any{"text": "<h1>Example Domain</h1><p>Isolated browser DOM snapshot</p>"})
	case "browser_console":
		writeJSON(w, http.StatusOK, map[string]any{"messages": []string{"[info] Browser console ready"}})
	case "browser_evaluate":
		expr := fmt.Sprint(body.Arguments["expression"])
		if strings.Contains(expr, "throw") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"detail": "Uncaught Error: boom"})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"expression": expr, "result": "42"})
	default:
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	}
}

func (m *MockBackend) handleBrowserClose(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.browserOpen = false
	m.browserURL = ""
	m.browserTitle = ""
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (m *MockBackend) handleBrowserScreenshot(w http.ResponseWriter, r *http.Request) {
	img := image.NewRGBA(image.Rect(0, 0, 16, 16))
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			img.Set(x, y, color.RGBA{R: 34, G: 211, B: 238, A: 255})
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, img)
	w.Header().Set("Content-Type", "image/png")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(buf.Bytes())
}

func (m *MockBackend) handleWarmSTT(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.sttState = "loaded"
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"state": "loaded"})
}

func (m *MockBackend) handleWarmTTS(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.ttsState = "loaded"
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"state": "loaded"})
}

func (m *MockBackend) handleUnloadVoice(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	m.sttState = "unloaded"
	m.ttsState = "unloaded"
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (m *MockBackend) handleVoiceThinkingCue(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Prompt string   `json:"prompt"`
		Recent []string `json:"recent"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	line := domain.PickFallbackThinkingCue(body.Prompt, body.Recent, time.Now().UnixNano())
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":               true,
		"text":             line,
		"jev_type":         "casual_direct",
		"tone":             "warm",
		"variation_index":  0,
		"variations_count": 5,
		"source":           "mock",
	})
}

func (m *MockBackend) handleVoiceConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Engine string `json:"engine"`
		Voice  string `json:"voice"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	m.mu.Lock()
	m.voiceCfgCalls++
	if body.Engine != "" {
		m.settings.Voice.TTSEngine = body.Engine
		m.ttsEngine = body.Engine
	}
	if body.Voice != "" {
		switch m.settings.Voice.TTSEngine {
		case "kokoro":
			m.settings.Voice.KokoroVoice = body.Voice
		case "qwen3":
			m.settings.Voice.TTSSpeaker = body.Voice
		default:
			m.settings.Voice.MagpieVoice = body.Voice
		}
	}
	m.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func makeShortWAV() []byte {
	const sr = 22050
	const samples = sr / 8 // 125ms quiet tone so HTMLAudioElement finishes quickly
	dataSize := samples * 2
	buf := bytes.NewBuffer(make([]byte, 0, 44+dataSize))
	buf.WriteString("RIFF")
	_ = binary.Write(buf, binary.LittleEndian, uint32(36+dataSize))
	buf.WriteString("WAVEfmt ")
	_ = binary.Write(buf, binary.LittleEndian, uint32(16))
	_ = binary.Write(buf, binary.LittleEndian, uint16(1))
	_ = binary.Write(buf, binary.LittleEndian, uint16(1))
	_ = binary.Write(buf, binary.LittleEndian, uint32(sr))
	_ = binary.Write(buf, binary.LittleEndian, uint32(sr*2))
	_ = binary.Write(buf, binary.LittleEndian, uint16(2))
	_ = binary.Write(buf, binary.LittleEndian, uint16(16))
	buf.WriteString("data")
	_ = binary.Write(buf, binary.LittleEndian, uint32(dataSize))
	for i := 0; i < samples; i++ {
		val := int16(400 * math.Sin(2*math.Pi*440*float64(i)/float64(sr)))
		_ = binary.Write(buf, binary.LittleEndian, val)
	}
	return buf.Bytes()
}

func (m *MockBackend) handleVoiceTTS(w http.ResponseWriter, r *http.Request) {
	_, _ = io.ReadAll(r.Body)
	m.mu.Lock()
	m.ttsCalls++
	eng := m.settings.Voice.TTSEngine
	delay := m.TTSDelay
	m.mu.Unlock()
	time.Sleep(delay)
	wav := makeShortWAV()
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("X-TTS-Engine", eng)
	w.Header().Set("X-Audio-Duration", "0.125")
	w.Header().Set("X-Elapsed-Seconds", "0.08")
	w.Header().Set("X-Playback-Rate", "1.4")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(wav)
}

func (m *MockBackend) handleWakeWS(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
	if err != nil {
		return
	}
	defer conn.CloseNow()

	m.wakeMu.Lock()
	m.wakeConn = conn
	m.wakeMu.Unlock()

	ctx := r.Context()
	_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"wake.ready","wake_word":"computer","vad_threshold":0.35}`))
	select {
	case m.wakeReadyCh <- struct{}{}:
	default:
	}

	for {
		typ, data, err := conn.Read(ctx)
		if err != nil {
			break
		}
		if typ == websocket.MessageBinary {
			m.wakeMu.Lock()
			m.wakeAudioBytes += len(data)
			m.wakeMu.Unlock()
			continue
		}
		var msg struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(data, &msg) == nil {
			switch msg.Type {
			case "wake.config":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"wake.configured","wake_word":"computer","vad_threshold":0.35}`))
			case "wake.cancel_followup":
				m.wakeMu.Lock()
				m.wakeCancelFollowup++
				m.wakeMu.Unlock()
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"wake.armed","wake_word":"computer"}`))
			}
		}
	}

	m.wakeMu.Lock()
	if m.wakeConn == conn {
		m.wakeConn = nil
	}
	m.wakeMu.Unlock()
}

func (m *MockBackend) handleRealtimeSTTWS(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
	if err != nil {
		return
	}
	defer conn.CloseNow()

	ctx := r.Context()
	_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.created"}`))

	m.sttMu.Lock()
	deltas := append([]string(nil), m.sttNextDelta...)
	completed := m.sttNextCompleted
	m.sttMu.Unlock()

	sentDeltas := false
	for {
		typ, data, err := conn.Read(ctx)
		if err != nil {
			break
		}
		if typ == websocket.MessageBinary {
			m.sttMu.Lock()
			m.sttAudioBytes += len(data)
			m.sttMu.Unlock()
			if !sentDeltas && len(deltas) > 0 {
				sentDeltas = true
				go func() {
					for _, d := range deltas {
						time.Sleep(60 * time.Millisecond)
						raw, _ := json.Marshal(map[string]any{
							"type":  "conversation.item.input_audio_transcription.delta",
							"delta": d,
						})
						_ = conn.Write(ctx, websocket.MessageText, raw)
					}
				}()
			}
			continue
		}
		var msg struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(data, &msg) == nil {
			switch msg.Type {
			case "session.update":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
				select {
				case m.sttConnectedCh <- struct{}{}:
				default:
				}
			case "input_audio_buffer.commit":
				raw, _ := json.Marshal(map[string]any{
					"type":       "conversation.item.input_audio_transcription.completed",
					"transcript": completed,
				})
				_ = conn.Write(ctx, websocket.MessageText, raw)
			}
		}
	}
}

func (m *MockBackend) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Messages []struct {
			Role    string `json:"role"`
			Content any    `json:"content"`
		} `json:"messages"`
		Stream bool `json:"stream"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)

	// Extract last user prompt and check if a tool message already ran in this turn.
	lastUser := ""
	hasToolReply := false
	for _, msg := range req.Messages {
		if msg.Role == "user" {
			hasToolReply = false
			switch v := msg.Content.(type) {
			case string:
				lastUser = v
			case []any:
				for _, part := range v {
					if pm, ok := part.(map[string]any); ok && pm["type"] == "text" {
						lastUser = fmt.Sprint(pm["text"])
					}
				}
			}
		} else if msg.Role == "tool" {
			hasToolReply = true
		}
	}
	m.mu.Lock()
	if !hasToolReply && lastUser != "" {
		m.chatPrompts = append(m.chatPrompts, lastUser)
	}
	m.mu.Unlock()

	if !req.Stream {
		m.mu.Lock()
		m.titleCalls++
		delay := m.TitleDelay
		m.mu.Unlock()
		time.Sleep(delay)
		writeJSON(w, http.StatusOK, map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"content": "Concise Chat Title"}}},
		})
		return
	}

	lower := strings.ToLower(lastUser)
	if strings.Contains(lower, "error-chat") {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": map[string]any{"message": "CUDA out of memory"}})
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	flusher, _ := w.(http.Flusher)

	emit := func(obj any) {
		raw, _ := json.Marshal(obj)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
		if flusher != nil {
			flusher.Flush()
		}
	}
	emitChunk := func(delta map[string]any, finish any, metrics map[string]any) {
		payload := map[string]any{
			"id":      "chatcmpl-e2e",
			"object":  "chat.completion.chunk",
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		}
		if metrics != nil {
			payload["metrics"] = metrics
		}
		emit(payload)
	}

	switch {
	case strings.Contains(lower, "build-applet") && !hasToolReply:
		// Two identical failing preset lookups (the mock has no /api/applets/call).
		emitChunk(map[string]any{"tool_calls": []map[string]any{
			{"index": 0, "id": "call_a1", "type": "function", "function": map[string]any{"name": "applet_preset_source", "arguments": `{}`}},
			{"index": 1, "id": "call_a2", "type": "function", "function": map[string]any{"name": "applet_preset_source", "arguments": `{}`}},
		}}, nil, nil)
		emitChunk(map[string]any{}, "tool_calls", nil)

	case strings.Contains(lower, "custom-applet"):
		m.mu.Lock()
		src := m.NextApplet
		m.mu.Unlock()
		emitChunk(map[string]any{"content": "Here it is:\n\n```applet\n" + src + "\n```\n"}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.1, "tokens_per_second": 50.0})

	case strings.Contains(lower, "calc-applet"):
		// A full HTML app with its own dark page background and 100vh
		// centering, taller than the old fixed frame: it must blend in and
		// size to its content without growing with its own viewport.
		var keys strings.Builder
		for _, k := range []string{"C", "⌫", "%", "÷", "7", "8", "9", "×", "4", "5", "6", "−", "1", "2", "3", "+", "±", "0", ".", "="} {
			fmt.Fprintf(&keys, `<button>%s</button>`, k)
		}
		app := `<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;min-height:100vh;display:grid;place-items:center;background:linear-gradient(#1c1f26,#16181d);font-family:system-ui}
.calc{width:420px;padding:28px;border-radius:24px;background:#252a36;display:grid;gap:14px}
.screen{height:120px;border-radius:16px;background:#14161c}
.keys{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
button{height:86px;border:0;border-radius:14px;background:#363c4d;color:#fff;font-size:24px}
</style></head><body><div class="calc"><div class="screen"></div><div class="keys">` + keys.String() + `</div></div></body></html>`
		emitChunk(map[string]any{"content": "Here's a calculator:\n\n```applet\n" + app + "\n```\n\nTap away."}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.1, "tokens_per_second": 50.0})

	case strings.Contains(lower, "build-applet") && hasToolReply:
		emitChunk(map[string]any{"content": "The preset lookup isn't cooperating, so I'll build a clean one instead:\n\n```applet\n"}, nil, nil)
		for i := 1; i <= 24; i++ {
			select {
			case <-r.Context().Done():
				return
			default:
			}
			emitChunk(map[string]any{"content": fmt.Sprintf("<div class=\"row\" data-i=\"%d\">Item %d — a line of the applet's source</div>\n", i, i)}, nil, nil)
			time.Sleep(110 * time.Millisecond)
		}
		emitChunk(map[string]any{"content": "```\n\nDone."}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.2, "tokens_per_second": 30.0})

	case strings.Contains(lower, "slow-stream"):
		for i := 1; i <= 25; i++ {
			select {
			case <-r.Context().Done():
				return
			default:
			}
			emitChunk(map[string]any{"content": fmt.Sprintf("word%d ", i)}, nil, nil)
			time.Sleep(120 * time.Millisecond)
		}
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.12, "tokens_per_second": 20.0})

	case strings.Contains(lower, "broken-preset"):
		emitChunk(map[string]any{"content": "```applet-preset\nmissing\n```"}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.1, "tokens_per_second": 50.0})

	case strings.Contains(lower, "xss-edge"):
		emitChunk(map[string]any{"content": "<script>window.__xss=1</script> <img src=x onerror=\"window.__xss=2\"> [evil](javascript:alert(1)) " + strings.Repeat("superlongunbrokentoken", 10)}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.1, "tokens_per_second": 50.0})

	case strings.Contains(lower, "trigger-reminder") && !hasToolReply:
		emitChunk(map[string]any{"reasoning_content": "Scheduling contextual thread reminder."}, nil, nil)
		emitChunk(map[string]any{
			"tool_calls": []map[string]any{{
				"index": 0,
				"id":    "call_rem_1",
				"type":  "function",
				"function": map[string]any{
					"name":      "notify_schedule",
					"arguments": `{"title":"Stretch Break","message":"Stand up and hydrate","context":"Set 1 of 3","delay_seconds":1}`,
				},
			}},
		}, nil, nil)
		emitChunk(map[string]any{}, "tool_calls", map[string]any{"time_to_first_token_seconds": 0.15, "tokens_per_second": 42.0})

	case strings.Contains(lower, "trigger-reminder") && hasToolReply:
		emitChunk(map[string]any{"content": "Reminder scheduled for 1 second from now."}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.12, "tokens_per_second": 45.0})

	case strings.Contains(lower, "[scheduled reminder fired]"):
		emitChunk(map[string]any{"content": "Contextual follow-up: Stretch Break fired! Ready for Set 2 of 3 or want me to push it back?"}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.14, "tokens_per_second": 46.0})

	case strings.Contains(lower, "trigger-tool") && !hasToolReply:
		emitChunk(map[string]any{"reasoning_content": "Saving preference via memory tool."}, nil, nil)
		emitChunk(map[string]any{"content": "Let me save that for you."}, nil, nil)
		emitChunk(map[string]any{
			"tool_calls": []map[string]any{{
				"index": 0,
				"id":    "call_mem_1",
				"type":  "function",
				"function": map[string]any{
					"name":      "memory_save",
					"arguments": `{"category":"todo","key":"tasks","content":"frame pacing and painting pass"}`,
				},
			}},
		}, nil, nil)
		emitChunk(map[string]any{}, "tool_calls", map[string]any{"time_to_first_token_seconds": 0.42, "tokens_per_second": 32.5})

	case strings.Contains(lower, "trigger-tool") && hasToolReply:
		emitChunk(map[string]any{"reasoning_content": "Memory saved cleanly."}, nil, nil)
		emitChunk(map[string]any{"content": "All set! Your todos have been saved cleanly in one bubble."}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.35, "tokens_per_second": 34.0})

	case strings.Contains(lower, "markdown-showcase"):
		emitChunk(map[string]any{"reasoning_content": "Formatting rich markdown showcase."}, nil, nil)
		chunks := []string{
			"# Studio Showcase\n\n",
			"Here is **bold text**, `inline_code`, and [Inkling](https://example.com).\n\n",
			"| Metric | Value |\n| --- | --- |\n| Latency | 21ms |\n| Engine | GWC v8 |\n\n",
			"```go\nfmt.Println(\"hello gwc\")\n```\n\n",
			"```text\nplain copyable snippet\n```\n\n",
			"```chart\n{\"type\":\"bar\",\"title\":\"Speed\",\"data\":{\"labels\":[\"Before\",\"After\"],\"datasets\":[{\"label\":\"ms\",\"data\":[480,21]}]}}\n```\n\n",
			"```applet-preset\npomodoro\n```",
		}
		for _, c := range chunks {
			emitChunk(map[string]any{"content": c}, nil, nil)
			time.Sleep(15 * time.Millisecond)
		}
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.28, "tokens_per_second": 38.4})

	default:
		emitChunk(map[string]any{"reasoning_content": "Thinking concisely."}, nil, nil)
		emitChunk(map[string]any{"content": fmt.Sprintf("First sentence for: %s. Second sentence confirms full playback!", lastUser)}, nil, nil)
		emitChunk(map[string]any{}, "stop", map[string]any{"time_to_first_token_seconds": 0.25, "tokens_per_second": 40.0})
	}

	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func (m *MockBackend) threadSnapshotLocked() ([]domain.Thread, []string) {
	threads := make([]domain.Thread, 0, len(m.syncedThreads))
	for _, t := range m.syncedThreads {
		threads = append(threads, t)
	}
	deleted := make([]string, 0, len(m.deletedIDs))
	for id := range m.deletedIDs {
		deleted = append(deleted, id)
	}
	return threads, deleted
}

func (m *MockBackend) handleThreads(w http.ResponseWriter, r *http.Request) {
	var sinceRev int64
	_, _ = fmt.Sscanf(r.URL.Query().Get("since_rev"), "%d", &sinceRev)
	m.mu.Lock()
	defer m.mu.Unlock()
	if sinceRev > 0 && sinceRev == m.threadRev {
		writeJSON(w, http.StatusOK, domain.ThreadSyncResponse{Rev: m.threadRev, Changed: false})
		return
	}
	threads, deleted := m.threadSnapshotLocked()
	writeJSON(w, http.StatusOK, domain.ThreadSyncResponse{
		Rev:        m.threadRev,
		Changed:    true,
		Threads:    threads,
		DeletedIDs: deleted,
	})
}

func (m *MockBackend) handleThreadsSync(w http.ResponseWriter, r *http.Request) {
	var req domain.ThreadSyncRequest
	_ = json.NewDecoder(r.Body).Decode(&req)
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, id := range req.DeletedIDs {
		delete(m.syncedThreads, id)
		m.deletedIDs[id] = true
		m.threadRev++
	}
	for _, t := range req.Threads {
		if t.ID == "" || len(t.Messages) == 0 {
			continue
		}
		if m.deletedIDs[t.ID] {
			continue
		}
		if cur, ok := m.syncedThreads[t.ID]; !ok || t.UpdatedAt >= cur.UpdatedAt {
			m.syncedThreads[t.ID] = t
			m.threadRev++
		}
	}
	threads, deleted := m.threadSnapshotLocked()
	writeJSON(w, http.StatusOK, domain.ThreadSyncResponse{
		Rev:        m.threadRev,
		Changed:    true,
		Threads:    threads,
		DeletedIDs: deleted,
	})
}

func (m *MockBackend) handleThreadItem(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimPrefix(r.URL.Path, "/api/threads/")
	m.mu.Lock()
	defer m.mu.Unlock()
	switch r.Method {
	case http.MethodPut:
		var t domain.Thread
		if err := json.NewDecoder(r.Body).Decode(&t); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		t.ID = id
		if len(t.Messages) > 0 {
			delete(m.deletedIDs, id)
			m.syncedThreads[id] = t
			m.threadRev++
		}
		writeJSON(w, http.StatusOK, domain.ThreadUpsertResponse{OK: true, Rev: m.threadRev, Changed: true, Thread: &t})
	case http.MethodDelete:
		delete(m.syncedThreads, id)
		m.deletedIDs[id] = true
		m.threadRev++
		writeJSON(w, http.StatusOK, domain.ThreadDeleteResponse{OK: true, Rev: m.threadRev, Changed: true, DeletedID: id})
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}
