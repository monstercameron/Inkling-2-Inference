//go:build js && wasm

// Pure GoWebComponents v8 presentation drawers and panels (Settings, Shared Browser, Control Deck).
// Contains rendering and callback dispatch only; domain logic lives in internal/domain.
package main

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

type SettingsPanelProps struct {
	Open             bool
	Status           domain.StudioStatus
	Draft            domain.Settings
	MCPText          string
	Memories         []domain.MemoryItem
	BusyAction       string
	OnClose          func()
	OnDraftChange    func(domain.Settings)
	OnMCPTextChange  func(string)
	OnSaveSettings   func()
	OnLoadModel      func()
	OnUnloadModel    func()
	OnWarmSTT        func()
	OnWarmTTS        func()
	OnUnloadVoice    func()
	OnQuickVoice     func(engine, voice string)
	OnDeleteMemory   func(id string)
	OnReconnectMCP   func()
}

func SettingsDrawer(p SettingsPanelProps) ui.Node {
	if !p.Open {
		return nil
	}
	st := p.Status
	d := p.Draft
	busy := p.BusyAction != ""

	update := func(fn func(*domain.Settings)) {
		next := d
		fn(&next)
		p.OnDraftChange(next)
	}

	// Build clickable multi-engine voice directory
	voiceDirNodes := make([]ui.Node, 0, 3)
	for _, engKey := range []string{"magpie", "kokoro", "qwen3"} {
		info, ok := st.Voice.TTS.Engines[engKey]
		if !ok {
			continue
		}
		activeVoice := d.Voice.MagpieVoice
		if engKey == "kokoro" {
			activeVoice = d.Voice.KokoroVoice
		} else if engKey == "qwen3" {
			activeVoice = d.Voice.TTSSpeaker
		}
		chips := make([]ui.Node, 0, len(info.Voices))
		for _, vName := range info.Voices {
			eKey, voice := engKey, vName
			cls := "chip"
			if d.Voice.TTSEngine == engKey && activeVoice == vName {
				cls = "chip active"
			}
			chips = append(chips, Button(
				ClassStr(cls),
				Type("button"),
				Disabled(!info.Available),
				OnClick(func() { p.OnQuickVoice(eKey, voice) }),
				vName,
			))
		}
		avail := "Not installed"
		if info.Available {
			if d.Voice.TTSEngine == engKey {
				avail = "Active"
			} else {
				avail = "Available"
			}
		}
		voiceDirNodes = append(voiceDirNodes, Div(
			ClassStr("voice-dir-group"),
			Div(ClassStr("voice-dir-head"), Span(info.Label), Span(avail)),
			Div(ClassStr("chip-list"), chips),
		))
	}

	// Build saved memory items
	memNodes := make([]ui.Node, 0, len(p.Memories))
	if len(p.Memories) == 0 {
		memNodes = append(memNodes, P(ClassStr("muted-note"), "No saved preferences yet. Tell Inkling your tastes or reminders in chat."))
	} else {
		for _, m := range p.Memories {
			memID := m.ID
			memNodes = append(memNodes, Div(
				ClassStr("mem-row"),
				Div(
					ClassStr("mem-copy"),
					Strong(m.Category+" · "+m.Key),
					Span(m.Content),
				),
				Button(ClassStr("mini-btn"), Type("button"), OnClick(func() { p.OnDeleteMemory(memID) }), "×"),
			))
		}
	}

	// Build MCP server status list
	mcpNodes := make([]ui.Node, 0, len(st.MCP.Servers))
	for _, s := range st.MCP.Servers {
		badge := "Disconnected"
		bCls := "voice-badge"
		if s.Connected {
			badge = fmt.Sprintf("Connected · %d tools", s.ToolCount)
			bCls = "voice-badge loaded"
		} else if s.Error != nil && *s.Error != "" {
			badge = *s.Error
			bCls = "voice-badge error"
		}
		mcpNodes = append(mcpNodes, Div(
			ClassStr("voice-status-row"),
			Span(s.Name+" ("+s.Transport+")"),
			Span(ClassStr(bCls), badge),
		))
	}

	var sysMemNode ui.Node
	if st.SystemMemory != nil {
		sysMemNode = P(ClassStr("muted-note"), fmt.Sprintf("Windows RAM available: %.1f GiB · Commit headroom: %.1f GiB", st.SystemMemory.PhysicalAvailableGiB, st.SystemMemory.CommitAvailableGiB))
	}
	var errNode ui.Node
	if st.Error != nil && *st.Error != "" {
		errNode = Div(ClassStr("error-banner"), *st.Error)
	}

	return Div(
		ClassStr("drawer-backdrop"),
		Div(ClassStr("scrim"), OnClick(p.OnClose)),
		Aside(
			ClassStr("settings-drawer"),
			Div(
				ClassStr("drawer-head"),
				Div(H2("Model & Studio Settings"), P("Saved locally to settings.json")),
				Button(ClassStr("icon-btn"), Type("button"), OnClick(p.OnClose), "×"),
			),
			Div(
				ClassStr("drawer-scroll"),
				Div(
					ClassStr("card compact"),
					Div(
						ClassStr("row between"),
						Strong("Inkling 2 Mini ("+st.State+")"),
						If(st.GPUMemory != nil, Span(ClassStr("pill"), fmt.Sprintf("%.1f / %.0f GiB", safeAlloc(st.GPUMemory), safeDed(st.GPUMemory)))),
					),
					sysMemNode,
					errNode,
					Div(
						ClassStr("row"),
						Button(ClassStr("btn primary"), Type("button"), Disabled(busy || st.State == "loaded" || st.State == "loading"), OnClick(p.OnLoadModel), "Load Model"),
						Button(ClassStr("btn"), Type("button"), Disabled(busy || st.State == "unloaded"), OnClick(p.OnUnloadModel), "Unload"),
					),
				),

				// Generation
				Div(
					ClassStr("settings-section"),
					H3("Generation"),
					Label(
						Span("System prompt / Persona"),
						Textarea(
							ClassStr("text-input"),
							Rows(4),
							Value(d.Generation.SystemPrompt),
							OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Generation.SystemPrompt = e.GetValue() }) }),
						),
					),
					Div(
						ClassStr("grid-2"),
						Label(
							Span("Reasoning effort"),
							Select(
								ClassStr("text-input"),
								Value(d.Generation.ReasoningEffort),
								OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Generation.ReasoningEffort = e.GetValue() }) }),
								optionList([]string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}, d.Generation.ReasoningEffort),
							),
						),
						Label(
							Span("Response format"),
							Select(
								ClassStr("text-input"),
								Value(d.Generation.ResponseFormat),
								OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Generation.ResponseFormat = e.GetValue() }) }),
								optionList([]string{"text", "json_object", "json_schema"}, d.Generation.ResponseFormat),
							),
						),
					),
					Div(
						ClassStr("grid-3"),
						Label(
							Span(fmt.Sprintf("Temperature (%.2f)", d.Generation.Temperature)),
							Input(Type("range"), Attr("min", "0"), Attr("max", "2"), Attr("step", "0.05"), Value(fmt.Sprintf("%.2f", d.Generation.Temperature)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.ParseFloat(e.GetValue(), 64); err == nil {
										update(func(s *domain.Settings) { s.Generation.Temperature = v })
									}
								})),
						),
						Label(
							Span(fmt.Sprintf("Top P (%.2f)", d.Generation.TopP)),
							Input(Type("range"), Attr("min", "0.01"), Attr("max", "1"), Attr("step", "0.01"), Value(fmt.Sprintf("%.2f", d.Generation.TopP)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.ParseFloat(e.GetValue(), 64); err == nil {
										update(func(s *domain.Settings) { s.Generation.TopP = v })
									}
								})),
						),
						Label(
							Span("Max tokens"),
							Input(ClassStr("text-input"), Type("number"), Value(strconv.Itoa(d.Generation.MaxTokens)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.Atoi(e.GetValue()); err == nil && v > 0 {
										update(func(s *domain.Settings) { s.Generation.MaxTokens = v })
									}
								})),
						),
					),
					If(d.Generation.ResponseFormat == "json_schema", Label(
						Span("JSON Schema"),
						Textarea(ClassStr("text-input mono"), Rows(4), Value(d.Generation.JSONSchema),
							OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Generation.JSONSchema = e.GetValue() }) })),
					)),
					Label(
						ClassStr("check-row"),
						Input(Type("checkbox"), Checked(d.Generation.ContextCompaction),
							OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Generation.ContextCompaction = e.IsChecked() }) })),
						Span("Automatically compact older turns when nearing context limit"),
					),
				),

				// Model & Memory
				Div(
					ClassStr("settings-section"),
					H3("Model & Memory"),
					Label(
						Span("Checkpoint path"),
						Input(ClassStr("text-input mono"), Type("text"), Value(d.Load.ModelPath),
							OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Load.ModelPath = e.GetValue() }) })),
					),
					Div(
						ClassStr("grid-2"),
						Label(
							Span("Context length"),
							Input(ClassStr("text-input"), Type("number"), Value(strconv.Itoa(d.Load.ContextLength)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.Atoi(e.GetValue()); err == nil && v >= 512 {
										update(func(s *domain.Settings) { s.Load.ContextLength = v })
									}
								})),
						),
						Label(
							Span(fmt.Sprintf("GPU budget fraction (%.2f)", d.Load.GPUMemoryFraction)),
							Input(Type("range"), Attr("min", "0.1"), Attr("max", "1"), Attr("step", "0.05"), Value(fmt.Sprintf("%.2f", d.Load.GPUMemoryFraction)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.ParseFloat(e.GetValue(), 64); err == nil {
										update(func(s *domain.Settings) { s.Load.GPUMemoryFraction = v })
									}
								})),
						),
					),
				),

				// Saved Memory
				Div(
					ClassStr("settings-section"),
					H3("Saved Memory & Preferences"),
					Div(ClassStr("mem-list"), memNodes),
				),

				// Voice (STT & TTS & Wake)
				Div(
					ClassStr("settings-section"),
					H3("Voice (STT, TTS & Wake Word)"),
					Div(
						ClassStr("voice-status-cards"),
						Div(ClassStr("voice-status-row"), Span("Speech-to-Text (Nemotron ASR)"), Span(ClassStr("voice-badge"), st.Voice.STT.State)),
						Div(ClassStr("voice-status-row"), Span("Text-to-Speech ("+st.Voice.TTS.Engine+")"), Span(ClassStr("voice-badge"), st.Voice.TTS.State)),
						Div(ClassStr("voice-status-row"), Span("Wake Word (Silero VAD CPU)"), Span(ClassStr("voice-badge"), d.Voice.WakeWord)),
					),
					Div(
						ClassStr("row"),
						Button(ClassStr("btn"), Type("button"), Disabled(busy), OnClick(p.OnWarmSTT), "Warm STT"),
						Button(ClassStr("btn"), Type("button"), Disabled(busy), OnClick(p.OnWarmTTS), "Warm TTS"),
						Button(ClassStr("btn"), Type("button"), Disabled(busy), OnClick(p.OnUnloadVoice), "Unload Voice"),
					),
					Div(ClassStr("voice-directory"), voiceDirNodes),
					Div(
						ClassStr("grid-2"),
						Label(
							Span("Wake word"),
							Input(ClassStr("text-input"), Type("text"), Value(d.Voice.WakeWord),
								OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Voice.WakeWord = e.GetValue() }) })),
						),
						Label(
							Span(fmt.Sprintf("Magpie speed (%.2fx)", d.Voice.MagpieSpeed)),
							Input(Type("range"), Attr("min", "0.5"), Attr("max", "2.0"), Attr("step", "0.05"), Value(fmt.Sprintf("%.2f", d.Voice.MagpieSpeed)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.ParseFloat(e.GetValue(), 64); err == nil {
										update(func(s *domain.Settings) { s.Voice.MagpieSpeed = v })
									}
								})),
						),
					),
					Label(
						ClassStr("check-row"),
						Input(Type("checkbox"), Checked(d.Voice.ThinkingFillers),
							OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Voice.ThinkingFillers = e.IsChecked() }) })),
						Span("Mask thinking latency with spoken fillers"),
					),
					Label(
						ClassStr("check-row"),
						Input(Type("checkbox"), Checked(d.Voice.AutoSendVoice),
							OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Voice.AutoSendVoice = e.IsChecked() }) })),
						Span("Auto-send after manual mic dictation"),
					),
				),

				// Web Search
				Div(
					ClassStr("settings-section"),
					H3("Web Search"),
					Div(
						ClassStr("grid-3"),
						Label(
							Span("Provider"),
							Select(ClassStr("text-input"), Value(d.Search.Provider),
								OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Search.Provider = e.GetValue() }) }),
								optionList([]string{"duckduckgo", "tavily", "brave", "searxng"}, d.Search.Provider)),
						),
						Label(
							Span("Max results"),
							Input(ClassStr("text-input"), Type("number"), Value(strconv.Itoa(d.Search.MaxResults)),
								OnInput(func(e ui.Event) {
									if v, err := strconv.Atoi(e.GetValue()); err == nil && v >= 1 && v <= 12 {
										update(func(s *domain.Settings) { s.Search.MaxResults = v })
									}
								})),
						),
						Label(
							Span("Safe search"),
							Select(ClassStr("text-input"), Value(d.Search.SafeSearch),
								OnChange(func(e ui.Event) { update(func(s *domain.Settings) { s.Search.SafeSearch = e.GetValue() }) }),
								optionList([]string{"moderate", "on", "off"}, d.Search.SafeSearch)),
						),
					),
					Div(
						ClassStr("grid-2"),
						Label(
							Span("Tavily API key (optional)"),
							Input(ClassStr("text-input"), Type("password"), Value(d.Search.TavilyAPIKey),
								OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Search.TavilyAPIKey = e.GetValue() }) })),
						),
						Label(
							Span("Brave API key (optional)"),
							Input(ClassStr("text-input"), Type("password"), Value(d.Search.BraveAPIKey),
								OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Search.BraveAPIKey = e.GetValue() }) })),
						),
					),
					Label(
						Span("SearXNG URL (optional)"),
						Input(ClassStr("text-input mono"), Type("text"), Value(d.Search.SearXNGURL),
							OnInput(func(e ui.Event) { update(func(s *domain.Settings) { s.Search.SearXNGURL = e.GetValue() }) })),
					),
				),

				// MCP Servers
				Div(
					ClassStr("settings-section"),
					H3("MCP Servers"),
					Div(ClassStr("voice-status-cards"), mcpNodes),
					Label(
						Span("Server definitions (JSON array)"),
						Textarea(ClassStr("text-input mono"), Rows(4), Value(p.MCPText),
							OnInput(func(e ui.Event) { p.OnMCPTextChange(e.GetValue()) })),
					),
					Button(ClassStr("btn"), Type("button"), OnClick(p.OnReconnectMCP), "Reconnect MCP Servers"),
				),

				Div(
					ClassStr("drawer-foot"),
					Button(ClassStr("btn primary full"), Type("button"), Disabled(busy), OnClick(p.OnSaveSettings), "Save Settings"),
				),
			),
		),
	)
}

type BrowserPanelProps struct {
	Open           bool
	State          domain.BrowserState
	URLInput       string
	ScreenshotRev  int
	ActiveTab      string // "page" | "dom" | "console"
	InspectorText  string
	ConsoleExpr    string
	AllowChatCtrl  bool
	OnClose        func()
	OnURLInput     func(string)
	OnOpenURL      func()
	OnBack         func()
	OnReload       func()
	OnEndSession   func()
	OnToggleChat   func(bool)
	OnSelectTab    func(string)
	OnRefreshView  func()
	OnConsoleInput func(string)
	OnRunConsole   func()
}

func BrowserDrawer(p BrowserPanelProps) ui.Node {
	if !p.Open {
		return nil
	}
	var body ui.Node
	if p.ActiveTab == "page" {
		if p.State.Open {
			body = Div(
				ClassStr("browser-viewport"),
				Img(
					ClassStr("browser-shot"),
					Src(fmt.Sprintf("/api/browser/screenshot?v=%d", p.ScreenshotRev)),
					Attr("alt", "Live isolated Edge browser view"),
				),
			)
		} else {
			body = Div(ClassStr("browser-viewport empty"), "Open a website to start an isolated Edge browser session.")
		}
	} else {
		body = Div(
			ClassStr("browser-inspector-wrap"),
			Pre(ClassStr("browser-inspector"), p.InspectorText),
			If(p.ActiveTab == "console", Div(
				ClassStr("row"),
				Input(ClassStr("text-input mono"), Type("text"), Placeholder("Evaluate expression in browser page…"), Value(p.ConsoleExpr),
					OnInput(func(e ui.Event) { p.OnConsoleInput(e.GetValue()) })),
				Button(ClassStr("btn primary"), Type("button"), OnClick(p.OnRunConsole), "Run"),
			)),
		)
	}

	return Aside(
		ClassStr("browser-drawer"),
		Div(
			ClassStr("drawer-head"),
			Div(H2("Shared Browser"), P("Isolated Playwright Edge session")),
			Button(ClassStr("icon-btn"), Type("button"), OnClick(p.OnClose), "×"),
		),
		Div(
			ClassStr("row"),
			Button(ClassStr("mini-btn"), Type("button"), OnClick(p.OnBack), "←"),
			Button(ClassStr("mini-btn"), Type("button"), OnClick(p.OnReload), "↻"),
			Input(ClassStr("text-input"), Type("text"), Placeholder("https://example.com"), Value(p.URLInput),
				OnInput(func(e ui.Event) { p.OnURLInput(e.GetValue()) }),
				OnKeyDown(func(e ui.Event) {
					if e.GetKey() == "Enter" {
						e.PreventDefault()
						p.OnOpenURL()
					}
				})),
			Button(ClassStr("btn primary"), Type("button"), OnClick(p.OnOpenURL), "Open"),
		),
		Div(
			ClassStr("row between"),
			Label(
				ClassStr("check-row"),
				Input(Type("checkbox"), Checked(p.AllowChatCtrl), OnChange(func(e ui.Event) { p.OnToggleChat(e.IsChecked()) })),
				Span("Allow chat to control browser"),
			),
			Button(ClassStr("mini-btn"), Type("button"), OnClick(p.OnEndSession), "End session"),
		),
		P(ClassStr("muted-note"), p.State.Message),
		Div(
			ClassStr("row"),
			Button(ClassStr(miniTabCls(p.ActiveTab == "page")), Type("button"), OnClick(func() { p.OnSelectTab("page") }), "Page"),
			Button(ClassStr(miniTabCls(p.ActiveTab == "dom")), Type("button"), OnClick(func() { p.OnSelectTab("dom") }), "DOM"),
			Button(ClassStr(miniTabCls(p.ActiveTab == "console")), Type("button"), OnClick(func() { p.OnSelectTab("console") }), "Console"),
			Button(ClassStr("mini-btn"), Type("button"), OnClick(p.OnRefreshView), "↻ Refresh"),
		),
		body,
	)
}

type ControlDeckProps struct {
	Status        domain.StudioStatus
	Runtime       domain.RuntimeInfo
	BusyAction    string
	SearchQuery   string
	SearchHits    []domain.SearchHit
	SearchBusy    bool
	OnClose       func()
	OnLoadModel   func()
	OnUnloadModel func()
	OnWarmSTT     func()
	OnWarmTTS     func()
	OnUnloadVoice func()
	OnSearchInput func(string)
	OnRunSearch   func()
}

func ControlDeckView(p ControlDeckProps) ui.Node {
	st := p.Status
	rt := p.Runtime
	busy := p.BusyAction != ""
	modeBadge := "GWC v8 · Pure Go WASM Web"
	if rt.Mode == "desktop" {
		modeBadge = "GWC v8 · Native Windows Desktop + Tray"
	}

	lanNodes := make([]ui.Node, 0, len(rt.LANURLs)+len(rt.BackendLANs)+len(st.LANURLs))
	for _, u := range rt.LANURLs {
		lanNodes = append(lanNodes, Div(ClassStr("kv"), Span("LAN GWC Web"), Code(u)))
	}
	if len(rt.BackendLANs) > 0 {
		for _, u := range rt.BackendLANs {
			lanNodes = append(lanNodes, Div(ClassStr("kv"), Span("LAN API / MCP"), Code(u)))
		}
	} else {
		for _, u := range st.LANURLs {
			lanNodes = append(lanNodes, Div(ClassStr("kv"), Span("LAN Studio / API"), Code(u)))
		}
	}

	hitNodes := make([]ui.Node, 0, len(p.SearchHits))
	for _, h := range p.SearchHits {
		hitNodes = append(hitNodes, Div(
			ClassStr("search-hit"),
			A(Href(h.URL), Target("_blank"), Rel("noopener noreferrer"), h.Title),
			Div(h.Snippet),
		))
	}

	searchLabel := "Search"
	if p.SearchBusy {
		searchLabel = "Searching…"
	}

	return Div(
		ClassStr("scroll-view"),
		Div(
			ClassStr("deck-header"),
			Div(H2("Control Deck"), P("Runtime telemetry, LAN endpoints, voice engines, and quick web search.")),
			Button(ClassStr("btn"), Type("button"), OnClick(p.OnClose), "← Back to Chat"),
		),
		Div(
			ClassStr("deck-grid"),
			Div(
				ClassStr("card"),
				H2(Span("Inkling 2 Mini Runtime"), Span(ClassStr("pill ready"), st.State)),
				Div(ClassStr("kv"), Span("Host"), Code(modeBadge)),
				If(st.GPUMemory != nil, Div(ClassStr("kv"), Span("VRAM"), Code(fmt.Sprintf("%.1f / %.0f GiB", safeAlloc(st.GPUMemory), safeDed(st.GPUMemory))))),
				Div(ClassStr("kv"), Span("OpenAI API"), Code(rt.BackendURL+"/v1")),
				Div(ClassStr("kv"), Span("MCP server"), Code(rt.MCPURL)),
				Div(lanNodes),
				Div(
					ClassStr("row"),
					Button(ClassStr("btn primary"), Disabled(busy || st.State == "loaded" || st.State == "loading"), OnClick(p.OnLoadModel), "Load Model"),
					Button(ClassStr("btn"), Disabled(busy || st.State == "unloaded"), OnClick(p.OnUnloadModel), "Unload Model"),
				),
			),
			Div(
				ClassStr("card"),
				H2(Span("Voice & Wake Engines"), Span(ClassStr("pill"), st.Voice.TTS.Engine)),
				Div(ClassStr("kv"), Span("Nemotron ASR"), Code(st.Voice.STT.State)),
				Div(ClassStr("kv"), Span("TTS state"), Code(st.Voice.TTS.State)),
				Div(ClassStr("kv"), Span("Wake word"), Code(st.Voice.Wake.WakeWord)),
				Div(
					ClassStr("row"),
					Button(ClassStr("btn"), Disabled(busy), OnClick(p.OnWarmSTT), "Warm STT"),
					Button(ClassStr("btn"), Disabled(busy), OnClick(p.OnWarmTTS), "Warm TTS"),
					Button(ClassStr("btn"), Disabled(busy), OnClick(p.OnUnloadVoice), "Unload Voice"),
				),
			),
			Div(
				ClassStr("card"),
				H2(Span("DuckDuckGo Quick Search"), Span(ClassStr("pill ready"), st.Search.Provider)),
				Div(
					ClassStr("row"),
					Input(ClassStr("text-input"), Type("text"), Value(p.SearchQuery), Placeholder("Search the web…"),
						OnInput(func(e ui.Event) { p.OnSearchInput(e.GetValue()) }),
						OnKeyDown(func(e ui.Event) {
							if e.GetKey() == "Enter" {
								e.PreventDefault()
								p.OnRunSearch()
							}
						})),
					Button(ClassStr("btn primary"), Disabled(p.SearchBusy), OnClick(p.OnRunSearch), searchLabel),
				),
				Div(hitNodes),
			),
		),
	)
}

func optionList(values []string, selected string) []ui.Node {
	nodes := make([]ui.Node, 0, len(values))
	for _, v := range values {
		nodes = append(nodes, Option(Value(v), SelectedIf(v == selected), v))
	}
	return nodes
}

func safeAlloc(g *domain.GPUMemory) float64 {
	if g == nil {
		return 0
	}
	return g.AllocatedGiB
}

func safeDed(g *domain.GPUMemory) float64 {
	if g == nil {
		return 0
	}
	return g.DedicatedGiB
}

func formatMCPJSON(servers []domain.McpServerConfig) string {
	if len(servers) == 0 {
		return "[]"
	}
	raw, err := json.MarshalIndent(servers, "", "  ")
	if err != nil {
		return "[]"
	}
	return string(raw)
}

func parseMCPJSON(text string) ([]domain.McpServerConfig, error) {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return []domain.McpServerConfig{}, nil
	}
	var out []domain.McpServerConfig
	if err := json.Unmarshal([]byte(trimmed), &out); err != nil {
		return nil, err
	}
	return out, nil
}
