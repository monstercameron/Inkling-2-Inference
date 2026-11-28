package view

import (
	"fmt"
	"strconv"
	"strings"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
	"inkling-studio/internal/l10n"
)

// SettingsTab describes one section of the settings dialog.
type SettingsTab struct{ ID, Icon string }

// SettingsTabs lists the dialog sections in order.
var SettingsTabs = []SettingsTab{
	{"appearance", "sun"},
	{"model", "cpu"},
	{"generation", "sparkles"},
	{"voice", "mic"},
	{"search", "search"},
	{"integrations", "plug"},
	{"memory", "bookmark"},
}

// SettingsDialog renders settings in a modal, focus-trapped overlay. Every
// close path (Escape, backdrop, header ×, footer Close) runs p.OnClose; the
// host then restores focus to #settings-trigger.
func SettingsDialog(p SettingsProps) ui.Node {
	focus := ui.UseFocusManager()
	lastTab := ui.UseRef("")
	// Roving tabindex: keyboard tab changes must move focus to the new tab.
	ui.UseEffect(func() func() {
		tab := currentTab(p.Tab)
		if p.Open && lastTab.Get() != "" && lastTab.Get() != tab {
			focus.FocusByID("settings-tab-" + tab)
		}
		lastTab.Set(tab)
		return nil
	}, p.Tab, p.Open)
	// The overlay mounts only while open: AccessibleOverlay's own hook count
	// differs between its open and closed states.
	if !p.Open {
		return nil
	}
	return ui.CreateElement(ui.AccessibleOverlay, ui.AccessibleOverlayProps{
		Open:                 true,
		Target:               ui.PortalTarget{Selector: "#" + OverlayRootID},
		AppRootSelector:      "#" + AppShellID,
		Kind:                 ui.OverlayKindDialog,
		Role:                 "dialog",
		LabelledBy:           "settings-title",
		DescribedBy:          "settings-desc",
		Modal:                true,
		TrapFocus:            true,
		RestoreFocus:         false, // the host restores focus to #settings-trigger explicitly
		CloseOnEscape:        true,
		CloseOnOutsideClick:  true,
		LockScroll:           true,
		BackgroundInert:      true,
		Backdrop:             true,
		InitialFocusSelector: "#settings-tab-" + currentTab(p.Tab),
		BackdropClass:        "overlay-backdrop",
		SurfaceClass:         "dialog dialog-settings",
		OnDismiss:            p.OnClose,
		Child:                ui.CreateElement(SettingsBody, p),
	})
}

func currentTab(tab string) string {
	for _, t := range SettingsTabs {
		if t.ID == tab {
			return tab
		}
	}
	return SettingsTabs[0].ID
}

type tabRow struct {
	Tab    SettingsTab
	Index  int
	Active bool
}

// SettingsBody is the dialog content (also rendered natively in tests).
func SettingsBody(p SettingsProps) ui.Node {
	tr := UseTr()
	active := currentTab(p.Tab)
	rows := make([]tabRow, 0, len(SettingsTabs))
	for i, t := range SettingsTabs {
		rows = append(rows, tabRow{Tab: t, Index: i, Active: t.ID == active})
	}
	var panel ui.Node
	switch active {
	case "appearance":
		panel = ui.CreateElement(appearancePanel, p)
	case "model":
		panel = ui.CreateElement(modelPanel, p)
	case "generation":
		panel = ui.CreateElement(generationPanel, p)
	case "voice":
		panel = ui.CreateElement(voicePanelSettings, p)
	case "search":
		panel = ui.CreateElement(searchPanel, p)
	case "integrations":
		panel = ui.CreateElement(integrationsPanel, p)
	case "memory":
		panel = ui.CreateElement(memoryPanel, p)
	}
	return Div(ClassStr("dialog-inner"),
		Header(ClassStr("dialog-head"),
			Div(H2(ID("settings-title"), tr.T("settings.title")), P(ID("settings-desc"), ClassStr("muted"), tr.T("settings.desc"))),
			IconButton("close", tr.T("common.close"), p.OnClose),
		),
		// The shell (and its error banner) is inert behind the modal, so
		// validation and save errors are announced and dismissed here.
		If(!p.Error.IsZero(), Div(ClassStr("dialog-alert"), ui.CreateElement(ErrorBanner, ErrorBannerProps{Message: p.Error, OnClose: p.OnDismissError}))),
		Div(ClassStr("settings-layout"),
			Div(ClassStr("tablist"), Role("tablist"), Attr("aria-orientation", "vertical"), AriaLabel(tr.T("settings.sections")),
				MapKeyedComponent(rows, func(r tabRow) any { return r.Tab.ID }, func(r tabRow) ui.Node {
					return Button(
						ID("settings-tab-"+r.Tab.ID),
						ClassStr(ClassNames("tab", When(r.Active, "is-active"))),
						Type("button"),
						Role("tab"),
						AriaSelected(r.Active),
						AttrIf(r.Active, "aria-controls", "settings-panel-"+r.Tab.ID),
						TabIndex(pick(r.Active, 0, -1)),
						OnClick(func() { p.OnTab(r.Tab.ID) }),
						OnKeyDown(func(e ui.Event) {
							n := len(SettingsTabs)
							next := -1
							switch e.GetKey() {
							case "ArrowDown", "ArrowRight":
								next = (r.Index + 1) % n
							case "ArrowUp", "ArrowLeft":
								next = (r.Index - 1 + n) % n
							case "Home":
								next = 0
							case "End":
								next = n - 1
							}
							if next >= 0 {
								e.PreventDefault()
								p.OnTab(SettingsTabs[next].ID)
							}
						}),
						Icon(r.Tab.Icon),
						Span(tr.T("settings.tab."+r.Tab.ID)),
					)
				}),
			),
			Section(ID("settings-panel-"+active), ClassStr("tabpanel"), Role("tabpanel"), AriaLabelledBy("settings-tab-"+active), TabIndex(0),
				H3(ClassStr("panel-title"), tr.T("settings.tab."+active)),
				WithKey(panel, active),
			),
		),
		Footer(ClassStr("dialog-foot"),
			If(p.Dirty, Span(ClassStr("dirty-note"), Role("status"), Icon("info"), Span(tr.T("settings.unsaved")))),
			Button(ClassStr("btn btn-ghost"), Type("button"), OnClick(p.OnClose), tr.T("common.close")),
			Button(ClassStr("btn btn-primary"), Type("button"), Disabled(p.Busy || !p.Dirty), OnClick(p.OnSave), Icon("save"), Span(tr.T("settings.save"))),
		),
	)
}

func update(p SettingsProps, fn func(*domain.Settings)) {
	next := p.Draft
	fn(&next)
	p.OnDraftChange(next)
}

// RadioOption is one choice in a RadioGroup.
type RadioOption struct{ Value, Label, Icon string }

// RadioGroupProps describe a native radio group rendered as cards.
type RadioGroupProps struct {
	Name     string
	Legend   string
	Options  []RadioOption
	Value    string
	OnChange func(string)
}

// RadioGroup renders a fieldset of native radios; each card is a keyed component.
func RadioGroup(p RadioGroupProps) ui.Node {
	return Fieldset(ClassStr("radio-group"), Legend(p.Legend),
		Div(ClassStr("radio-cards"),
			MapKeyedComponent(p.Options, func(o RadioOption) any { return o.Value }, func(o RadioOption) ui.Node {
				id := p.Name + "-" + o.Value
				return Div(ClassStr("radio-card"),
					Input(ID(id), Type("radio"), Name(p.Name), Value(o.Value), Checked(o.Value == p.Value),
						OnChange(func(e ui.Event) {
							if e.IsChecked() {
								p.OnChange(o.Value)
							}
						})),
					Label(For(id), If(o.Icon != "", Icon(o.Icon)), Span(o.Label)),
				)
			}),
		),
	)
}

func appearancePanel(p SettingsProps) ui.Node {
	tr := UseTr()
	locales := make([]RadioOption, 0, len(l10n.Locales))
	for _, l := range l10n.Locales {
		locales = append(locales, RadioOption{Value: l.Code, Label: l.NativeName})
	}
	prefs := p.Prefs
	return Div(ClassStr("stack"),
		WithKey(ui.CreateElement(RadioGroup, RadioGroupProps{Name: "pref-locale", Legend: tr.T("settings.language"), Options: locales, Value: prefs.Locale,
			OnChange: func(v string) { prefs.Locale = v; p.OnPrefs(prefs) }}), "pref-locale"),
		WithKey(ui.CreateElement(RadioGroup, RadioGroupProps{Name: "pref-theme", Legend: tr.T("settings.theme"), Value: prefs.Theme,
			Options: []RadioOption{
				{"system", tr.T("settings.themeSystem"), "monitor"},
				{"dark", tr.T("settings.themeDark"), "moon"},
				{"light", tr.T("settings.themeLight"), "sun"},
			},
			OnChange: func(v string) { prefs.Theme = v; p.OnPrefs(prefs) }}), "pref-theme"),
		WithKey(ui.CreateElement(RadioGroup, RadioGroupProps{Name: "pref-motion", Legend: tr.T("settings.motion"), Value: prefs.Motion,
			Options: []RadioOption{
				{"system", tr.T("settings.motionSystem"), "sparkles"},
				{"reduce", tr.T("settings.motionReduce"), "stop"},
			},
			OnChange: func(v string) { prefs.Motion = v; p.OnPrefs(prefs) }}), "pref-motion"),
		P(ClassStr("hint"), tr.T("settings.appearanceHint")),
	)
}

func modelPanel(p SettingsProps) ui.Node {
	tr := UseTr()
	m := p.Model
	d := p.Draft
	return Div(ClassStr("stack"),
		Div(ClassStr("card status-card"),
			Div(ClassStr("status-line"),
				ModelChip(tr, m, false),
				Div(ClassStr("row"),
					Button(ClassStr("btn btn-primary btn-sm"), Type("button"), Disabled(p.Busy || m.State == ModelLoaded || m.State == ModelLoading), OnClick(p.OnLoadModel), Icon("power"), Span(tr.T("model.wake"))),
					Button(ClassStr("btn btn-sm"), Type("button"), Disabled(p.Busy || m.State == ModelUnloaded), OnClick(p.OnUnloadModel), Span(tr.T("model.unload"))),
				),
			),
			ui.If(m.State == ModelLoading, func() ui.Node { return LoadBar(tr, m) }),
			If(m.HasGPU, P(ClassStr("hint"), tr.T("model.gpuLong", Args{"used": tr.Num(m.GPUUsedGiB, 1), "total": tr.Num(m.GPUTotalGiB, 0)}))),
			If(m.HasSystemRAM, P(ClassStr("hint"), tr.T("settings.systemMemory", Args{"ram": tr.Num(m.RAMAvailGiB, 1), "commit": tr.Num(m.CommitGiB, 1)}))),
			If(m.Error != "", Div(ClassStr("banner banner-error"), Role("alert"), Icon("alert", "banner-icon"), P(ClassStr("banner-text"), m.Error))),
		),
		Field("set-model-path", tr.T("settings.modelPath"),
			Input(ID("set-model-path"), ClassStr("input mono"), Type("text"), Value(d.Load.ModelPath), AriaDescribedBy("set-model-path-hint"), Attr("spellcheck", "false"),
				OnInput(func(e ui.Event) { update(p, func(s *domain.Settings) { s.Load.ModelPath = e.GetValue() }) })),
			tr.T("settings.modelPathHint")),
		Div(ClassStr("grid-2"),
			Field("set-context", tr.T("settings.contextLength"),
				ui.CreateElement(NumberInput, NumberInputProps{ID: "set-context", Value: d.Load.ContextLength, Min: 512, Step: 512,
					OnChange: func(v int) { update(p, func(s *domain.Settings) { s.Load.ContextLength = v }) }}), ""),
			rangeField("set-gpu-frac", tr.T("settings.gpuFraction"), d.Load.GPUMemoryFraction, 0.1, 1, 0.05, tr.Num(d.Load.GPUMemoryFraction, 2),
				func(v float64) { update(p, func(s *domain.Settings) { s.Load.GPUMemoryFraction = v }) }),
		),
		Check(CheckRowProps{
			ID: "set-spec-decode", Icon: "sparkles",
			Label: tr.T("settings.specDecode"), Desc: tr.T("settings.specDecodeDesc"),
			Checked:  d.Load.SpeculativeDecoding,
			OnChange: func(v bool) { update(p, func(s *domain.Settings) { s.Load.SpeculativeDecoding = v }) },
		}),
		Field("set-draft-path", tr.T("settings.draftModelPath"),
			Input(ID("set-draft-path"), ClassStr("input mono"), Type("text"), Value(d.Load.DraftModelPath),
				Attr("placeholder", tr.T("settings.draftModelPathPlaceholder")),
				AriaDescribedBy("set-draft-path-hint"), Attr("spellcheck", "false"),
				OnInput(func(e ui.Event) { update(p, func(s *domain.Settings) { s.Load.DraftModelPath = e.GetValue() }) })),
			tr.T("settings.draftModelPathHint")),
		WithKey(ui.CreateElement(RadioGroup, RadioGroupProps{
			Name: "set-turbo-mode", Legend: tr.T("settings.turboMode"),
			Value: pick(d.Load.TurboMode == "", "off", d.Load.TurboMode),
			Options: []RadioOption{
				{"off", tr.T("settings.turboOff"), "shield"},
				{"turbo", tr.T("settings.turboOn"), "gauge"},
				{"turbo-max", tr.T("settings.turboMax"), "sparkles"},
			},
			OnChange: func(v string) { update(p, func(s *domain.Settings) { s.Load.TurboMode = v }) },
		}), "set-turbo-mode"),
		P(ClassStr("hint"), tr.T("settings.turboHint")),
		P(ClassStr("hint"), tr.T("settings.reloadHint")),
	)
}

func rangeField(id, label string, value, min, max, step float64, display string, onChange func(float64)) ui.Node {
	return Div(ClassStr("field"),
		Div(ClassStr("field-head"), Label(For(id), label), Output(For(id), ClassStr("range-value"), display)),
		Input(ID(id), ClassStr("range"), Type("range"), Attr("min", fmtF(min)), Attr("max", fmtF(max)), Attr("step", fmtF(step)),
			Value(fmtF(value)), Attr("aria-valuetext", display),
			OnInput(func(e ui.Event) {
				if v, err := strconv.ParseFloat(e.GetValue(), 64); err == nil {
					onChange(v)
				}
			})),
	)
}

func generationPanel(p SettingsProps) ui.Node {
	tr := UseTr()
	g := p.Draft.Generation
	return Div(ClassStr("stack"),
		Field("set-system", tr.T("settings.systemPrompt"),
			Textarea(ID("set-system"), ClassStr("input"), Rows(5), Value(g.SystemPrompt), AriaDescribedBy("set-system-hint"),
				OnInput(func(e ui.Event) { update(p, func(s *domain.Settings) { s.Generation.SystemPrompt = e.GetValue() }) })),
			tr.T("settings.systemPromptHint")),
		Div(ClassStr("grid-2"),
			Field("set-effort", tr.T("composer.effort"), Sel(SelectProps{ID: "set-effort", Value: g.ReasoningEffort, Options: EffortLevels,
				LabelFor: func(v string) string { return tr.T("effort." + v) },
				OnChange: func(v string) { update(p, func(s *domain.Settings) { s.Generation.ReasoningEffort = v }) }}), ""),
			Field("set-format", tr.T("settings.responseFormat"), Sel(SelectProps{ID: "set-format", Value: g.ResponseFormat, Options: []string{"text", "json_object", "json_schema"},
				LabelFor: func(v string) string { return tr.T("format." + v) },
				OnChange: func(v string) { update(p, func(s *domain.Settings) { s.Generation.ResponseFormat = v }) }}), ""),
		),
		If(g.ResponseFormat == "json_schema", ui.CreateElement(jsonSchemaField, p)),
		Div(ClassStr("grid-3"),
			rangeField("set-temp", tr.T("settings.temperature"), g.Temperature, 0, 2, 0.05, tr.Num(g.Temperature, 2),
				func(v float64) { update(p, func(s *domain.Settings) { s.Generation.Temperature = v }) }),
			rangeField("set-topp", tr.T("settings.topP"), g.TopP, 0.01, 1, 0.01, tr.Num(g.TopP, 2),
				func(v float64) { update(p, func(s *domain.Settings) { s.Generation.TopP = v }) }),
			Field("set-max", tr.T("settings.maxTokens"),
				ui.CreateElement(NumberInput, NumberInputProps{ID: "set-max", Value: g.MaxTokens, Min: 1,
					OnChange: func(v int) { update(p, func(s *domain.Settings) { s.Generation.MaxTokens = v }) }}), ""),
		),
		Check(CheckRowProps{ID: "set-compact", Icon: "history", Label: tr.T("settings.compaction"), Desc: tr.T("settings.compactionDesc"),
			Checked: g.ContextCompaction, OnChange: func(v bool) { update(p, func(s *domain.Settings) { s.Generation.ContextCompaction = v }) }}),
	)
}

func jsonSchemaField(p SettingsProps) ui.Node {
	tr := UseTr()
	return Field("set-schema", tr.T("settings.jsonSchema"),
		Textarea(ID("set-schema"), ClassStr("input mono"), Rows(5), Attr("spellcheck", "false"), Value(p.Draft.Generation.JSONSchema),
			OnInput(func(e ui.Event) { update(p, func(s *domain.Settings) { s.Generation.JSONSchema = e.GetValue() }) })), "")
}

func stateKey(s string) string {
	switch s {
	case "loaded", "loading", "unloaded", "error":
		return s
	}
	return "unknown"
}

type engineCardProps struct {
	Engine string
	Info   domain.EngineInfo
	Draft  domain.Settings
	Pick   func(engine, voice string)
}

func engineCard(e engineCardProps) ui.Node {
	tr := UseTr()
	d := e.Draft
	active := map[string]string{"magpie": d.Voice.MagpieVoice, "kokoro": d.Voice.KokoroVoice, "qwen3": d.Voice.TTSSpeaker}[e.Engine]
	status := tr.T("voice.notInstalled")
	if e.Info.Available {
		status = tr.T("voice.available")
		if d.Voice.TTSEngine == e.Engine {
			status = tr.T("voice.active")
		}
	}
	name := tr.T("engines." + engineKey(e.Engine))
	return Div(ClassStr("card voice-engine"),
		Div(ClassStr("status-line"), Strong(name), Span(ClassStr("badge"), status)),
		Ul(ClassStr("chips"), Role("list"), AriaLabel(tr.T("voice.voicesFor", Args{"engine": name})),
			MapKeyedComponent(e.Info.Voices, func(v string) any { return v }, func(v string) ui.Node {
				on := d.Voice.TTSEngine == e.Engine && active == v
				return Li(Button(ClassStr(ClassNames("chip", When(on, "is-active"))), Type("button"), AriaPressed(on),
					Disabled(!e.Info.Available), OnClick(func() { e.Pick(e.Engine, v) }), v))
			}),
		),
	)
}

func voicePanelSettings(p SettingsProps) ui.Node {
	tr := UseTr()
	st, d := p.Status, p.Draft
	engineState := func(key string) string { return tr.T("voice.state." + stateKey(key)) }
	var cards []engineCardProps
	for _, eng := range []string{"magpie", "kokoro", "qwen3"} {
		if info, ok := st.Voice.TTS.Engines[eng]; ok {
			cards = append(cards, engineCardProps{Engine: eng, Info: info, Draft: d, Pick: p.OnQuickVoice})
		}
	}
	return Div(ClassStr("stack"),
		Div(ClassStr("card"),
			Dl(ClassStr("kv-list"),
				Dt(tr.T("voice.stt")), Dd(engineState(st.Voice.STT.State)),
				Dt(tr.T("voice.tts")), Dd(engineState(st.Voice.TTS.State)),
				Dt(tr.T("voice.wake")), Dd(d.Voice.WakeWord),
			),
			Div(ClassStr("row"),
				Button(ClassStr("btn btn-sm"), Type("button"), Disabled(p.Busy), OnClick(p.OnWarmSTT), tr.T("voice.warmSTT")),
				Button(ClassStr("btn btn-sm"), Type("button"), Disabled(p.Busy), OnClick(p.OnWarmTTS), tr.T("voice.warmTTS")),
				Button(ClassStr("btn btn-sm btn-ghost"), Type("button"), Disabled(p.Busy), OnClick(p.OnUnloadVoice), tr.T("voice.unload")),
			),
		),
		Div(ClassStr("stack-sm"), MapKeyed(cards, func(c engineCardProps) any { return c.Engine }, func(c engineCardProps) ui.Node {
			return ui.CreateElement(engineCard, c)
		})),
		Div(ClassStr("grid-2"),
			Field("set-wake-word", tr.T("voice.wakeWordField"),
				Input(ID("set-wake-word"), ClassStr("input"), Type("text"), Value(d.Voice.WakeWord),
					OnInput(func(e ui.Event) { update(p, func(s *domain.Settings) { s.Voice.WakeWord = e.GetValue() }) })), ""),
			// Keyed by engine: each engine renders a different control (and handler set).
			WithKey(ui.CreateElement(speedField, p), pick(d.Voice.TTSEngine == "", "magpie", d.Voice.TTSEngine)),
		),
		Div(ClassStr("check-list"),
			Check(CheckRowProps{ID: "set-fillers", Icon: "dialog", Label: tr.T("voice.fillers"), Desc: tr.T("voice.fillersDesc"), Checked: d.Voice.ThinkingFillers,
				OnChange: func(v bool) { update(p, func(s *domain.Settings) { s.Voice.ThinkingFillers = v }) }}),
			Check(CheckRowProps{ID: "set-autosend", Icon: "send", Label: tr.T("voice.autoSend"), Desc: tr.T("voice.autoSendDesc"), Checked: d.Voice.AutoSendVoice,
				OnChange: func(v bool) { update(p, func(s *domain.Settings) { s.Voice.AutoSendVoice = v }) }}),
		),
	)
}

func searchPanel(p SettingsProps) ui.Node {
	tr := UseTr()
	s := p.Draft.Search
	return Div(ClassStr("stack"),
		Div(ClassStr("grid-3"),
			Field("set-provider", tr.T("search.provider"), Sel(SelectProps{ID: "set-provider", Value: s.Provider, Options: []string{"duckduckgo", "tavily", "brave", "searxng"},
				LabelFor: func(v string) string { return tr.T("search.providers." + v) },
				OnChange: func(v string) { update(p, func(x *domain.Settings) { x.Search.Provider = v }) }}), ""),
			Field("set-max-results", tr.T("search.maxResults"),
				ui.CreateElement(NumberInput, NumberInputProps{ID: "set-max-results", Value: s.MaxResults, Min: 1, Max: 12,
					OnChange: func(v int) { update(p, func(x *domain.Settings) { x.Search.MaxResults = v }) }}), ""),
			Field("set-safe", tr.T("search.safe"), Sel(SelectProps{ID: "set-safe", Value: s.SafeSearch, Options: []string{"moderate", "on", "off"},
				LabelFor: func(v string) string { return tr.T("search.safeLevels." + v) },
				OnChange: func(v string) { update(p, func(x *domain.Settings) { x.Search.SafeSearch = v }) }}), ""),
		),
		Div(ClassStr("grid-2"),
			Field("set-tavily", tr.T("search.tavilyKey"),
				Input(ID("set-tavily"), ClassStr("input"), Type("password"), Attr("autocomplete", "off"), Value(s.TavilyAPIKey),
					OnInput(func(e ui.Event) { update(p, func(x *domain.Settings) { x.Search.TavilyAPIKey = e.GetValue() }) })), tr.T("search.optional")),
			Field("set-brave", tr.T("search.braveKey"),
				Input(ID("set-brave"), ClassStr("input"), Type("password"), Attr("autocomplete", "off"), Value(s.BraveAPIKey),
					OnInput(func(e ui.Event) { update(p, func(x *domain.Settings) { x.Search.BraveAPIKey = e.GetValue() }) })), tr.T("search.optional")),
		),
		Field("set-searxng", tr.T("search.searxngURL"),
			Input(ID("set-searxng"), ClassStr("input mono"), Type("url"), Attr("inputmode", "url"), Value(s.SearXNGURL),
				OnInput(func(e ui.Event) { update(p, func(x *domain.Settings) { x.Search.SearXNGURL = e.GetValue() }) })), tr.T("search.optional")),
	)
}

func integrationsPanel(p SettingsProps) ui.Node {
	tr := UseTr()
	servers := p.Status.MCP.Servers
	return Div(ClassStr("stack"),
		P(ClassStr("hint"), tr.T("mcp.intro")),
		IfElse(len(servers) > 0,
			Ul(ClassStr("card status-list"), Role("list"), Map(servers, func(s domain.McpServerState) ui.Node {
				badge, tone := tr.T("mcp.disconnected"), ""
				if s.Connected {
					badge, tone = tr.T("mcp.connected", Args{"count": s.ToolCount}), "is-ok"
				} else if s.Error != nil && *s.Error != "" {
					badge, tone = *s.Error, "is-error"
				}
				return Li(ClassStr("status-line"), Span(Strong(s.Name), " ", Span(ClassStr("muted"), "("+s.Transport+")")), Span(ClassStr(ClassNames("badge", tone)), badge))
			})),
			P(ClassStr("empty-note"), tr.T("mcp.none")),
		),
		Field("set-mcp", tr.T("mcp.json"),
			Textarea(ID("set-mcp"), ClassStr("input mono"), Rows(8), Attr("spellcheck", "false"), Value(p.MCPText), AriaDescribedBy("set-mcp-hint"),
				OnInput(func(e ui.Event) { p.OnMCPTextChange(e.GetValue()) })),
			tr.T("mcp.jsonHint")),
		Button(ClassStr("btn btn-sm"), Type("button"), OnClick(p.OnReconnectMCP), Icon("refresh"), Span(tr.T("mcp.reconnect"))),
	)
}

func memoryPanel(p SettingsProps) ui.Node {
	tr := UseTr()
	if len(p.Memories) == 0 {
		return Div(ClassStr("empty-note"), Icon("bookmark"), P(tr.T("memory.empty")))
	}
	return Div(ClassStr("stack"),
		P(ClassStr("hint"), tr.T("memory.intro", Args{"count": len(p.Memories)})),
		Ul(ClassStr("memory-list"), Role("list"),
			MapKeyedComponent(p.Memories, func(m domain.MemoryItem) any { return m.ID }, func(m domain.MemoryItem) ui.Node {
				return Li(ClassStr("memory-row"),
					Div(ClassStr("memory-copy"), Strong(fmt.Sprintf("%s · %s", m.Category, m.Key)), P(m.Content)),
					IconButton("trash", tr.T("memory.delete", Args{"key": m.Key}), func() { p.OnDeleteMemory(m.ID) }, ClassStr("icon-btn icon-btn-sm danger")),
				)
			}),
		),
	)
}

// speedField binds the speaking-speed slider to the engine that is actually
// selected: Magpie and Kokoro have their own speed settings, Qwen3 has none.
func speedField(p SettingsProps) ui.Node {
	tr := UseTr()
	d := p.Draft
	engine := d.Voice.TTSEngine
	if engine == "" {
		engine = "magpie"
	}
	name := tr.T("engines." + engineKey(engine))
	label := tr.T("voice.speedFor", Args{"engine": name})
	speed := func(v float64) string { return tr.T("voice.speedValue", Args{"x": tr.Num(v, 2)}) }
	return Switch(engine,
		Case("kokoro", rangeField("set-kokoro-speed", label, d.Voice.KokoroSpeed, 0.5, 2, 0.05, speed(d.Voice.KokoroSpeed),
			func(v float64) { update(p, func(s *domain.Settings) { s.Voice.KokoroSpeed = v }) })),
		Case("magpie", rangeField("set-magpie-speed", label, d.Voice.MagpieSpeed, 0.5, 2, 0.05, speed(d.Voice.MagpieSpeed),
			func(v float64) { update(p, func(s *domain.Settings) { s.Voice.MagpieSpeed = v }) })),
		Default(Div(ClassStr("field"), P(ID("set-speed-note"), ClassStr("hint"), Icon("info"), Span(tr.T("voice.speedUnsupported", Args{"engine": name}))))),
	)
}

// NumberInputProps describe an integer field that commits only valid values.
type NumberInputProps struct {
	ID       string
	Value    int
	Min, Max int // Max 0 = unbounded
	Step     int
	OnChange func(int)
}

// NumberInput keeps the raw text locally so partial edits (clearing "4096"
// before typing "8192") are not snapped back by the next status re-render;
// only in-range integers are committed, and blur restores the committed value.
func NumberInput(p NumberInputProps) ui.Node {
	raw := ui.UseState(strconv.Itoa(p.Value))
	parse := func(t string) (int, bool) {
		v, err := strconv.Atoi(strings.TrimSpace(t))
		return v, err == nil && v >= p.Min && (p.Max == 0 || v <= p.Max)
	}
	// Adopt external changes (reset, save, discard) unless the text already means it.
	ui.UseEffect(func() func() {
		if v, ok := parse(raw.Get()); !ok || v != p.Value {
			raw.Set(strconv.Itoa(p.Value))
		}
		return nil
	}, p.Value)
	useSyncedValue(p.ID, raw.Get())
	return Input(ID(p.ID), ClassStr("input"), Type("number"), Attr("inputmode", "numeric"),
		Attr("min", strconv.Itoa(p.Min)), AttrIf(p.Max > 0, "max", strconv.Itoa(p.Max)), AttrIf(p.Step > 0, "step", strconv.Itoa(p.Step)),
		Value(raw.Get()), AttrIf(func() bool { _, ok := parse(raw.Get()); return !ok }(), "aria-invalid", "true"),
		OnInput(func(e ui.Event) {
			t := e.GetValue()
			raw.Set(t)
			if v, ok := parse(t); ok && v != p.Value {
				p.OnChange(v)
			}
		}),
		OnBlur(func() {
			if _, ok := parse(raw.Get()); !ok {
				raw.Set(strconv.Itoa(p.Value))
			}
		}),
	)
}
