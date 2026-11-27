package view

import (
	"fmt"
	"strings"

	. "github.com/monstercameron/GoWebComponents/v8/html/shorthand"
	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/frontend/internal/draft"
	"inkling-studio/internal/domain"
)

// EffortLevels are the reasoning-effort values accepted by the backend.
var EffortLevels = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// Composer renders the prompt form. Its own handlers (form submit, textarea
// input/keys, attach) are unconditional; every optional control is a child
// component so the hook order is identical on every render.
func Composer(p ComposerProps) ui.Node {
	tr := UseTr()
	o := p.Options
	prompt := draft.UseCurrent()
	value := useComposerValue(prompt, p.Text, false)
	enabled := 0
	for _, on := range []bool{o.SearchEnabled, o.BrowserEnabled, o.FSEnabled, o.AppsEnabled, o.MCPEnabled && p.MCPToolCount > 0} {
		if on {
			enabled++
		}
	}
	placeholder := tr.T("composer.placeholder")
	if p.ModelState == ModelUnloaded {
		placeholder = tr.T("composer.placeholderAsleep")
	}
	listening := p.Voice.Phase == "recording" || p.Voice.Phase == "connecting"
	recording := p.Voice.Phase != "" && p.Voice.Phase != "idle"

	return Div(ClassStr("composer-dock"),
		contents(If(recording, ui.CreateElement(VoiceBar, voiceBarProps{Voice: p.Voice, OnCancel: p.OnCancelVoice}))),
		Form(
			ClassStr(ClassNames("composer", When(listening, "is-listening"),
				When(p.Voice.WakeMode == "triggered", "is-wake"), When(p.Running, "is-running"))),
			AriaLabel(tr.T("composer.region")),
			OnSubmit(func(e ui.Event) {
				e.PreventDefault()
				if !p.Running {
					p.OnSubmit()
				}
			}),
			contents(ui.If(len(p.Attachments) > 0, func() ui.Node {
				return Ul(ClassStr("attachments"), Role("list"),
					AriaLabel(tr.T("composer.attachmentsLabel", Args{"count": len(p.Attachments)})),
					MapKeyedComponent(p.Attachments, func(a domain.Attachment) any { return a.ID }, func(a domain.Attachment) ui.Node {
						return Li(ClassStr("att-chip"),
							IfElse(a.Kind == "image",
								Img(ClassStr("att-thumb"), Src(a.DataURL), altText(""), AriaHidden(true)),
								Span(ClassStr("att-thumb is-file"), Icon("file"))),
							Span(ClassStr("att-name"), a.Name),
							IconButton("close", tr.T("composer.removeAttachment", Args{"name": a.Name}), func() { p.OnRemoveAttach(a.ID) }, ClassStr("icon-btn icon-btn-xs")),
						)
					}),
				)
			})),
			Label(For(ComposerInputID), ClassStr("sr-only"), tr.T("composer.inputLabel")),
			Textarea(
				ID(ComposerInputID),
				ClassStr("prompt"),
				Rows(1),
				Placeholder(placeholder),
				AriaDescribedBy("composer-hint"),
				Attr("enterkeyhint", "send"),
				Attr("spellcheck", "true"),
				value,
				OnInput(func(e ui.Event) { p.OnInput(e.GetValue()) }),
				OnKeyDown(func(e ui.Event) {
					k := keyInfo(e)
					if k.Composing {
						return
					}
					switch k.Key {
					case "Enter":
						if !k.Shift && !k.Alt {
							e.PreventDefault()
							live := e.GetValue()
							if (strings.TrimSpace(live) != "" || (prompt == nil && strings.TrimSpace(p.Text) != "") || len(p.Attachments) > 0) && !p.Running {
								p.OnSubmit()
							}
						}
					case "ArrowUp":
						if !k.Shift && p.OnHistory(-1) {
							e.PreventDefault()
						}
					case "ArrowDown":
						if !k.Shift && p.OnHistory(1) {
							e.PreventDefault()
						}
					case "Escape":
						if p.Running {
							e.PreventDefault()
							p.OnStop()
						}
					}
				}),
			),
			P(ID("composer-hint"), ClassStr("sr-only"), tr.T("composer.hint")),
			Div(ClassStr("composer-bar"),
				Div(ClassStr("composer-tools"),
					IconButton("clip", tr.T("composer.attach"), p.OnAttach),
					ui.CreateElement(PopoverButton, PopoverProps{
						ID:      "tools",
						Icon:    "tools",
						Label:   tr.T("tools.label"),
						Badge:   tr.Int(enabled),
						Hint:    tr.T("tools.enabledCount", Args{"count": enabled}),
						Content: ui.CreateElement(toolsPanel, p),
					}),
					Div(ClassStr("select-chip"),
						Label(For("effort-select"), Icon("bulb"), Span(ClassStr("sr-only"), tr.T("composer.effort"))),
						Sel(SelectProps{
							ID: "effort-select", Value: o.ReasoningEffort, Options: EffortLevels, Title: tr.T("composer.effort"),
							LabelFor: func(v string) string { return tr.T("effort." + v) },
							OnChange: func(v string) {
								next := o
								next.ReasoningEffort = v
								p.OnOptions(next)
							},
						}),
					),
					contents(ui.If(p.TTSAvailable, func() ui.Node {
						return ui.CreateElement(PopoverButton, PopoverProps{
							ID:      "voice",
							Icon:    "volume",
							Label:   tr.T("voice.label"),
							Badge:   When(o.AutoSpeak || o.DialogMode, "●"),
							Hint:    When(o.AutoSpeak, tr.T("voice.autoSpeakOn")),
							Align:   "end",
							Content: ui.CreateElement(voicePanel, p),
						})
					})),
				),
				Div(ClassStr("composer-actions"),
					contents(ui.If(p.WakeAvailable, func() ui.Node {
						return ui.CreateElement(IconButtonC, IconButtonProps{
							Icon: "radio", Label: tr.T("composer.wakeWord", Args{"word": p.WakeWord}),
							Pressed: ptr(p.Voice.WakeMode != "" && p.Voice.WakeMode != "off"),
							Class:   ClassNames("icon-btn wake-btn", "wake-"+p.Voice.WakeMode),
							OnClick: p.OnWake,
						})
					})),
					contents(ui.If(p.STTAvailable, func() ui.Node {
						return ui.CreateElement(IconButtonC, IconButtonProps{
							Icon:    "mic",
							Label:   tr.T(pick(recording, "composer.stopDictation", "composer.dictate")),
							Pressed: ptr(recording),
							Class:   ClassNames("icon-btn mic-btn", "phase-"+p.Voice.Phase),
							OnClick: p.OnMic,
						})
					})),
					prompt.Action(p.Text, func(text string) ui.Node {
						canSend := strings.TrimSpace(text) != "" || len(p.Attachments) > 0
						return ui.CreateElement(sendStopButton, sendStopProps{Running: p.Running, CanSend: canSend, OnStop: p.OnStop})
					}),
				),
			),
		),
		P(ClassStr("composer-note"), tr.T("composer.note")),
	)
}

type sendStopProps struct {
	Running bool
	CanSend bool
	OnStop  func()
}

// sendStopButton morphs between submit (send) and stop. It always owns the
// same single handler so switching modes never changes hook order.
func sendStopButton(p sendStopProps) ui.Node {
	tr := UseTr()
	label := tr.T("composer.send")
	if p.Running {
		label = tr.T("composer.stop")
	}
	return Button(
		ClassStr(ClassNames("send-btn", When(p.Running, "is-stop"))),
		Type(pick(p.Running, "button", "submit")),
		AriaLabel(label), Title(label),
		AttrIf(!p.Running, "aria-disabled", boolStr(!p.CanSend)),
		OnClick(func(e ui.Event) {
			if p.Running {
				e.PreventDefault()
				p.OnStop()
			}
		}),
		Icon(pick(p.Running, "stop", "send")),
	)
}

// toolsPanel lists what Inkling may use for this conversation.
func toolsPanel(p ComposerProps) ui.Node {
	tr := UseTr()
	o := p.Options
	set := func(fn func(*domain.ComposerOptions)) {
		next := o
		fn(&next)
		p.OnOptions(next)
	}
	return Fieldset(ClassStr("popover-body"),
		Legend(ClassStr("popover-title"), tr.T("tools.legend")),
		Div(ClassStr("check-list"),
			Check(CheckRowProps{ID: "tool-search", Icon: "globe", Label: tr.T("tools.search"), Desc: tr.T("tools.searchDesc"), Checked: o.SearchEnabled,
				OnChange: func(v bool) { set(func(n *domain.ComposerOptions) { n.SearchEnabled = v }) }}),
			Check(CheckRowProps{ID: "tool-browser", Icon: "eye", Label: tr.T("tools.browser"), Desc: tr.T("tools.browserDesc"), Checked: o.BrowserEnabled,
				OnChange: func(v bool) { set(func(n *domain.ComposerOptions) { n.BrowserEnabled = v }) }}),
			Check(CheckRowProps{ID: "tool-files", Icon: "folder", Label: tr.T("tools.files"), Desc: tr.T("tools.filesDesc"), Checked: o.FSEnabled,
				OnChange: func(v bool) { set(func(n *domain.ComposerOptions) { n.FSEnabled = v }) }}),
			Check(CheckRowProps{ID: "tool-apps", Icon: "apps", Label: tr.T("tools.apps"), Desc: tr.T("tools.appsDesc"), Checked: o.AppsEnabled,
				OnChange: func(v bool) { set(func(n *domain.ComposerOptions) { n.AppsEnabled = v }) }}),
			If(p.MCPToolCount > 0, Check(CheckRowProps{ID: "tool-mcp", Icon: "plug", Label: tr.T("tools.mcp", Args{"count": p.MCPToolCount}), Desc: tr.T("tools.mcpDesc"), Checked: o.MCPEnabled,
				OnChange: func(v bool) { set(func(n *domain.ComposerOptions) { n.MCPEnabled = v }) }})),
		),
	)
}

// voicePanel configures spoken replies.
func voicePanel(p ComposerProps) ui.Node {
	tr := UseTr()
	o := p.Options
	set := func(fn func(*domain.ComposerOptions)) {
		next := o
		fn(&next)
		p.OnOptions(next)
	}
	return Fieldset(ClassStr("popover-body"),
		Legend(ClassStr("popover-title"), tr.T("voice.legend")),
		Div(ClassStr("grid-2"),
			Field("voice-engine", tr.T("voice.engine"), Sel(SelectProps{ID: "voice-engine", Value: p.ActiveEngine, Options: p.Engines,
				LabelFor: func(v string) string { return tr.T("engines." + engineKey(v)) }, OnChange: p.OnEngine}), ""),
			Field("voice-name", tr.T("voice.voice"), Sel(SelectProps{ID: "voice-name", Value: p.ActiveVoice, Options: p.Voices,
				LabelFor: func(v string) string { return v }, OnChange: p.OnVoice}), ""),
		),
		Div(ClassStr("check-list"),
			Check(CheckRowProps{ID: "voice-autospeak", Icon: "volume", Label: tr.T("voice.autoSpeak"), Desc: tr.T("voice.autoSpeakDesc"), Checked: o.AutoSpeak,
				OnChange: func(v bool) { set(func(n *domain.ComposerOptions) { n.AutoSpeak = v }) }}),
			Check(CheckRowProps{ID: "voice-dialog", Icon: "dialog", Label: tr.T("voice.dialog"), Desc: tr.T("voice.dialogDesc"), Checked: o.DialogMode,
				OnChange: func(v bool) {
					set(func(n *domain.ComposerOptions) {
						n.DialogMode = v
						if v {
							n.AutoSpeak = true
						}
					})
				}}),
		),
	)
}

func engineKey(v string) string {
	switch v {
	case "magpie", "kokoro", "qwen3":
		return v
	}
	return "other"
}

type voiceBarProps struct {
	Voice    VoiceVM
	OnCancel func()
}

// VoiceBar shows live dictation / wake-word status with a cooldown fuse.
func VoiceBar(p voiceBarProps) ui.Node {
	tr := UseTr()
	v := p.Voice
	cancel := tr.T("voice.cancel")
	if v.AudioDucked {
		cancel = tr.T("voice.resumeAudio")
	}
	elapsed := fmt.Sprintf("%d:%02d", v.ElapsedSec/60, v.ElapsedSec%60)
	return Div(
		ClassStr(ClassNames("voice-bar", "phase-"+v.Phase, When(v.CooldownActive, "is-cooling"), When(v.CooldownImminent, "is-imminent"), When(v.AudioDucked, "is-ducked"))),
		Div(ClassStr("eq"), AriaHidden(true), Range(5, func(int) ui.Node { return Span() })),
		Div(ClassStr("voice-copy"),
			// Only the phase label is live; the countdown detail would be too chatty.
			Strong(Role("status"), tr.Text(v.Label)),
			Span(ClassStr("voice-detail"), tr.Text(v.Detail)),
		),
		Span(ClassStr("voice-timer"), Attr("aria-label", tr.T("voice.elapsed", Args{"time": elapsed})), elapsed),
		Button(ClassStr("btn btn-sm btn-ghost"), Type("button"), OnClick(p.OnCancel), cancel),
		// Driven directly by the host's DOM fast path (updateCooldownBarDOM).
		Div(ClassStr("fuse"), AriaHidden(true), Div(ID("voice-cooldown-fill"), ClassStr("fuse-fill"))),
	)
}
