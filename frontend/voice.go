//go:build js && wasm

package main

import (
	"encoding/json"
	"fmt"
	"inkling-studio/frontend/view"
	"math"
	"reflect"
	"strings"
	"sync"
	"syscall/js"
	"time"

	"inkling-studio/internal/domain"
)

// VoiceUIState represents the reactive snapshot rendered by the GWC Voice UI.
type VoiceUIState struct {
	Phase            string // "idle" | "connecting" | "recording" | "finishing"
	Label            view.Txt
	Detail           view.Txt
	ElapsedSec       int
	CooldownActive   bool
	CooldownProgress float64
	CooldownRemainMs int64
	CooldownImminent bool
	AudioDucked      bool
	WakeMode         string // "off" | "armed" | "paused" | "triggered" | "hearing"
	SpeakingMsgID    string
	SpeakingState    string // "" | "loading" | "playing"
	SpeakingDucked   bool
}

type speechQueueItem struct {
	text     string
	isFiller bool
	profile  domain.VoiceProfile
}

type readyAudioClip struct {
	blobURL      string
	isFiller     bool
	playbackRate float64
}

type SpeechRun struct {
	mu         sync.Mutex
	msgID      string
	cancelled  bool
	ducked     bool
	hasReal    bool
	finishedIn bool
	cursor     int
	profile    domain.VoiceProfile
	audio      js.Value
	tempURLs   []string
	synthCh    chan speechQueueItem
	playCh     chan readyAudioClip
	stopCh     chan struct{}
	renderSec  float64
	onMetrics  func(msgID string, renderSec float64, engine string)
}

type DictationRun struct {
	mu                sync.Mutex
	cancelled         bool
	phase             string
	fromWake          bool
	autoSend          bool
	duckedBargeIn     bool
	wakeWord          string
	baseText          string
	finalText         string
	partialText       string
	hasReceivedText   bool
	startedAt         time.Time
	lastTextAt        time.Time
	postWordTimeoutMs int64
	initialWakeMs     int64
	sharedAudioCtx    bool
	sharedMedia       bool
	wsReady           bool
	pendingAudio      [][]byte
	socket            js.Value
	audioCtx          js.Value
	media             js.Value
	source            js.Value
	processor         js.Value
	gain              js.Value
	procCb            js.Func
	onMsgCb           js.Func
	onErrCb           js.Func
	onCloseCb         js.Func
	stopTicker        chan struct{}
}

type WakeRun struct {
	mu        sync.Mutex
	cancelled bool
	paused    bool
	gate      *domain.WakeGate
	socket    js.Value
	audioCtx  js.Value
	media     js.Value
	source    js.Value
	processor js.Value
	gain      js.Value
	procCb    js.Func
	onMsgCb   js.Func
	onErrCb   js.Func
	onCloseCb js.Func
}

type VoiceController struct {
	mu sync.Mutex
	// Remote chat keeps follow-up audio on the original wake stream, including
	// samples already queued while the laptop recognizes the wake word.
	serverWakeFollowup bool

	uiState       VoiceUIState
	lastEmittedUI VoiceUIState
	hasEmittedUI  bool
	onUIChange    func(VoiceUIState)
	onPromptSet   func(string)
	onSubmit      func(promptText string, cutOffFirst bool)
	onCutOff      func()
	onNotify      func(title, msg view.Txt)
	onError       func(msg view.Txt)
	getProfile    func() domain.VoiceProfile
	getWakeWord   func() string
	getWakeSens   func() float64
	getAutoSend   func() bool
	getFillers    func() bool

	activeSpeech  *SpeechRun
	speechDucked  bool
	rampStop      chan struct{}
	dictation     *DictationRun
	wake          *WakeRun
	recentFillers []string
}

func NewVoiceController() *VoiceController {
	return &VoiceController{
		uiState: VoiceUIState{
			Phase:    "idle",
			WakeMode: "off",
		},
	}
}

func (vc *VoiceController) emitUI() {
	if vc.onUIChange == nil {
		return
	}
	snap := vc.uiState
	if vc.hasEmittedUI && reflect.DeepEqual(snap, vc.lastEmittedUI) {
		return
	}
	vc.lastEmittedUI = snap
	vc.hasEmittedUI = true
	go vc.onUIChange(snap)
}

func (vc *VoiceController) SetSpeechDucked(ducked bool, immediate bool) {
	vc.mu.Lock()
	vc.speechDucked = ducked
	vc.uiState.AudioDucked = ducked
	vc.uiState.SpeakingDucked = ducked && vc.activeSpeech != nil
	sp := vc.activeSpeech
	if vc.rampStop != nil {
		close(vc.rampStop)
		vc.rampStop = nil
	}
	var audio js.Value
	if sp != nil {
		sp.mu.Lock()
		sp.ducked = ducked
		audio = sp.audio
		sp.mu.Unlock()
	}
	var stopCh chan struct{}
	if !audio.IsUndefined() && !audio.IsNull() {
		stopCh = make(chan struct{})
		vc.rampStop = stopCh
	}
	vc.emitUI()
	vc.mu.Unlock()

	if audio.IsUndefined() || audio.IsNull() {
		return
	}
	target := domain.SpeechNormalVolume
	fadeMs := domain.SpeechUnduckFadeMs
	if ducked {
		target = domain.SpeechDuckedVolume
		fadeMs = domain.SpeechDuckFadeMs
	}
	if immediate || fadeMs <= 0 {
		audio.Set("volume", target)
		return
	}
	start := domain.ClampVolume(audio.Get("volume").Float())
	if math.Abs(start-target) < 0.005 {
		audio.Set("volume", target)
		return
	}
	go func() {
		started := time.Now()
		dur := time.Duration(fadeMs) * time.Millisecond
		ticker := time.NewTicker(20 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-stopCh:
				return
			case <-ticker.C:
				t := float64(time.Since(started)) / float64(dur)
				vol := domain.EaseOutVolume(start, target, t)
				audio.Set("volume", vol)
				if t >= 1 {
					audio.Set("volume", target)
					return
				}
			}
		}
	}()
}

func (vc *VoiceController) syncWakeSensitivityLocked() {
	if vc.wake == nil || vc.wake.cancelled || vc.wake.gate == nil {
		return
	}
	if vc.activeSpeech != nil {
		vc.wake.gate.RMSThreshold = domain.WakeRMSSpeaking
	} else {
		vc.wake.gate.RMSThreshold = domain.WakeRMSIdle
	}
}

func (vc *VoiceController) setWakePausedLocked(paused bool) {
	if vc.wake == nil || vc.wake.cancelled {
		return
	}
	vc.wake.paused = paused
	if vc.wake.gate != nil {
		vc.wake.gate.SetPaused(paused)
	}
	if paused {
		vc.uiState.WakeMode = "paused"
	} else {
		vc.uiState.WakeMode = "armed"
	}
}

func (vc *VoiceController) StopSpeech() {
	vc.mu.Lock()
	if vc.rampStop != nil {
		close(vc.rampStop)
		vc.rampStop = nil
	}
	vc.speechDucked = false
	vc.uiState.AudioDucked = false
	vc.uiState.SpeakingDucked = false
	vc.uiState.SpeakingMsgID = ""
	vc.uiState.SpeakingState = ""
	sp := vc.activeSpeech
	vc.activeSpeech = nil
	vc.syncWakeSensitivityLocked()
	if vc.dictation == nil && vc.wake != nil && !vc.wake.cancelled {
		vc.setWakePausedLocked(false)
	}
	vc.emitUI()
	vc.mu.Unlock()

	if sp == nil {
		return
	}
	sp.mu.Lock()
	sp.cancelled = true
	select {
	case <-sp.stopCh:
	default:
		close(sp.stopCh)
	}
	if !sp.audio.IsUndefined() && !sp.audio.IsNull() {
		sp.audio.Set("onended", js.Null())
		sp.audio.Set("onerror", js.Null())
		sp.audio.Call("pause")
		sp.audio.Set("currentTime", 0)
		sp.audio.Set("volume", domain.SpeechNormalVolume)
		sp.audio = js.Undefined()
	}
	for _, u := range sp.tempURLs {
		js.Global().Get("URL").Call("revokeObjectURL", u)
	}
	sp.tempURLs = nil
	sp.mu.Unlock()
}

func (vc *VoiceController) IsSpeakingMsg(msgID string) bool {
	vc.mu.Lock()
	defer vc.mu.Unlock()
	return vc.activeSpeech != nil && vc.activeSpeech.msgID == msgID
}

func (vc *VoiceController) StartStreamingSpeech(msgID string, onMetrics func(string, float64, string)) *SpeechRun {
	vc.StopSpeech()
	prof := domain.VoiceProfile{Engine: "magpie", Speaker: "Aria", Language: "en-US", Speed: 1.4, PlaybackRate: 1.4}
	if vc.getProfile != nil {
		prof = vc.getProfile()
	}
	sp := &SpeechRun{
		msgID:     msgID,
		profile:   prof,
		synthCh:   make(chan speechQueueItem, 64),
		playCh:    make(chan readyAudioClip, 64),
		stopCh:    make(chan struct{}),
		onMetrics: onMetrics,
	}
	vc.mu.Lock()
	vc.activeSpeech = sp
	vc.uiState.SpeakingMsgID = msgID
	vc.uiState.SpeakingState = "loading"
	vc.syncWakeSensitivityLocked()
	vc.emitUI()
	vc.mu.Unlock()

	go vc.pumpSynthRun(sp)
	go vc.pumpSpeechRun(sp)
	return sp
}

func (vc *VoiceController) SpeakFullMessage(msgID, text string, onMetrics func(string, float64, string)) {
	if vc.IsSpeakingMsg(msgID) {
		vc.StopSpeech()
		return
	}
	clean := strings.TrimSpace(text)
	if clean == "" {
		return
	}
	sp := vc.StartStreamingSpeech(msgID, onMetrics)
	sp.Finish(clean)
}

// RetargetSpeech moves a streaming speech run onto the next assistant message
// of the same turn (a tool-call follow-up round). The run's metrics and the
// UI's speaking highlight both follow it, because the collapsed turn bubble is
// keyed on the turn's latest assistant message.
func (vc *VoiceController) RetargetSpeech(sp *SpeechRun, msgID string) {
	if sp == nil {
		return
	}
	sp.mu.Lock()
	sp.msgID = msgID
	sp.cursor = 0
	sp.mu.Unlock()
	vc.mu.Lock()
	if vc.activeSpeech == sp {
		vc.uiState.SpeakingMsgID = msgID
		vc.emitUI()
	}
	vc.mu.Unlock()
}

func (sp *SpeechRun) RefreshProfile(p domain.VoiceProfile) {
	sp.mu.Lock()
	sp.profile = p
	sp.mu.Unlock()
}

func (vc *VoiceController) snapshotRecentFillers() []string {
	vc.mu.Lock()
	defer vc.mu.Unlock()
	if len(vc.recentFillers) == 0 {
		return nil
	}
	out := make([]string, len(vc.recentFillers))
	copy(out, vc.recentFillers)
	return out
}

func (vc *VoiceController) rememberFiller(line string) {
	clean := strings.TrimSpace(line)
	if clean == "" {
		return
	}
	vc.mu.Lock()
	defer vc.mu.Unlock()
	vc.recentFillers = append(vc.recentFillers, clean)
	if len(vc.recentFillers) > 10 {
		vc.recentFillers = vc.recentFillers[len(vc.recentFillers)-10:]
	}
}

func (sp *SpeechRun) StartThinkingMask(vc *VoiceController, prompt string, history []string, dialogMode bool) {
	if vc.getFillers != nil && !vc.getFillers() {
		return
	}
	go func() {
		started := time.Now()
		// Brief grace period: ultra-fast TTFT replies skip the JEV cue call entirely.
		select {
		case <-time.After(140 * time.Millisecond):
		case <-sp.stopCh:
			return
		}
		sp.mu.Lock()
		skip := sp.cancelled || sp.hasReal
		sp.mu.Unlock()
		if skip {
			return
		}

		recent := vc.snapshotRecentFillers()
		cueCh := make(chan string, 1)
		go func() {
			var res struct {
				Text string `json:"text"`
			}
			body := map[string]any{
				"prompt":      prompt,
				"history":     history,
				"dialog_mode": dialogMode,
				"recent":      recent,
			}
			if err := httpJSON("POST", "/api/voice/thinking-cue", body, &res); err == nil {
				if clean := strings.TrimSpace(res.Text); clean != "" {
					cueCh <- clean
					return
				}
			}
			cueCh <- ""
		}()

		var opener string
		// Wait up to ~500 ms for the async KnowLine JEV cue before falling back locally.
		waitBudget := 500 * time.Millisecond
		select {
		case got := <-cueCh:
			opener = got
		case <-time.After(waitBudget):
		case <-sp.stopCh:
			return
		}

		// Ensure we still honor at least the 350 ms thinking threshold before speaking a filler.
		if rem := 350*time.Millisecond - time.Since(started); rem > 0 {
			select {
			case <-time.After(rem):
			case <-sp.stopCh:
				return
			}
		}

		sp.mu.Lock()
		skip = sp.cancelled || sp.hasReal
		sp.mu.Unlock()
		if skip {
			return
		}
		if opener == "" {
			opener = domain.PickFallbackThinkingCue(prompt, recent, time.Now().UnixNano())
		}
		vc.rememberFiller(opener)
		sp.enqueue(opener, true)
	}()
}

func (sp *SpeechRun) Feed(fullText string) {
	sp.mu.Lock()
	if sp.cancelled {
		sp.mu.Unlock()
		return
	}
	if strings.TrimSpace(fullText) != "" {
		sp.hasReal = true
	}
	sents, nextCursor := domain.ExtractSpeakableSentences(fullText, sp.cursor, false)
	sp.cursor = nextCursor
	sp.mu.Unlock()
	for _, s := range sents {
		sp.enqueue(s, false)
	}
}

func (sp *SpeechRun) Finish(fullText string) {
	sp.mu.Lock()
	if sp.cancelled || sp.finishedIn {
		sp.mu.Unlock()
		return
	}
	sp.hasReal = true
	sents, nextCursor := domain.ExtractSpeakableSentences(fullText, sp.cursor, true)
	sp.cursor = nextCursor
	sp.finishedIn = true
	sp.mu.Unlock()
	for _, s := range sents {
		sp.enqueue(s, false)
	}
	close(sp.synthCh)
}

var speechStripReplacer = strings.NewReplacer("*", "", "_", "", "`", "", "#", "", ">", "", "|", "")

func (sp *SpeechRun) enqueue(chunk string, isFiller bool) {
	clean := strings.TrimSpace(speechStripReplacer.Replace(chunk))
	if clean == "" {
		return
	}
	sp.mu.Lock()
	if sp.cancelled || (sp.finishedIn && isFiller) {
		sp.mu.Unlock()
		return
	}
	prof := sp.profile
	sp.mu.Unlock()

	item := speechQueueItem{
		text:     clean,
		isFiller: isFiller,
		profile:  prof,
	}
	select {
	case sp.synthCh <- item:
	case <-sp.stopCh:
	}
}

// pumpSynthRun synthesizes queued sentences strictly one at a time so single-stream
// GPU TTS engines (MagpieTTS / Qwen3-TTS) never contend, while pipelining sentence N+1
// during playback of sentence N.
func (vc *VoiceController) pumpSynthRun(sp *SpeechRun) {
	defer close(sp.playCh)
	for item := range sp.synthCh {
		sp.mu.Lock()
		if sp.cancelled || (item.isFiller && sp.hasReal) {
			sp.mu.Unlock()
			continue
		}
		sp.mu.Unlock()

		blobURL := vc.synthesizeSingleChunk(sp, item)
		if blobURL == "" {
			continue
		}
		select {
		case sp.playCh <- readyAudioClip{
			blobURL:      blobURL,
			isFiller:     item.isFiller,
			playbackRate: item.profile.PlaybackRate,
		}:
		case <-sp.stopCh:
			return
		}
	}
}

func (vc *VoiceController) synthesizeSingleChunk(sp *SpeechRun, item speechQueueItem) string {
	payload := domain.BuildTTSPayload(item.text, item.profile)
	raw, _ := json.Marshal(payload)

	for attempt := 0; attempt < 2; attempt++ {
		sp.mu.Lock()
		cancelled := sp.cancelled || (item.isFiller && sp.hasReal)
		sp.mu.Unlock()
		if cancelled {
			return ""
		}
		opts := js.Global().Get("Object").New()
		opts.Set("method", "POST")
		headers := js.Global().Get("Object").New()
		headers.Set("Content-Type", "application/json")
		opts.Set("headers", headers)
		opts.Set("body", string(raw))

		started := time.Now()
		resp, err := awaitPromise(js.Global().Call("fetch", "/api/voice/tts", opts))
		if err != nil {
			continue
		}
		if !resp.Get("ok").Bool() {
			if resp.Get("status").Int() == 503 && attempt == 0 {
				select {
				case <-time.After(150 * time.Millisecond):
					continue
				case <-sp.stopCh:
					return ""
				}
			}
			return ""
		}
		blob, err := awaitPromise(resp.Call("blob"))
		if err != nil {
			return ""
		}
		sp.mu.Lock()
		if sp.cancelled {
			sp.mu.Unlock()
			return ""
		}
		if !item.isFiller {
			sp.renderSec += time.Since(started).Seconds()
			if sp.onMetrics != nil {
				go sp.onMetrics(sp.msgID, sp.renderSec, item.profile.Engine)
			}
		}
		url := js.Global().Get("URL").Call("createObjectURL", blob).String()
		sp.tempURLs = append(sp.tempURLs, url)
		sp.mu.Unlock()
		return url
	}
	return ""
}

func (vc *VoiceController) pumpSpeechRun(sp *SpeechRun) {
	defer func() {
		vc.mu.Lock()
		isCurrent := vc.activeSpeech == sp
		vc.mu.Unlock()
		if isCurrent {
			vc.StopSpeech()
		}
	}()
	for clip := range sp.playCh {
		sp.mu.Lock()
		if sp.cancelled || (clip.isFiller && sp.hasReal) {
			sp.mu.Unlock()
			continue
		}
		sp.mu.Unlock()
		vc.playAudioClip(sp, clip.blobURL, clip.playbackRate)
	}
}

func (vc *VoiceController) playAudioClip(sp *SpeechRun, blobURL string, playbackRate float64) {
	audio := js.Global().Get("Audio").New(blobURL)
	audio.Set("preservesPitch", true)
	if playbackRate >= 0.5 && playbackRate <= 2.0 {
		audio.Set("playbackRate", playbackRate)
	}
	vc.mu.Lock()
	ducked := vc.speechDucked
	vol := domain.SpeechNormalVolume
	if ducked {
		vol = domain.SpeechDuckedVolume
	}
	audio.Set("volume", vol)
	sp.mu.Lock()
	sp.audio = audio
	sp.ducked = ducked
	sp.mu.Unlock()
	vc.uiState.SpeakingState = "playing"
	vc.uiState.SpeakingDucked = ducked
	vc.syncWakeSensitivityLocked()
	vc.emitUI()
	vc.mu.Unlock()

	done := make(chan struct{}, 1)
	var onEnd, onErr js.Func
	finish := func() {
		select {
		case done <- struct{}{}:
		default:
		}
	}
	onEnd = js.FuncOf(func(this js.Value, args []js.Value) any { finish(); return nil })
	onErr = js.FuncOf(func(this js.Value, args []js.Value) any { finish(); return nil })
	audio.Set("onended", onEnd)
	audio.Set("onerror", onErr)
	defer func() {
		audio.Set("onended", js.Null())
		audio.Set("onerror", js.Null())
		onEnd.Release()
		onErr.Release()
		sp.mu.Lock()
		if !sp.audio.IsUndefined() && sp.audio.Equal(audio) {
			sp.audio = js.Undefined()
		}
		sp.mu.Unlock()
	}()

	playPromise := audio.Call("play")
	if !playPromise.IsUndefined() && !playPromise.IsNull() {
		go func() {
			if _, err := awaitPromise(playPromise); err != nil {
				finish()
			}
		}()
	}

	select {
	case <-done:
	case <-sp.stopCh:
		audio.Call("pause")
	}
}

// ToggleWakeListening starts or stops hands-free pure-Go wake-word detection (/api/voice/wake).
func (vc *VoiceController) ToggleWakeListening() {
	vc.mu.Lock()
	active := vc.wake != nil && !vc.wake.cancelled
	vc.mu.Unlock()
	if active {
		vc.StopWakeListening()
		return
	}
	go vc.startWakeListening()
}

func (vc *VoiceController) StopWakeListening() {
	vc.mu.Lock()
	w := vc.wake
	vc.wake = nil
	vc.uiState.WakeMode = "off"
	vc.emitUI()
	vc.mu.Unlock()
	if w == nil {
		return
	}
	w.mu.Lock()
	w.cancelled = true
	if !w.processor.IsUndefined() && !w.processor.IsNull() {
		w.processor.Set("onaudioprocess", js.Null())
		w.processor.Call("disconnect")
	}
	if !w.source.IsUndefined() && !w.source.IsNull() {
		w.source.Call("disconnect")
	}
	if !w.gain.IsUndefined() && !w.gain.IsNull() {
		w.gain.Call("disconnect")
	}
	if !w.media.IsUndefined() && !w.media.IsNull() {
		tracks := w.media.Call("getTracks")
		for i := 0; i < tracks.Get("length").Int(); i++ {
			tracks.Index(i).Call("stop")
		}
	}
	if !w.audioCtx.IsUndefined() && !w.audioCtx.IsNull() {
		w.audioCtx.Call("close")
	}
	if !w.socket.IsUndefined() && !w.socket.IsNull() {
		if w.onMsgCb.Value.Truthy() {
			w.socket.Call("removeEventListener", "message", w.onMsgCb)
		}
		if w.onErrCb.Value.Truthy() {
			w.socket.Call("removeEventListener", "error", w.onErrCb)
		}
		if w.onCloseCb.Value.Truthy() {
			w.socket.Call("removeEventListener", "close", w.onCloseCb)
		}
		if w.socket.Get("readyState").Int() <= 1 {
			w.socket.Call("close")
		}
	}
	if w.procCb.Value.Truthy() {
		w.procCb.Release()
	}
	if w.onMsgCb.Value.Truthy() {
		w.onMsgCb.Release()
	}
	if w.onErrCb.Value.Truthy() {
		w.onErrCb.Release()
	}
	if w.onCloseCb.Value.Truthy() {
		w.onCloseCb.Release()
	}
	w.mu.Unlock()
}

func (vc *VoiceController) startWakeListening() {
	unlockChimeAudio()
	w := &WakeRun{}
	vc.mu.Lock()
	vc.wake = w
	vc.uiState.WakeMode = "armed"
	vc.emitUI()
	vc.mu.Unlock()

	nav := js.Global().Get("navigator")
	md := nav.Get("mediaDevices")
	if md.IsUndefined() || md.IsNull() {
		vc.StopWakeListening()
		if vc.onError != nil {
			vc.onError(view.Msg("errors.micInsecure"))
		}
		return
	}
	constraints := js.Global().Get("Object").New()
	audioCfg := js.Global().Get("Object").New()
	audioCfg.Set("channelCount", 1)
	audioCfg.Set("echoCancellation", true)
	audioCfg.Set("noiseSuppression", true)
	audioCfg.Set("autoGainControl", true)
	constraints.Set("audio", audioCfg)
	constraints.Set("video", false)

	media, err := awaitPromise(md.Call("getUserMedia", constraints))
	if err != nil {
		vc.StopWakeListening()
		if vc.onError != nil {
			vc.onError(view.Msg("errors.wakeMicDenied", view.Args{"error": err.Error()}))
		}
		return
	}

	if w.cancelled {
		tracks := media.Call("getTracks")
		for i := 0; i < tracks.Length(); i++ {
			tracks.Index(i).Call("stop")
		}
		return
	}
	w.media = media
	ws := js.Global().Get("WebSocket").New(buildWSURL("/api/voice/wake"))
	w.socket = ws
	ws.Set("binaryType", "arraybuffer")
	readyCh := make(chan error, 1)

	w.onMsgCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		if len(args) == 0 {
			return nil
		}
		var msg struct {
			Type     string `json:"type"`
			WakeWord string `json:"wake_word"`
			Command  string `json:"command"`
			Message  string `json:"message"`
		}
		if json.Unmarshal([]byte(args[0].Get("data").String()), &msg) != nil {
			return nil
		}
		switch msg.Type {
		case "wake.ready":
			ww := "computer"
			sens := 0.35
			if vc.getWakeWord != nil {
				ww = vc.getWakeWord()
			}
			if vc.getWakeSens != nil {
				sens = vc.getWakeSens()
			}
			cfg, _ := json.Marshal(map[string]any{"type": "wake.config", "wake_word": ww, "vad_threshold": sens})
			ws.Call("send", string(cfg))
			select {
			case readyCh <- nil:
			default:
			}
		case "error":
			select {
			case readyCh <- fmt.Errorf("%s", msg.Message):
			default:
			}
		case "wake.detected":
			if vc.serverWakeFollowup {
				vc.mu.Lock()
				vc.uiState.WakeMode = "triggered"
				vc.emitUI()
				vc.mu.Unlock()
				playWakeChime("ack")
			} else {
				go vc.handleWakeTriggered(msg.WakeWord, "")
			}
		case "wake.timeout", "wake.armed":
			if vc.serverWakeFollowup && !w.paused {
				vc.mu.Lock()
				vc.uiState.WakeMode = "armed"
				vc.emitUI()
				vc.mu.Unlock()
			}
		case "wake.command":
			go vc.handleWakeTriggered(msg.WakeWord, msg.Command)
		}
		return nil
	})
	w.onErrCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		select {
		case readyCh <- fmt.Errorf("wake WebSocket error"):
		default:
		}
		return nil
	})
	w.onCloseCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		go vc.StopWakeListening()
		return nil
	})
	ws.Call("addEventListener", "message", w.onMsgCb)
	ws.Call("addEventListener", "error", w.onErrCb)
	ws.Call("addEventListener", "close", w.onCloseCb)

	select {
	case err := <-readyCh:
		if err != nil {
			vc.StopWakeListening()
			if vc.onError != nil {
				vc.onError(view.RawText(err.Error()))
			}
			return
		}
	case <-time.After(12 * time.Second):
		vc.StopWakeListening()
		if vc.onError != nil {
			vc.onError(view.Msg("errors.wakeTimeout"))
		}
		return
	}

	acCtor := js.Global().Get("AudioContext")
	if acCtor.IsUndefined() {
		acCtor = js.Global().Get("webkitAudioContext")
	}
	if w.cancelled {
		return
	}
	audioCtx := acCtor.New()
	w.audioCtx = audioCtx
	_, _ = awaitPromise(audioCtx.Call("resume"))
	if w.cancelled {
		return
	}
	sr := audioCtx.Get("sampleRate").Float()
	gate := domain.NewWakeGate(sr)

	source := audioCtx.Call("createMediaStreamSource", media)
	proc := audioCtx.Call("createScriptProcessor", 1024, 1, 1)
	gain := audioCtx.Call("createGain")
	gain.Get("gain").Set("value", 0)

	w.mu.Lock()
	if w.cancelled {
		w.mu.Unlock()
		return
	}
	w.source = source
	w.processor = proc
	w.gain = gain
	w.gate = gate
	w.mu.Unlock()

	vc.mu.Lock()
	vc.syncWakeSensitivityLocked()
	vc.mu.Unlock()

	rawBuf := make([]byte, 1024*4)
	sampleBuf := make([]float32, 1024)
	w.procCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		if w.cancelled || w.paused || ws.Get("readyState").Int() != 1 {
			return nil
		}
		inBuf := args[0].Get("inputBuffer").Call("getChannelData", 0)
		rawBuf = copyFloat32ArrayBytes(inBuf, rawBuf)
		sampleBuf = domain.DecodeFloat32LE(rawBuf, sampleBuf)
		evts := gate.Process(sampleBuf)
		for _, ev := range evts {
			switch ev.Type {
			case "gate_open":
				vc.mu.Lock()
				if vc.uiState.WakeMode == "armed" {
					vc.uiState.WakeMode = "hearing"
					vc.emitUI()
				}
				vc.mu.Unlock()
			case "audio":
				u8 := js.Global().Get("Uint8Array").New(len(ev.Audio))
				js.CopyBytesToJS(u8, ev.Audio)
				ws.Call("send", u8.Get("buffer"))
			case "silence":
				vc.mu.Lock()
				if vc.uiState.WakeMode == "hearing" {
					vc.uiState.WakeMode = "armed"
					vc.emitUI()
				}
				vc.mu.Unlock()
				ws.Call("send", `{"type":"gate.silence"}`)
			}
		}
		return nil
	})
	proc.Set("onaudioprocess", w.procCb)
	source.Call("connect", proc)
	proc.Call("connect", gain)
	gain.Call("connect", audioCtx.Get("destination"))

	playWakeChime("armed")
	if vc.onNotify != nil {
		ww := "computer"
		if vc.getWakeWord != nil {
			ww = vc.getWakeWord()
		}
		vc.onNotify(view.Msg("toast.wakeActive"), view.Msg("toast.wakeActiveBody", view.Args{"word": ww}))
	}
}

func (vc *VoiceController) handleWakeTriggered(wakeWord, initialCmd string) {
	vc.mu.Lock()
	if vc.dictation != nil && !vc.dictation.cancelled {
		vc.mu.Unlock()
		return
	}
	wasSpeaking := vc.activeSpeech != nil
	w := vc.wake
	vc.mu.Unlock()

	// Always reset backend WakeEngineSession back to "armed" immediately so it never
	// lingers in followup mode and fires phantom wake.command events on ambient speech.
	if w != nil && !w.cancelled && !w.socket.IsUndefined() && !w.socket.IsNull() && w.socket.Get("readyState").Int() == 1 {
		w.socket.Call("send", `{"type":"wake.cancel_followup"}`)
	}

	cleanInit := strings.TrimSpace(initialCmd)
	if wasSpeaking && cleanInit != "" && domain.IsDisengagePhrase(cleanInit) {
		vc.SetSpeechDucked(false, false)
		playWakeChime("timeout")
		return
	}
	if wasSpeaking && cleanInit != "" && domain.IsStopSpeakingPhrase(cleanInit) {
		vc.StopSpeech()
		if vc.onCutOff != nil {
			vc.onCutOff()
		}
		playWakeChime("ack")
		return
	}

	// Fast-path single-breath command ("Computer, list my to dos"): submit immediately
	// with zero extra STT WebSocket round-trip or 2s wait!
	if cleanInit != "" {
		if wasSpeaking {
			vc.StopSpeech()
		}
		if vc.onCutOff != nil {
			vc.onCutOff()
		}
		playWakeChime("send")
		if vc.onSubmit != nil {
			vc.onSubmit(cleanInit, true)
		}
		return
	}

	if wasSpeaking {
		vc.SetSpeechDucked(true, false)
	}
	playWakeChime("ack")
	vc.mu.Lock()
	vc.setWakePausedLocked(true)
	vc.uiState.WakeMode = "triggered"
	vc.emitUI()
	vc.mu.Unlock()

	vc.StartDictation(true, true, wasSpeaking, wakeWord, "", "")
}

// ToggleDictation starts or finishes manual microphone dictation.
func (vc *VoiceController) ToggleDictation(currentPrompt string) {
	vc.mu.Lock()
	d := vc.dictation
	vc.mu.Unlock()
	if d != nil && !d.cancelled {
		if d.phase == "recording" {
			vc.StopDictationCommit()
		} else {
			vc.CancelDictation(true)
		}
		return
	}
	autoSend := vc.getAutoSend != nil && vc.getAutoSend()
	go vc.StartDictation(false, autoSend, false, "", "", currentPrompt)
}

func (vc *VoiceController) CancelDictation(restoreDucked bool) {
	vc.mu.Lock()
	d := vc.dictation
	vc.dictation = nil
	vc.uiState.Phase = "idle"
	vc.uiState.CooldownActive = false
	vc.uiState.CooldownImminent = false
	vc.uiState.CooldownProgress = 1
	vc.uiState.CooldownRemainMs = 0
	wasDuckedBarge := d != nil && d.duckedBargeIn
	baseText := ""
	if d != nil {
		baseText = d.baseText
	}
	vc.syncWakeSensitivityLocked()
	hasWake := vc.wake != nil && !vc.wake.cancelled
	vc.emitUI()
	vc.mu.Unlock()
	if hasWake {
		go func() {
			time.Sleep(180 * time.Millisecond)
			vc.mu.Lock()
			if vc.dictation == nil && vc.wake != nil && !vc.wake.cancelled {
				vc.setWakePausedLocked(false)
				vc.emitUI()
			}
			vc.mu.Unlock()
		}()
	}

	if d != nil {
		d.closeResources()
	}
	if restoreDucked && vc.onPromptSet != nil {
		vc.onPromptSet(baseText)
	}
	if restoreDucked && wasDuckedBarge {
		vc.SetSpeechDucked(false, false)
		playWakeChime("timeout")
	}
}

func (d *DictationRun) closeResources() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.cancelled = true
	d.pendingAudio = nil
	if d.stopTicker != nil {
		select {
		case <-d.stopTicker:
		default:
			close(d.stopTicker)
		}
	}
	if !d.processor.IsUndefined() && !d.processor.IsNull() {
		d.processor.Set("onaudioprocess", js.Null())
		d.processor.Call("disconnect")
	}
	if !d.source.IsUndefined() && !d.source.IsNull() {
		d.source.Call("disconnect")
	}
	if !d.gain.IsUndefined() && !d.gain.IsNull() {
		d.gain.Call("disconnect")
	}
	if !d.sharedMedia && !d.media.IsUndefined() && !d.media.IsNull() {
		tracks := d.media.Call("getTracks")
		for i := 0; i < tracks.Get("length").Int(); i++ {
			tracks.Index(i).Call("stop")
		}
	}
	if !d.sharedAudioCtx && !d.audioCtx.IsUndefined() && !d.audioCtx.IsNull() {
		d.audioCtx.Call("close")
	}
	if !d.socket.IsUndefined() && !d.socket.IsNull() {
		if d.onMsgCb.Value.Truthy() {
			d.socket.Call("removeEventListener", "message", d.onMsgCb)
		}
		if d.onErrCb.Value.Truthy() {
			d.socket.Call("removeEventListener", "error", d.onErrCb)
		}
		if d.onCloseCb.Value.Truthy() {
			d.socket.Call("removeEventListener", "close", d.onCloseCb)
		}
		if d.socket.Get("readyState").Int() <= 1 {
			d.socket.Call("close")
		}
	}
	if d.procCb.Value.Truthy() {
		d.procCb.Release()
	}
	if d.onMsgCb.Value.Truthy() {
		d.onMsgCb.Release()
	}
	if d.onErrCb.Value.Truthy() {
		d.onErrCb.Release()
	}
	if d.onCloseCb.Value.Truthy() {
		d.onCloseCb.Release()
	}
}

func (vc *VoiceController) StartDictation(fromWake, autoSend, duckedBargeIn bool, wakeWord, initialText, baseText string) {
	unlockChimeAudio()
	vc.mu.Lock()
	keepDucked := duckedBargeIn && vc.activeSpeech != nil
	vc.mu.Unlock()
	if !keepDucked {
		vc.StopSpeech()
	}
	vc.mu.Lock()
	vc.setWakePausedLocked(true)
	if wakeWord == "" && vc.getWakeWord != nil {
		wakeWord = vc.getWakeWord()
	}
	if wakeWord == "" {
		wakeWord = "computer"
	}
	d := &DictationRun{
		phase:             "connecting",
		fromWake:          fromWake,
		autoSend:          autoSend,
		duckedBargeIn:     keepDucked,
		wakeWord:          wakeWord,
		baseText:          baseText,
		finalText:         strings.TrimSpace(initialText),
		hasReceivedText:   strings.TrimSpace(initialText) != "",
		startedAt:         time.Now(),
		lastTextAt:        time.Now(),
		postWordTimeoutMs: domain.VoicePostWordTimeoutMs,
		initialWakeMs:     domain.VoiceInitialWakeTimeoutMs,
		stopTicker:        make(chan struct{}),
	}
	vc.dictation = d
	vc.uiState.Phase = "connecting"
	vc.uiState.AudioDucked = keepDucked
	if keepDucked {
		vc.uiState.Label = view.Msg("voice.ph.duckedStart", view.Args{"word": wakeWord})
		vc.uiState.Detail = view.Msg("voice.dt.duckedStart")
	} else if fromWake {
		vc.uiState.Label = view.Msg("voice.ph.wakeStarting", view.Args{"word": wakeWord})
		vc.uiState.Detail = view.Msg("voice.dt.warming")
	} else {
		vc.uiState.Label = view.Msg("voice.ph.starting")
		vc.uiState.Detail = view.Msg("voice.dt.connecting")
	}
	vc.emitUI()
	vc.mu.Unlock()

	if d.finalText != "" && vc.onPromptSet != nil {
		vc.onPromptSet(d.combinedText())
	}

	// Reuse the already-open wake AudioContext & MediaStream when available so
	// wake-triggered dictation skips a 300-900ms second getUserMedia + AudioContext init!
	var audioCtx, media js.Value
	vc.mu.Lock()
	if vc.wake != nil && !vc.wake.cancelled &&
		!vc.wake.audioCtx.IsUndefined() && !vc.wake.audioCtx.IsNull() &&
		!vc.wake.media.IsUndefined() && !vc.wake.media.IsNull() {
		audioCtx = vc.wake.audioCtx
		media = vc.wake.media
		d.sharedAudioCtx = true
		d.sharedMedia = true
	}
	vc.mu.Unlock()

	if audioCtx.IsUndefined() || audioCtx.IsNull() {
		acCtor := js.Global().Get("AudioContext")
		if acCtor.IsUndefined() {
			acCtor = js.Global().Get("webkitAudioContext")
		}
		audioCtx = acCtor.New()
		_, _ = awaitPromise(audioCtx.Call("resume"))
		if d.cancelled {
			return
		}
	}
	d.audioCtx = audioCtx
	sr := int(audioCtx.Get("sampleRate").Float())
	if sr <= 0 {
		sr = 48000
	}

	if media.IsUndefined() || media.IsNull() {
		constraints := js.Global().Get("Object").New()
		audioCfg := js.Global().Get("Object").New()
		audioCfg.Set("channelCount", 1)
		audioCfg.Set("echoCancellation", true)
		audioCfg.Set("noiseSuppression", true)
		constraints.Set("audio", audioCfg)
		constraints.Set("video", false)
		var err error
		media, err = awaitPromise(js.Global().Get("navigator").Get("mediaDevices").Call("getUserMedia", constraints))
		if err != nil {
			vc.CancelDictation(true)
			if vc.onError != nil {
				vc.onError(view.Msg("errors.micDenied", view.Args{"error": err.Error()}))
			}
			return
		}
		if d.cancelled {
			tracks := media.Call("getTracks")
			for i := 0; i < tracks.Get("length").Int(); i++ {
				tracks.Index(i).Call("stop")
			}
			return
		}
	}
	d.media = media

	// Open WebSocket and attach all event listeners synchronously (no awaits in between)
	// so the immediate "session.created" handshake frame is never missed.
	ws := js.Global().Get("WebSocket").New(buildWSURL("/api/voice/stt/realtime"))
	ws.Set("binaryType", "arraybuffer")
	d.socket = ws

	// Start capturing microphone audio immediately (buffering frames while the ~15ms
	// STT WebSocket handshake completes) so initial syllables after "Computer" are never clipped!
	source := audioCtx.Call("createMediaStreamSource", media)
	proc := audioCtx.Call("createScriptProcessor", 1024, 1, 1)
	gain := audioCtx.Call("createGain")
	gain.Get("gain").Set("value", 0)
	d.source = source
	d.processor = proc
	d.gain = gain

	rawBuf := make([]byte, 1024*4)
	sampleBuf := make([]float32, 1024)
	pcmBuf := make([]byte, 1024*2)
	d.procCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		if d.cancelled {
			return nil
		}
		d.mu.Lock()
		ph := d.phase
		ready := d.wsReady
		d.mu.Unlock()
		if ph != "recording" && ph != "connecting" {
			return nil
		}
		inBuf := args[0].Get("inputBuffer").Call("getChannelData", 0)
		rawBuf = copyFloat32ArrayBytes(inBuf, rawBuf)
		sampleBuf = domain.DecodeFloat32LE(rawBuf, sampleBuf)
		pcmBuf = domain.EncodeFloat32ToPCM16Into(sampleBuf, pcmBuf)
		if ready && ws.Get("readyState").Int() == 1 {
			u8 := js.Global().Get("Uint8Array").New(len(pcmBuf))
			js.CopyBytesToJS(u8, pcmBuf)
			ws.Call("send", u8.Get("buffer"))
		} else {
			d.mu.Lock()
			if !d.wsReady && len(d.pendingAudio) < 64 {
				cp := make([]byte, len(pcmBuf))
				copy(cp, pcmBuf)
				d.pendingAudio = append(d.pendingAudio, cp)
			}
			d.mu.Unlock()
		}
		return nil
	})
	proc.Set("onaudioprocess", d.procCb)
	source.Call("connect", proc)
	proc.Call("connect", gain)
	gain.Call("connect", audioCtx.Get("destination"))

	readyCh := make(chan error, 1)
	d.onMsgCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		if len(args) == 0 || d.cancelled {
			return nil
		}
		var msg struct {
			Type       string `json:"type"`
			Delta      string `json:"delta"`
			Transcript string `json:"transcript"`
			Message    string `json:"message"`
		}
		if json.Unmarshal([]byte(args[0].Get("data").String()), &msg) != nil {
			return nil
		}
		switch msg.Type {
		case "session.created":
			upd, _ := json.Marshal(map[string]any{"type": "session.update", "session": map[string]any{"sample_rate": sr}})
			ws.Call("send", string(upd))
		case "session.updated":
			select {
			case readyCh <- nil:
			default:
			}
		case "error":
			select {
			case readyCh <- fmt.Errorf("%s", msg.Message):
			default:
				go vc.CancelDictation(true)
				if vc.onError != nil {
					vc.onError(view.RawText(msg.Message))
				}
			}
		case "conversation.item.input_audio_transcription.delta":
			d.mu.Lock()
			if strings.TrimSpace(msg.Delta) != "" {
				d.lastTextAt = time.Now()
				d.hasReceivedText = true
			}
			d.partialText += msg.Delta
			txt := d.combinedText()
			d.mu.Unlock()
			if vc.onPromptSet != nil {
				vc.onPromptSet(txt)
			}
		case "conversation.item.input_audio_transcription.completed":
			d.mu.Lock()
			piece := strings.TrimSpace(msg.Transcript)
			if piece != "" {
				if d.finalText != "" {
					d.finalText += " " + piece
				} else {
					d.finalText = piece
				}
				d.lastTextAt = time.Now()
				d.hasReceivedText = true
			}
			d.partialText = ""
			txt := d.combinedText()
			finishing := d.phase == "finishing"
			d.mu.Unlock()
			if vc.onPromptSet != nil {
				vc.onPromptSet(txt)
			}
			if finishing {
				go vc.finalizeCommittedDictation(d, txt)
			}
		}
		return nil
	})
	d.onErrCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		select {
		case readyCh <- fmt.Errorf("speech WebSocket error"):
		default:
			go vc.CancelDictation(true)
		}
		return nil
	})
	d.onCloseCb = js.FuncOf(func(this js.Value, args []js.Value) any {
		d.mu.Lock()
		finishing := d.phase == "finishing" && !d.cancelled
		txt := d.combinedText()
		d.mu.Unlock()
		if finishing {
			go vc.finalizeCommittedDictation(d, txt)
		} else if !d.cancelled {
			go vc.CancelDictation(true)
		}
		return nil
	})
	ws.Call("addEventListener", "message", d.onMsgCb)
	ws.Call("addEventListener", "error", d.onErrCb)
	ws.Call("addEventListener", "close", d.onCloseCb)

	select {
	case err := <-readyCh:
		if err != nil {
			vc.CancelDictation(true)
			if vc.onError != nil {
				vc.onError(view.RawText(err.Error()))
			}
			return
		}
	case <-time.After(60 * time.Second):
		vc.CancelDictation(true)
		if vc.onError != nil {
			vc.onError(view.Msg("errors.asrTimeout"))
		}
		return
	}

	d.mu.Lock()
	queued := d.pendingAudio
	d.pendingAudio = nil
	d.wsReady = true
	d.phase = "recording"
	d.startedAt = time.Now()
	d.lastTextAt = time.Now()
	d.mu.Unlock()

	if ws.Get("readyState").Int() == 1 {
		for _, chunk := range queued {
			u8 := js.Global().Get("Uint8Array").New(len(chunk))
			js.CopyBytesToJS(u8, chunk)
			ws.Call("send", u8.Get("buffer"))
		}
	}

	vc.mu.Lock()
	vc.uiState.Phase = "recording"
	if d.duckedBargeIn {
		vc.uiState.Label = view.Msg("voice.ph.ducked", view.Args{"word": d.wakeWord})
		vc.uiState.Detail = view.Msg("voice.dt.duckedListen", view.Args{"seconds": float64(d.postWordTimeoutMs) / 1000})
	} else if d.fromWake {
		vc.uiState.Label = view.Msg("voice.ph.wakeListening", view.Args{"word": d.wakeWord})
		vc.uiState.Detail = view.Msg("voice.dt.wakeListen", view.Args{"seconds": float64(d.postWordTimeoutMs) / 1000})
	} else {
		vc.uiState.Label = view.Msg("voice.ph.listening")
		vc.uiState.Detail = view.Msg("voice.dt.dictation", view.Args{"seconds": float64(d.postWordTimeoutMs) / 1000})
	}
	vc.emitUI()
	vc.mu.Unlock()

	go vc.runCooldownLoop(d)
}

func (d *DictationRun) combinedText() string {
	spoken := strings.TrimSpace(strings.TrimSpace(d.finalText) + " " + strings.TrimSpace(d.partialText))
	if d.baseText != "" && spoken != "" {
		return d.baseText + " " + spoken
	}
	if spoken != "" {
		return spoken
	}
	return d.baseText
}

func (vc *VoiceController) runCooldownLoop(d *DictationRun) {
	ticker := time.NewTicker(60 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-d.stopTicker:
			return
		case <-ticker.C:
			d.mu.Lock()
			if d.cancelled || d.phase != "recording" {
				d.mu.Unlock()
				return
			}
			elapsedSec := int(time.Since(d.startedAt).Seconds())
			fromWake := d.fromWake
			hasText := d.hasReceivedText
			ducked := d.duckedBargeIn
			quietMs := time.Since(d.lastTextAt).Milliseconds()
			activeTimeout := d.initialWakeMs
			if hasText {
				activeTimeout = d.postWordTimeoutMs
			}
			d.mu.Unlock()

			if fromWake || hasText {
				remMs := activeTimeout - quietMs
				if remMs <= 0 {
					vc.StopDictationCommit()
					return
				}
				showCooldown := (hasText && quietMs >= 180) || (!hasText && quietMs >= 1000)
				progress := float64(remMs) / float64(activeTimeout)
				// Smoothly animate the fuse bar in-place on DOM without full-App VDOM re-renders!
				if showCooldown {
					updateCooldownBarDOM(progress)
				}
				// Quantize displayed remaining time to 0.1s increments so GWC only re-renders
				// when visible text or flags actually change (instead of 16fps full-App redraws).
				tenthsMs := ((remMs + 50) / 100) * 100
				vc.mu.Lock()
				vc.uiState.ElapsedSec = elapsedSec
				vc.uiState.CooldownActive = showCooldown
				vc.uiState.CooldownRemainMs = tenthsMs
				vc.uiState.CooldownImminent = showCooldown && remMs <= 650
				if showCooldown {
					secs := view.Args{"seconds": float64(tenthsMs) / 1000.0}
					if ducked {
						if hasText {
							vc.uiState.Detail = view.Msg("voice.dt.interruptIn", secs)
						} else {
							vc.uiState.Detail = view.Msg("voice.dt.resumeIn", secs)
						}
					} else if fromWake {
						if hasText {
							vc.uiState.Detail = view.Msg("voice.dt.sendIn", secs)
						} else {
							vc.uiState.Detail = view.Msg("voice.dt.timeoutIn", secs)
						}
					} else {
						vc.uiState.Detail = view.Msg("voice.dt.finishIn", secs)
					}
				}
				vc.emitUI()
				vc.mu.Unlock()
			} else {
				vc.mu.Lock()
				vc.uiState.ElapsedSec = elapsedSec
				vc.emitUI()
				vc.mu.Unlock()
			}
		}
	}
}

func (vc *VoiceController) StopDictationCommit() {
	vc.mu.Lock()
	d := vc.dictation
	if d == nil || d.cancelled || d.phase != "recording" {
		vc.mu.Unlock()
		return
	}
	d.mu.Lock()
	d.phase = "finishing"
	txt := d.combinedText()
	ws := d.socket
	d.mu.Unlock()
	vc.uiState.Phase = "finishing"
	vc.uiState.Label = view.Msg("voice.ph.finishing")
	vc.uiState.Detail = view.Msg("voice.dt.committing")
	vc.uiState.CooldownActive = false
	vc.emitUI()
	vc.mu.Unlock()

	if !ws.IsUndefined() && !ws.IsNull() && ws.Get("readyState").Int() == 1 {
		ws.Call("send", `{"type":"input_audio_buffer.commit"}`)
		go func() {
			time.Sleep(450 * time.Millisecond)
			d.mu.Lock()
			still := !d.cancelled && d.phase == "finishing"
			finalTxt := d.combinedText()
			d.mu.Unlock()
			if still {
				vc.finalizeCommittedDictation(d, finalTxt)
			}
		}()
	} else {
		vc.finalizeCommittedDictation(d, txt)
	}
}

func (vc *VoiceController) finalizeCommittedDictation(d *DictationRun, fullText string) {
	vc.mu.Lock()
	if vc.dictation != d {
		vc.mu.Unlock()
		return
	}
	vc.dictation = nil
	vc.uiState.Phase = "idle"
	vc.uiState.CooldownActive = false
	vc.uiState.CooldownImminent = false
	vc.syncWakeSensitivityLocked()
	hasWake := vc.wake != nil && !vc.wake.cancelled
	vc.emitUI()
	vc.mu.Unlock()
	if hasWake {
		go func() {
			time.Sleep(180 * time.Millisecond)
			vc.mu.Lock()
			if vc.dictation == nil && vc.wake != nil && !vc.wake.cancelled {
				vc.setWakePausedLocked(false)
				vc.emitUI()
			}
			vc.mu.Unlock()
		}()
	}

	d.closeResources()

	clean := strings.TrimSpace(fullText)
	if d.duckedBargeIn {
		switch domain.ResolveBargeInDecision(clean) {
		case domain.BargeInResumeAudio:
			if vc.onPromptSet != nil {
				vc.onPromptSet(d.baseText)
			}
			vc.SetSpeechDucked(false, false)
			playWakeChime("timeout")
			return
		case domain.BargeInStopOnly:
			if vc.onPromptSet != nil {
				vc.onPromptSet(d.baseText)
			}
			vc.StopSpeech()
			if vc.onCutOff != nil {
				vc.onCutOff()
			}
			playWakeChime("ack")
			return
		default:
			vc.StopSpeech()
			if vc.onCutOff != nil {
				vc.onCutOff()
			}
			playWakeChime("send")
			if vc.onSubmit != nil {
				vc.onSubmit(clean, true)
			}
			return
		}
	}

	if d.fromWake && clean == "" {
		playWakeChime("timeout")
		return
	}
	if d.autoSend && clean != "" && vc.onSubmit != nil {
		if d.fromWake {
			playWakeChime("send")
		}
		vc.onSubmit(clean, d.fromWake)
	}
}
