package domain

import (
	"encoding/binary"
	"math"
	"regexp"
	"strings"
)

const (
	VoicePostWordTimeoutMs    = 1350
	VoiceInitialWakeTimeoutMs = 4500
	SpeechNormalVolume        = 1.0
	SpeechDuckedVolume        = 0.14
	SpeechDuckFadeMs          = 180
	SpeechUnduckFadeMs        = 420
	WakeRMSIdle               = 0.004
	WakeRMSSpeaking           = 0.011
	WakeTargetSampleRate      = 16000
	WakeFrameSamples          = 512 // 32 ms at 16 kHz (matches Silero VAD)
	WakeMaxPrerollFrames      = 14  // ~448 ms
	WakeHangoverFrames        = 8   // ~256 ms
)

// BargeInAction represents the domain decision after a wake-word ducked dictation completes.
type BargeInAction int

const (
	BargeInResumeAudio BargeInAction = iota // Disengage: restore volume back to 1.0
	BargeInStopOnly                         // Cut off speech/stream without sending a chat message
	BargeInInterruptSend                    // Cut off speech/stream and submit the new prompt
)

type VoiceProfile struct {
	Engine       string
	Speaker      string
	Language     string
	Instruct     string
	Speed        float64
	PlaybackRate float64
}

var (
	disengagePhraseRe = regexp.MustCompile(`(?i)^(?:(?:oh|uh|um|okay|ok|alright|all right|well|sorry|actually|yeah|no)\s+)*(?:never\s*mind|disengage|cancel|continue|keep\s+going|keep\s+talking|go\s+on|carry\s+on|resume|as\s+you\s+were|forget\s+it|ignore\s+(?:that|me)|nothing|go\s+ahead|that'?s\s+all|dismiss)(?:[\s,.!?]*)$`)
	stopSpeakingRe    = regexp.MustCompile(`(?i)^(?:(?:please|ok|okay|hey|just)\s+)*(?:stop|stop\s+talking|stop\s+speaking|be\s+quiet|quiet|hush|shut\s+up|mute|silence|enough)(?:[\s,.!?]*)$`)
	sentenceEndRe     = regexp.MustCompile(`([.!?](?:["')\]]+)?(?:\s+|\n)|\n\n)`)
	fallbackMathRe    = regexp.MustCompile(`(?i)\b(?:calculate|compute|math|equation|mortgage|interest|percent|sum|average|convert|solve)\b|\$\d|\d+%`)
	fallbackSearchRe  = regexp.MustCompile(`(?i)\b(?:search|look\s+up|latest|news|weather|price|stock|current|today|online|browse)\b`)
	fallbackCodeRe    = regexp.MustCompile("```" + `|(?i)\b(?:code|python|golang|rust|cuda|triton|bug|debug|refactor|function|api|kernel|script)\b`)
	fallbackPlanRe    = regexp.MustCompile(`(?i)\b(?:remind|reminder|timer|alarm|schedule|plan|todo|checklist)\b`)
	fallbackSupportRe = regexp.MustCompile(`(?i)\b(?:vent|stressed|overwhelmed|anxious|tired|frustrated|rough\s+day)\b`)
)

var fallbackThinkingCueBanks = map[string][]string{
	"math_calculate": {
		"Sure, let me crunch those numbers real quick.",
		"Give me a second to run the math on that.",
		"Let me work out the exact numbers for you.",
		"Running the calculation right now.",
	},
	"web_search": {
		"Sure thing, let me look that up for you.",
		"Give me a moment to check the latest info.",
		"Let me pull up what's current on that.",
		"Checking online for that right now.",
	},
	"code_technical": {
		"Let me trace through that logic for a second.",
		"Give me a moment to work through the code.",
		"Let me think through the cleanest way to build that.",
		"On it, let me inspect how that fits together.",
	},
	"schedule_plan": {
		"Sure, let me get that lined up for you.",
		"Give me a second to organize the timing on that.",
		"Let me get your schedule sorted out.",
		"Setting that up right now.",
	},
	"personal_support": {
		"I hear you, give me just a moment to think.",
		"Let me take a second to give you a thoughtful answer.",
		"Take a breath, let me sit with that for a second.",
		"Thanks for sharing that, let me gather my thoughts.",
	},
	"general": {
		"Let me think about that for a second.",
		"Sure thing, let me look into that.",
		"Good question, give me just a moment.",
		"Let me work through that real quick.",
		"Give me just a quick moment on that.",
	},
}

// PickFallbackThinkingCue selects an intent-matched, non-repeating fallback thinking
// voice line whenever the async backend KnowLine thinking-cue endpoint is unavailable or slow.
func PickFallbackThinkingCue(prompt string, recent []string, seed int64) string {
	key := "general"
	switch {
	case fallbackMathRe.MatchString(prompt):
		key = "math_calculate"
	case fallbackSearchRe.MatchString(prompt):
		key = "web_search"
	case fallbackCodeRe.MatchString(prompt):
		key = "code_technical"
	case fallbackPlanRe.MatchString(prompt):
		key = "schedule_plan"
	case fallbackSupportRe.MatchString(prompt):
		key = "personal_support"
	}
	bank := fallbackThinkingCueBanks[key]
	if len(bank) == 0 {
		bank = fallbackThinkingCueBanks["general"]
	}
	avoid := make(map[string]bool, len(recent))
	for _, r := range recent {
		avoid[r] = true
	}
	candidates := make([]string, 0, len(bank))
	for _, line := range bank {
		if !avoid[line] {
			candidates = append(candidates, line)
		}
	}
	if len(candidates) == 0 {
		candidates = bank
	}
	if seed < 0 {
		seed = -seed
	}
	return candidates[int(seed%int64(len(candidates)))]
}

func IsDisengagePhrase(text string) bool {
	clean := strings.TrimSpace(text)
	return clean != "" && disengagePhraseRe.MatchString(clean)
}

func IsStopSpeakingPhrase(text string) bool {
	clean := strings.TrimSpace(text)
	return clean != "" && stopSpeakingRe.MatchString(clean)
}

// ResolveBargeInDecision decides whether a spoken utterance during ducked playback
// should restore normal volume, cut off silently, or cut off and submit as a new prompt.
func ResolveBargeInDecision(transcript string) BargeInAction {
	clean := strings.TrimSpace(transcript)
	if clean == "" || IsDisengagePhrase(clean) {
		return BargeInResumeAudio
	}
	if IsStopSpeakingPhrase(clean) {
		return BargeInStopOnly
	}
	return BargeInInterruptSend
}

// ActiveVoiceProfile resolves the active TTS VoiceProfile from Settings + VoiceStatus.
func ActiveVoiceProfile(vs *VoiceSettings, st VoiceStatus, dialogMode bool) VoiceProfile {
	engine := "magpie"
	if vs != nil && vs.TTSEngine != "" {
		engine = vs.TTSEngine
	} else if st.TTS.Engine != "" {
		engine = st.TTS.Engine
	}
	switch engine {
	case "kokoro":
		speaker := "af_heart"
		speed := 1.0
		if vs != nil {
			if vs.KokoroVoice != "" {
				speaker = vs.KokoroVoice
			}
			if vs.KokoroSpeed >= 0.5 && vs.KokoroSpeed <= 2.0 {
				speed = vs.KokoroSpeed
			}
		}
		return VoiceProfile{Engine: "kokoro", Speaker: speaker, Speed: speed, PlaybackRate: 1.0}
	case "qwen3":
		speaker := "Ryan"
		lang := "English"
		instruct := ""
		if vs != nil {
			if vs.TTSSpeaker != "" {
				speaker = vs.TTSSpeaker
			}
			if vs.TTSLanguage != "" {
				lang = vs.TTSLanguage
			}
			instruct = strings.TrimSpace(vs.TTSInstruct)
		}
		if instruct == "" && dialogMode {
			instruct = "Warm, natural, expressive conversational spoken dialogue."
		}
		return VoiceProfile{Engine: "qwen3", Speaker: speaker, Language: lang, Instruct: instruct, Speed: 1.0, PlaybackRate: 1.0}
	default:
		speaker := "Aria"
		lang := "en-US"
		speed := 1.4
		if vs != nil {
			if vs.MagpieVoice != "" {
				speaker = vs.MagpieVoice
			}
			if vs.MagpieLanguage != "" {
				lang = vs.MagpieLanguage
			}
			if vs.MagpieSpeed >= 0.5 && vs.MagpieSpeed <= 2.0 {
				speed = vs.MagpieSpeed
			}
		}
		return VoiceProfile{Engine: "magpie", Speaker: speaker, Language: lang, Speed: speed, PlaybackRate: speed}
	}
}

// BuildTTSPayload formats the /api/voice/tts JSON request body for a VoiceProfile.
func BuildTTSPayload(text string, p VoiceProfile) map[string]any {
	payload := map[string]any{
		"text":    text,
		"engine":  p.Engine,
		"speaker": p.Speaker,
	}
	switch p.Engine {
	case "magpie":
		payload["language"] = p.Language
		payload["speed"] = p.Speed
	case "kokoro":
		payload["speed"] = p.Speed
	default:
		payload["language"] = p.Language
		payload["instruct"] = p.Instruct
	}
	return payload
}

func ClampVolume(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return SpeechNormalVolume
	}
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func EaseOutVolume(start, target, t float64) float64 {
	if t <= 0 {
		return ClampVolume(start)
	}
	if t >= 1 {
		return ClampVolume(target)
	}
	eased := 1 - (1-t)*(1-t)
	return ClampVolume(start + (target-start)*eased)
}

func ExtractSpeakableSentences(fullText string, startIndex int, flush bool) (sentences []string, nextCursor int) {
	cursor := startIndex
	if cursor < 0 {
		cursor = 0
	}
	if cursor > len(fullText) {
		return nil, len(fullText)
	}
	// Compute fence parity once up to startIndex and toggle incrementally (O(delta) instead of O(N^2)).
	insideFence := strings.Count(fullText[:cursor], "```")%2 == 1
	for cursor < len(fullText) {
		if insideFence {
			closeIdx := strings.Index(fullText[cursor:], "```")
			if closeIdx < 0 {
				break
			}
			cursor += closeIdx + 3
			insideFence = false
			continue
		}
		relFence := strings.Index(fullText[cursor:], "```")
		if relFence == 0 {
			cursor += 3
			insideFence = true
			continue
		}
		segEnd := len(fullText)
		if relFence > 0 {
			segEnd = cursor + relFence
		}
		slice := fullText[cursor:segEnd]
		if loc := sentenceEndRe.FindStringIndex(slice); loc != nil {
			endOffset := loc[1]
			chunk := strings.TrimSpace(slice[:endOffset])
			cursor += endOffset
			if len(chunk) >= 2 {
				sentences = append(sentences, chunk)
			}
			continue
		}
		if relFence > 0 {
			chunk := strings.TrimSpace(slice)
			cursor = segEnd
			if len(chunk) >= 2 {
				sentences = append(sentences, chunk)
			}
			continue
		}
		if flush {
			chunk := strings.TrimSpace(slice)
			cursor = segEnd
			if len(chunk) >= 1 {
				sentences = append(sentences, chunk)
			}
		}
		break
	}
	return sentences, cursor
}

// DecodeFloat32LE converts little-endian IEEE-754 float32 bytes (e.g. from a bulk
// Uint8Array copy of Web Audio's Float32Array) into float32 samples, reusing dst when possible.
func DecodeFloat32LE(raw []byte, dst []float32) []float32 {
	n := len(raw) / 4
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	for i := 0; i < n; i++ {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
	}
	return dst
}

func EncodeFloat32ToPCM16(samples []float32) []byte {
	return EncodeFloat32ToPCM16Into(samples, nil)
}

func EncodeFloat32ToPCM16Into(samples []float32, dst []byte) []byte {
	need := len(samples) * 2
	if cap(dst) < need {
		dst = make([]byte, need)
	} else {
		dst = dst[:need]
	}
	for i, s := range samples {
		v := float64(s)
		if v < -1 {
			v = -1
		} else if v > 1 {
			v = 1
		}
		var q int16
		if v < 0 {
			q = int16(math.Round(v * 32768))
		} else {
			q = int16(math.Round(v * 32767))
		}
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(q))
	}
	return dst
}

type WakeGateEvent struct {
	Type  string // "gate_open" | "audio" | "silence"
	Audio []byte
	RMS   float64
}

type WakeGate struct {
	step            float64
	phase           float64
	frame           [WakeFrameSamples]int16
	frameUsed       int
	prerollRing     [WakeMaxPrerollFrames][WakeFrameSamples]int16
	prerollHead     int
	prerollLen      int
	RMSThreshold    float64
	Paused          bool
	gateOpen        bool
	activeFramesRem int
}

func NewWakeGate(inputSampleRate float64) *WakeGate {
	if inputSampleRate <= 0 {
		inputSampleRate = WakeTargetSampleRate
	}
	return &WakeGate{
		step:         inputSampleRate / float64(WakeTargetSampleRate),
		RMSThreshold: WakeRMSIdle,
	}
}

func (g *WakeGate) SetPaused(paused bool) {
	g.Paused = paused
	if paused {
		g.gateOpen = false
		g.activeFramesRem = 0
		g.prerollHead = 0
		g.prerollLen = 0
	}
}

func (g *WakeGate) Process(samples []float32) []WakeGateEvent {
	if g.Paused || len(samples) == 0 {
		return nil
	}
	var events []WakeGateEvent
	n := float64(len(samples))
	for g.phase < n {
		i0 := int(math.Floor(g.phase))
		i1 := i0 + 1
		if i1 >= len(samples) {
			i1 = len(samples) - 1
		}
		frac := g.phase - float64(i0)
		val := float64(samples[i0]) + (float64(samples[i1])-float64(samples[i0]))*frac
		if val < -1 {
			val = -1
		} else if val > 1 {
			val = 1
		}
		if val < 0 {
			g.frame[g.frameUsed] = int16(math.Round(val * 32768))
		} else {
			g.frame[g.frameUsed] = int16(math.Round(val * 32767))
		}
		g.frameUsed++
		if g.frameUsed == WakeFrameSamples {
			g.frameUsed = 0
			events = append(events, g.handleFrame()...)
		}
		g.phase += g.step
	}
	g.phase -= n
	return events
}

func encodeInt16Frame(frame []int16) []byte {
	buf := make([]byte, len(frame)*2)
	for i, v := range frame {
		binary.LittleEndian.PutUint16(buf[i*2:], uint16(v))
	}
	return buf
}

func (g *WakeGate) handleFrame() []WakeGateEvent {
	var sumSq float64
	for i := 0; i < WakeFrameSamples; i++ {
		f := float64(g.frame[i]) / 32768.0
		sumSq += f * f
	}
	rms := math.Sqrt(sumSq / float64(WakeFrameSamples))

	if rms >= g.RMSThreshold {
		var events []WakeGateEvent
		if !g.gateOpen {
			g.gateOpen = true
			events = make([]WakeGateEvent, 0, g.prerollLen+2)
			events = append(events, WakeGateEvent{Type: "gate_open", RMS: rms})
			for k := 0; k < g.prerollLen; k++ {
				slot := (g.prerollHead + k) % WakeMaxPrerollFrames
				events = append(events, WakeGateEvent{Type: "audio", Audio: encodeInt16Frame(g.prerollRing[slot][:])})
			}
			g.prerollHead = 0
			g.prerollLen = 0
		} else {
			events = make([]WakeGateEvent, 0, 1)
		}
		g.activeFramesRem = WakeHangoverFrames
		events = append(events, WakeGateEvent{Type: "audio", Audio: encodeInt16Frame(g.frame[:])})
		return events
	}
	if g.gateOpen {
		events := make([]WakeGateEvent, 0, 2)
		events = append(events, WakeGateEvent{Type: "audio", Audio: encodeInt16Frame(g.frame[:])})
		g.activeFramesRem--
		if g.activeFramesRem <= 0 {
			g.gateOpen = false
			events = append(events, WakeGateEvent{Type: "silence"})
		}
		return events
	}
	// Idle path: zero-allocation fixed ring-buffer overwrite (0 heap allocs/sec while listening).
	if g.prerollLen < WakeMaxPrerollFrames {
		slot := (g.prerollHead + g.prerollLen) % WakeMaxPrerollFrames
		g.prerollRing[slot] = g.frame
		g.prerollLen++
	} else {
		g.prerollRing[g.prerollHead] = g.frame
		g.prerollHead = (g.prerollHead + 1) % WakeMaxPrerollFrames
	}
	return nil
}
