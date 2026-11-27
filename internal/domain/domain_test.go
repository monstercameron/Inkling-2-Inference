package domain

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func TestStreamingMarkdownBoundaries(t *testing.T) {
	src := "one\r\ntwo\r\n\r\n```go\r\ncode\r\n\r\n"
	b := ParseMarkdown(src)
	if len(b) != 2 || b[0].Raw != "one\ntwo" || b[1].Raw != "code\n\n" || !b[1].Open {
		t.Fatalf("incorrect source ranges: %#v", b)
	}
	spans := ParseInline("[bad [**bold**](x) and [ok]( https://example.org )")
	if len(spans) != 4 || spans[1].Kind != InlineBold || spans[3].Href != "https://example.org" {
		t.Fatalf("delimiters skipped inline markup: %#v", spans)
	}
}

func TestPreviewRuneBoundaries(t *testing.T) {
	for _, tc := range []struct {
		text string
		max  int
		want string
	}{
		{" 東京\n café ", 2, "東京…"},
		{" 東京\n café ", 3, "東京…"},
		{" 東京\n café ", 4, "東京 c…"},
		{" 東京\n café ", 7, "東京 café"},
		{"x\xff", 2, "x\xff"},
		{"x\xffy", 2, "x�…"},
	} {
		if got := PreviewText(tc.text, tc.max); got != tc.want {
			t.Errorf("PreviewText(%q, %d) = %q, want %q", tc.text, tc.max, got, tc.want)
		}
	}
}

func TestMarkdownParsesHeadingsTablesCodeAndApplets(t *testing.T) {
	src := "# Hello\n\nSome **bold** and `code` with [link](https://example.com).\n\n| Name | Score |\n| --- | --- |\n| Go | 10 |\n| Py | 9 |\n\n```go\nfmt.Println(\"hi\")\n```\n\n```chart\n{\"type\":\"bar\",\"title\":\"Demo\",\"data\":{\"labels\":[\"A\",\"B\"],\"datasets\":[{\"label\":\"V\",\"data\":[3,7]}]}}\n```"
	blocks := ParseMarkdown(src)
	if len(blocks) != 5 {
		t.Fatalf("expected 5 blocks, got %d", len(blocks))
	}
	if blocks[0].Kind != BlockHeading || blocks[0].Level != 1 {
		t.Fatalf("expected H1, got %+v", blocks[0])
	}
	if blocks[2].Kind != BlockTable || len(blocks[2].Headers) != 2 || len(blocks[2].Rows) != 2 {
		t.Fatalf("expected 2x2 table, got %+v", blocks[2])
	}
	doc := BuildAppletSrcDoc(blocks[4].Raw, blocks[4].Lang)
	if !strings.Contains(doc, "<svg") || !strings.Contains(doc, "Demo") {
		t.Fatalf("expected SVG chart document, got %s", doc)
	}
}

func TestVoiceBargeInDecisionsAndSentenceSplit(t *testing.T) {
	text := "Hello there! ```python\nprint('skip me.')\n``` Next sentence. Trailing"
	sents, cursor := ExtractSpeakableSentences(text, 0, false)
	if len(sents) != 2 || sents[0] != "Hello there!" || sents[1] != "Next sentence." {
		t.Fatalf("unexpected sentences: %+v", sents)
	}
	rest, _ := ExtractSpeakableSentences(text, cursor, true)
	if len(rest) != 1 || rest[0] != "Trailing" {
		t.Fatalf("unexpected flushed remainder: %+v", rest)
	}

	if ResolveBargeInDecision("") != BargeInResumeAudio || ResolveBargeInDecision("never mind") != BargeInResumeAudio || ResolveBargeInDecision("keep going") != BargeInResumeAudio {
		t.Fatal("expected disengage/empty to resume audio")
	}
	if ResolveBargeInDecision("stop") != BargeInStopOnly || ResolveBargeInDecision("please be quiet.") != BargeInStopOnly {
		t.Fatal("expected stop phrases to return BargeInStopOnly")
	}
	if ResolveBargeInDecision("Actually summarize in 3 bullets") != BargeInInterruptSend {
		t.Fatal("expected real prompt to interrupt and send")
	}

	cue1 := PickFallbackThinkingCue("Calculate $214,205 divided by 12", nil, 0)
	cue2 := PickFallbackThinkingCue("Calculate $214,205 divided by 12", []string{cue1}, 0)
	if cue1 == "" || cue2 == "" || cue1 == cue2 {
		t.Fatalf("expected distinct non-empty fallback thinking cues, got %q and %q", cue1, cue2)
	}
}

func TestChatDomainThreadOperationsAndAttachments(t *testing.T) {
	imgs := make([]Attachment, 12)
	for i := range imgs {
		imgs[i] = Attachment{ID: "i", Kind: "image", Name: "pic.png", DataURL: "data:image/png;base64,AA"}
	}
	merged, dropped := MergeAttachments(nil, imgs)
	if len(merged) != MaxImageAttachments || dropped != 2 {
		t.Fatalf("expected 10 images + 2 dropped, got len=%d dropped=%d", len(merged), dropped)
	}

	th := Thread{
		ID:    "t1",
		Title: "Demo",
		Messages: []ChatMessage{
			{ID: "u1", Role: "user", Content: "Hi"},
			{ID: "a1", Role: "assistant", Content: "Hello!"},
			{ID: "u2", Role: "user", Content: "Second"},
			{ID: "a2", Role: "assistant", Content: "Answer"},
		},
	}
	trimmed, ok := TrimMessagesForRetry(th.Messages, "a1")
	if !ok || len(trimmed) != 1 || trimmed[0].ID != "u1" {
		t.Fatalf("unexpected retry trim: %+v", trimmed)
	}
	forked, ok := ForkThreadAt(th, "a1", "t2", 1234)
	if !ok || len(forked.Messages) != 2 || forked.ID != "t2" {
		t.Fatalf("unexpected fork: %+v", forked)
	}
	sys := BuildSystemMessages("You are Inkling.", "Prefers Go.", ComposerOptions{DialogMode: true}, true, true, false, true, BrowserState{})
	if len(sys) < 5 {
		t.Fatalf("expected system messages for persona, memory, search, fs, math rule, dialog; got %d", len(sys))
	}
	foundMathRule := false
	foundDialogNumbers := false
	for _, m := range sys {
		if c, _ := m["content"].(string); strings.Contains(c, "STRICT MATH RULE") && strings.Contains(c, "math_calc") {
			foundMathRule = true
		}
		if c, _ := m["content"].(string); strings.Contains(c, "SPOKEN DIALOG MODE") && strings.Contains(c, "SPELL OUT ALL NUMBERS") {
			foundDialogNumbers = true
		}
	}
	if !foundMathRule {
		t.Fatalf("expected STRICT MATH RULE in system messages: %+v", sys)
	}
	if !foundDialogNumbers {
		t.Fatalf("expected SPOKEN DIALOG MODE number-spelling rule in system messages: %+v", sys)
	}
	skills := BuildSkills(ComposerOptions{DialogMode: true}, false, false, false, false, false, false, false, false, false)
	if len(skills) == 0 || skills[0].Name != "dialog_enhanced_speech" || !strings.Contains(skills[0].Instructions, "spell out numbers") {
		t.Fatalf("expected dialog_enhanced_speech skill to require spelling out numbers: %+v", skills)
	}

	// Multi-round tool call collapses into ONE assistant render turn bubble
	grouped := GroupMessagesForRender([]ChatMessage{
		{ID: "u1", Role: "user", Content: "Save my todos"},
		{ID: "a1", Role: "assistant", Content: "Saving...", Reasoning: "Step 1", ReasoningMs: 1200, ToolRuns: []ToolRunInfo{{Name: "memory_save", State: "done", Summary: "Saved preference"}}},
		{ID: "t1", Role: "tool", ToolName: "memory_save", Content: `{"ok":true}`},
		{ID: "a2", Role: "assistant", Content: "Saved your todos!", Reasoning: "Step 2", ReasoningMs: 800},
	})
	if len(grouped) != 2 || grouped[1].Role != "assistant" || grouped[1].Content != "Saved your todos!" || len(grouped[1].ToolRuns) != 1 || grouped[1].ReasoningMs != 2000 {
		t.Fatalf("unexpected grouped render turns: %+v", grouped)
	}
}

func TestWakeGatePrerollAndHangover(t *testing.T) {
	g := NewWakeGate(16000)
	quiet := make([]float32, WakeFrameSamples*2)
	if evts := g.Process(quiet); len(evts) != 0 {
		t.Fatalf("expected 0 events on silence, got %d", len(evts))
	}
	loud := make([]float32, WakeFrameSamples)
	for i := range loud {
		loud[i] = float32(0.25 * math.Sin(float64(i)*0.2))
	}
	evts := g.Process(loud)
	if len(evts) != 4 || evts[0].Type != "gate_open" || evts[1].Type != "audio" {
		t.Fatalf("unexpected wake gate open events: %d", len(evts))
	}
	tail := make([]float32, WakeFrameSamples*WakeHangoverFrames)
	tailEvts := g.Process(tail)
	if len(tailEvts) == 0 || tailEvts[len(tailEvts)-1].Type != "silence" {
		t.Fatal("expected trailing silence event after hangover")
	}
}

func TestDecodeFloat32LEAndPCM16Into(t *testing.T) {
	in := []float32{-1.0, -0.5, 0.0, 0.5, 1.0}
	raw := make([]byte, len(in)*4)
	for i, v := range in {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	reused := make([]float32, 0, 8)
	got := DecodeFloat32LE(raw, reused)
	if len(got) != len(in) {
		t.Fatalf("expected %d samples, got %d", len(in), len(got))
	}
	for i := range in {
		if got[i] != in[i] {
			t.Fatalf("sample[%d]: want %v, got %v", i, in[i], got[i])
		}
	}
	pcm := EncodeFloat32ToPCM16Into(got, make([]byte, 0, 16))
	if len(pcm) != len(in)*2 {
		t.Fatalf("expected %d pcm bytes, got %d", len(in)*2, len(pcm))
	}
	if int16(binary.LittleEndian.Uint16(pcm[0:2])) != -32768 || int16(binary.LittleEndian.Uint16(pcm[8:10])) != 32767 {
		t.Fatalf("unexpected PCM16 extremes: %x", pcm)
	}
}

func TestWithTTSMetricsCopies(t *testing.T) {
	orig := &GenerationMetrics{TTFT: 0.5, TPS: 40}
	got := WithTTSMetrics(orig, 1.25, "kokoro")
	if got == orig || orig.TTSRenderSeconds != 0 || orig.TTSEngine != "" {
		t.Fatalf("original mutated: %+v", orig)
	}
	if got.TTFT != 0.5 || got.TPS != 40 || got.TTSRenderSeconds != 1.25 || got.TTSEngine != "kokoro" {
		t.Fatalf("unexpected copy: %+v", got)
	}
	if n := WithTTSMetrics(nil, 2, "magpie"); n.TTSRenderSeconds != 2 || n.TTSEngine != "magpie" {
		t.Fatalf("nil input: %+v", n)
	}
}

func TestPreviewText(t *testing.T) {
	md := "# Studio Showcase\n\nHere is **bold text**, `inline_code`, and [Inkling](https://example.com).\n\n```go\nfmt.Println(1)\n```\n- item one\n| a | b |"
	if got, want := PreviewText(md, 0), "Studio Showcase Here is bold text, inline_code, and Inkling. item one a b"; got != want {
		t.Fatalf("got %q\nwant %q", got, want)
	}
	if got := PreviewText("abcdefghij", 4); got != "abcd…" {
		t.Fatalf("truncate: %q", got)
	}
}

func TestGroupToolRunsAndNames(t *testing.T) {
	err := ToolRunInfo{Name: "applet_preset_source", State: "error", Summary: "Unknown preset"}
	ok := ToolRunInfo{Name: "web_search", State: "done", Summary: "3 results"}
	g := GroupToolRuns([]ToolRunInfo{err, err, ok, err})
	if len(g) != 3 || g[0].Count != 2 || g[1].Count != 1 || g[2].Count != 1 {
		t.Fatalf("groups: %+v", g)
	}
	a := ToolRunInfo{Name: "x", State: "error", Summary: "HTTP 404: not found (request 4246019dfad229cd)"}
	b := ToolRunInfo{Name: "x", State: "error", Summary: "\"HTTP 404: not found\" (request 082d45a3408b70b4)"}
	if g := GroupToolRuns([]ToolRunInfo{a, b}); len(g) != 1 || g[0].Count != 2 {
		t.Fatalf("request ids must not split groups: %+v", g)
	}
	if c := CleanToolSummary(a.Summary); c != "HTTP 404: not found" {
		t.Fatalf("clean: %q", c)
	}
	if HumanizeToolName("applet_preset_source") != "Applet preset source" || HumanizeToolName("") != "" {
		t.Fatal("humanize")
	}
}

func TestOpenFenceFlag(t *testing.T) {
	b := ParseMarkdown("Building it:\n```applet\n<div>hi</div>\n<scr")
	if len(b) != 2 || b[1].Kind != BlockApplet || !b[1].Open || b[1].Raw != "<div>hi</div>\n<scr" {
		t.Fatalf("open applet: %+v", b)
	}
	if done := ParseMarkdown("```applet\n<div/>\n```"); done[0].Open {
		t.Fatal("closed fence reported open")
	}
}
