package domain

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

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
	sys := BuildSystemMessages("You are Inkling.", "Prefers Go.", ComposerOptions{DialogMode: true}, true, true, false, BrowserState{})
	if len(sys) < 4 {
		t.Fatalf("expected system messages for persona, memory, search, fs, dialog; got %d", len(sys))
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
