package domain

import (
	"math"
	"strings"
	"testing"
)

func TestParseInlineBlocksDangerousLinkSchemes(t *testing.T) {
	cases := []string{
		"[click](javascript:alert(1))",
		"[xss](data:text/html,<script>alert(1)</script>)",
		"[vbs](vbscript:msgbox(1))",
		"[relative](/etc/passwd)",
		"[empty]()",
		"[unclosed](https://example.com",
		"**unclosed bold and `unclosed code and ~~unclosed strike",
	}
	for _, input := range cases {
		spans := ParseInline(input)
		for _, s := range spans {
			if s.Kind == InlineLink {
				t.Errorf("input %q produced disallowed InlineLink: %+v", input, s)
			}
		}
	}
}

func TestBuildAppletSrcDocNegativeAndInjectionInputs(t *testing.T) {
	// Malformed or non-object config JSON must safely fall back to {}.
	for _, badCfg := range []string{"", "{broken json", "[1, 2, 3]", `"just a string"`} {
		doc := BuildAppletSrcDocWithConfig("<div>hi</div>", "applet", badCfg)
		if !strings.Contains(doc, "window.__INKLING_CONFIG__ = {};") {
			t.Errorf("bad config %q did not fall back to {}: %s", badCfg, doc)
		}
	}

	// Closing </script> tag inside config JSON must be escaped (\u003c or <\/) so it cannot break out of <script>.
	injected := BuildAppletSrcDocWithConfig("<div>hi</div>", "applet", `{"label":"</script><script>alert(1)</script>"}`)
	if strings.Contains(injected, `{"label":"</script>`) || strings.Contains(injected, "<script>alert(1)</script>") {
		t.Fatalf("unescaped </script> leaked into applet config: %s", injected)
	}
	if !strings.Contains(injected, `\u003c/script\u003e`) && !strings.Contains(injected, `<\/script>`) {
		t.Fatalf("expected escaped script closing tag in applet config: %s", injected)
	}

	// Malformed chart JSON and XSS payload fall back to HTML-escaped <pre>.
	badChart := BuildAppletSrcDoc(`{"bad": <script>alert(1)</script>}`, "chart")
	if strings.Contains(badChart, "<pre>{\"bad\": <script>") || !strings.Contains(badChart, "&lt;script&gt;") {
		t.Fatalf("expected HTML-escaped <pre> fallback for malformed chart: %s", badChart)
	}
	emptyChart := BuildAppletSrcDoc(`{"type":"bar","data":{"datasets":[]}}`, "chart")
	if !strings.Contains(emptyChart, "<pre>") {
		t.Fatalf("expected <pre> fallback for empty chart datasets: %s", emptyChart)
	}

	// Malformed applet-preset JSON produces safe block without panicking.
	blocks := ParseMarkdown("```applet-preset\n{not valid json\n```")
	if len(blocks) != 1 || blocks[0].Kind != BlockAppletPreset || blocks[0].PresetName != "" {
		t.Fatalf("unexpected malformed preset block: %+v", blocks)
	}
}

func TestReminderManagerNegativePaths(t *testing.T) {
	rm := NewReminderManager(nil)

	// Schedule rejects empty content and invalid/non-positive delays.
	if _, err := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", DelaySeconds: 10}); err == nil {
		t.Fatal("expected error when both title and message are empty")
	}
	for _, badDelay := range []float64{0, -5, math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "Check", DelaySeconds: badDelay}); err == nil {
			t.Errorf("expected error for invalid DelaySeconds=%v", badDelay)
		}
	}

	// Update / Cancel fail when no reminders exist.
	if _, err := rm.Update(UpdateReminderRequest{ThreadID: "t1"}); err == nil {
		t.Fatal("expected Update error on empty thread")
	}
	if _, err := rm.Update(UpdateReminderRequest{ID: "rem_missing", ThreadID: "t1"}); err == nil {
		t.Fatal("expected Update error on unknown reminder ID")
	}
	if _, err := rm.Cancel("", "t1", false); err == nil {
		t.Fatal("expected Cancel error on empty thread")
	}
	if _, err := rm.Cancel("rem_missing", "t1", false); err == nil {
		t.Fatal("expected Cancel error on unknown reminder ID")
	}
	if n := rm.CancelThread(""); n != 0 {
		t.Fatalf("expected CancelThread(\"\") == 0, got %d", n)
	}

	// Ambiguous thread (2 pending reminders) without ID must fail Update and Cancel.
	r1, err := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "One", DelaySeconds: 60})
	if err != nil {
		t.Fatalf("schedule r1: %v", err)
	}
	r2, err := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "Two", DelaySeconds: 120})
	if err != nil {
		t.Fatalf("schedule r2: %v", err)
	}
	defer rm.CancelThread("t1")

	if _, err := rm.Update(UpdateReminderRequest{ThreadID: "t1"}); err == nil || !strings.Contains(err.Error(), "multiple") {
		t.Fatalf("expected ambiguity error on Update without ID, got %v", err)
	}
	if _, err := rm.Cancel("", "t1", false); err == nil || !strings.Contains(err.Error(), "multiple") {
		t.Fatalf("expected ambiguity error on Cancel without ID, got %v", err)
	}

	// Update rejects invalid DelaySeconds and non-finite AdjustSeconds.
	badZero := 0.0
	badNaN := math.NaN()
	badInf := math.Inf(1)
	if _, err := rm.Update(UpdateReminderRequest{ID: r1.ID, DelaySeconds: &badZero}); err == nil {
		t.Fatal("expected error for DelaySeconds=0 on Update")
	}
	if _, err := rm.Update(UpdateReminderRequest{ID: r1.ID, DelaySeconds: &badNaN}); err == nil {
		t.Fatal("expected error for DelaySeconds=NaN on Update")
	}
	if _, err := rm.Update(UpdateReminderRequest{ID: r2.ID, AdjustSeconds: &badInf}); err == nil {
		t.Fatal("expected error for AdjustSeconds=+Inf on Update")
	}
}

func TestStorageAndImagePlanNegativeInputs(t *testing.T) {
	// Zero/negative dimensions and animated GIFs must not trigger re-encoding.
	for _, p := range []ImagePlan{
		PlanImage(0, 100, 1000, "image/jpeg"),
		PlanImage(100, -5, 1000, "image/png"),
		PlanImage(4000, 4000, 9_000_000, "image/gif"),
	} {
		if p.Reencode {
			t.Errorf("expected Reencode=false, got %+v", p)
		}
	}

	// Blank or extension-only filenames fall back safely to photo.jpg.
	for _, raw := range []string{"", "   ", ".png"} {
		if got := ReencodedName(raw); got != "photo.jpg" {
			t.Errorf("ReencodedName(%q) = %q, want photo.jpg", raw, got)
		}
	}

	// CompactThreadsForStorage strips images without mutating caller's in-memory slices.
	img := "data:image/jpeg;base64," + strings.Repeat("A", 200)
	threads := []Thread{
		{ID: "t_new", Messages: []ChatMessage{{ID: "m2", Role: "user", Content: "keep text", Images: []string{img}}}},
		{ID: "t_old", Messages: []ChatMessage{{ID: "m1", Role: "user", Content: "old text", Images: []string{img}}}},
	}
	raw, omitted := CompactThreadsForStorage(threads, 10)
	if omitted != 2 {
		t.Fatalf("expected both images omitted under tiny budget, got %d", omitted)
	}
	if strings.Contains(raw, "base64") || !strings.Contains(raw, "keep text") || !strings.Contains(raw, "old text") {
		t.Fatalf("expected text preserved and images stripped: %s", raw)
	}
	if len(threads[0].Messages[0].Images) != 1 || len(threads[1].Messages[0].Images) != 1 {
		t.Fatal("CompactThreadsForStorage mutated caller's in-memory thread images")
	}
}

func TestChatAndVoiceNegativeEdgeCases(t *testing.T) {
	// MergeAttachments enforces MaxImageAttachments while keeping data files.
	existing := make([]Attachment, MaxImageAttachments)
	for i := range existing {
		existing[i] = Attachment{ID: "img", Kind: "image"}
	}
	merged, dropped := MergeAttachments(existing, []Attachment{
		{ID: "extra1", Kind: "image"},
		{ID: "extra2", Kind: "image"},
		{ID: "doc1", Kind: "data", Name: "notes.txt"},
	})
	if dropped != 2 || len(merged) != MaxImageAttachments+1 {
		t.Fatalf("expected 2 dropped images and 1 kept data attachment, got dropped=%d len=%d", dropped, len(merged))
	}

	// TrimMessagesForRetry and ForkThreadAt report false on missing target message ID.
	msgs := []ChatMessage{{ID: "m1", Role: "user", Content: "hi"}}
	if got, ok := TrimMessagesForRetry(msgs, "missing"); ok || len(got) != 1 {
		t.Fatalf("expected TrimMessagesForRetry(missing) to return ok=false, got ok=%v len=%d", ok, len(got))
	}
	if _, ok := ForkThreadAt(Thread{ID: "t1", Messages: msgs}, "missing", "t2", 1); ok {
		t.Fatal("expected ForkThreadAt(missing) to return ok=false")
	}

	// SummarizeToolResult flags errors cleanly.
	if ok, summary := SummarizeToolResult("web_search", map[string]any{"error": "rate limited"}); ok || summary != "rate limited" {
		t.Fatalf("expected error summary, got ok=%v summary=%q", ok, summary)
	}

	// ExtractSpeakableSentences handles negative cursor, past-end cursor, and unclosed fence.
	if sents, cur := ExtractSpeakableSentences("Hello world. ", -10, false); len(sents) != 1 || cur != len("Hello world. ") {
		t.Fatalf("negative cursor failed: sents=%v cur=%d", sents, cur)
	}
	if sents, cur := ExtractSpeakableSentences("short", 999, true); len(sents) != 0 || cur != 5 {
		t.Fatalf("past-end cursor failed: sents=%v cur=%d", sents, cur)
	}
	if sents, _ := ExtractSpeakableSentences("```python\nprint('unclosed.')\n", 0, true); len(sents) != 0 {
		t.Fatalf("unclosed code fence must not be spoken, got %v", sents)
	}

	// WakeGate handles non-positive sample rate and nil/empty inputs cleanly.
	gate := NewWakeGate(0)
	if evs := gate.Process(nil); evs != nil {
		t.Fatalf("expected nil events for nil audio, got %+v", evs)
	}
	if evs := gate.Process([]float32{}); evs != nil {
		t.Fatalf("expected nil events for empty audio, got %+v", evs)
	}
}
