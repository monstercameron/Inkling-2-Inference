package domain

import (
	"strings"
	"testing"
	"time"
)

type fakeTimer struct {
	fn      func()
	stopped bool
	delay   time.Duration
}

func (f *fakeTimer) Stop() bool {
	wasActive := !f.stopped
	f.stopped = true
	return wasActive
}

func (f *fakeTimer) trigger() {
	if !f.stopped && f.fn != nil {
		f.fn()
	}
}

func newTestReminderManager(start time.Time, onFire func(ScheduledReminder, time.Time)) (*ReminderManager, *time.Time, *[]*fakeTimer) {
	now := start
	var timers []*fakeTimer
	rm := NewReminderManager(onFire)
	rm.now = func() time.Time { return now }
	rm.afterFunc = func(d time.Duration, fn func()) reminderTimer {
		ft := &fakeTimer{fn: fn, delay: d}
		timers = append(timers, ft)
		return ft
	}
	return rm, &now, &timers
}

func floatPtr(v float64) *float64 { return &v }
func strPtr(v string) *string     { return &v }

func TestReminderManagerScheduleUpdateCancelAndFire(t *testing.T) {
	start := time.Date(2026, 11, 27, 9, 30, 0, 0, time.UTC)
	var fired []ScheduledReminder
	var firedTimes []time.Time
	rm, now, timers := newTestReminderManager(start, func(r ScheduledReminder, at time.Time) {
		fired = append(fired, r)
		firedTimes = append(firedTimes, at)
	})

	// Schedule a reminder bound to thread-1
	rem, err := rm.Schedule(ScheduleReminderRequest{
		ThreadID:     "thread-1",
		Title:        "Water break",
		Message:      "Drink a glass of water",
		Context:      "Target: 2 glasses so far",
		DelaySeconds: 120,
		Sound:        true,
	})
	if err != nil {
		t.Fatalf("schedule failed: %v", err)
	}
	if rem.ID == "" || rem.ThreadID != "thread-1" || rem.DelaySeconds != 120 {
		t.Fatalf("unexpected reminder: %+v", rem)
	}

	// List filters by thread
	if got := rm.List("thread-2", false); len(got) != 0 {
		t.Fatalf("expected 0 reminders in thread-2, got %d", len(got))
	}
	if got := rm.List("thread-1", false); len(got) != 1 || got[0].ID != rem.ID {
		t.Fatalf("expected 1 reminder in thread-1, got %+v", got)
	}

	// Advance 30s and push back by +60s while updating context (increase)
	*now = now.Add(30 * time.Second)
	updated, err := rm.Update(UpdateReminderRequest{
		ThreadID:      "thread-1", // resolves sole pending reminder automatically
		AdjustSeconds: floatPtr(60),
		Context:       strPtr("Target increased to 3 glasses"),
	})
	if err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if updated.RemainingSeconds != 150 || updated.Context != "Target increased to 3 glasses" {
		t.Fatalf("unexpected updated reminder: %+v", updated)
	}

	// Old timer firing must be ignored even if triggered manually
	(*timers)[0].fn()
	if len(fired) != 0 {
		t.Fatalf("stale timer should not fire after update, got %+v", fired)
	}

	// Pull closer (decrease by 100s -> 50s remaining)
	updated2, err := rm.Update(UpdateReminderRequest{
		ID:            rem.ID,
		ThreadID:      "thread-1",
		AdjustSeconds: floatPtr(-100),
	})
	if err != nil {
		t.Fatalf("decrease update failed: %v", err)
	}
	if updated2.RemainingSeconds != 50 {
		t.Fatalf("expected 50s remaining after -100s adjust, got %v", updated2.RemainingSeconds)
	}

	// Fire the latest timer
	*now = now.Add(50 * time.Second)
	(*timers)[len(*timers)-1].trigger()
	if len(fired) != 1 || fired[0].ID != rem.ID || fired[0].Context != "Target increased to 3 glasses" {
		t.Fatalf("unexpected fired reminder: %+v", fired)
	}
	if len(rm.List("thread-1", true)) != 0 {
		t.Fatal("fired reminder should be removed from pending list")
	}

	// Verify BuildReminderMessage + BuildOpenAIMessage formatting
	msg := BuildReminderMessage("remmsg_1", fired[0], firedTimes[0])
	if msg.Role != "user" || msg.Reminder == nil || msg.Reminder.Title != "Water break" {
		t.Fatalf("unexpected reminder message: %+v", msg)
	}
	if CountUserTurns(Thread{Messages: []ChatMessage{msg}}) != 0 {
		t.Fatal("reminder message should not inflate human user turn count")
	}
	openAI := BuildOpenAIMessage(msg, false)
	prompt, _ := openAI["content"].(string)
	for _, want := range []string{
		"[Scheduled Reminder Fired]",
		"Title: Water break",
		"Message: Drink a glass of water",
		"Context: Target increased to 3 glasses",
		"already completed",
		"increases, decreases",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("expected model reminder prompt to contain %q, got:\n%s", want, prompt)
		}
	}
}

func TestReminderManagerCancelSingleAllAndThreadDelete(t *testing.T) {
	start := time.Date(2026, 11, 27, 9, 30, 0, 0, time.UTC)
	var fired []ScheduledReminder
	rm, _, timers := newTestReminderManager(start, func(r ScheduledReminder, _ time.Time) {
		fired = append(fired, r)
	})

	r1, _ := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "A", Message: "A", DelaySeconds: 60})
	r2, _ := rm.Schedule(ScheduleReminderRequest{ThreadID: "t1", Title: "B", Message: "B", DelaySeconds: 120})
	_, _ = rm.Schedule(ScheduleReminderRequest{ThreadID: "t2", Title: "C", Message: "C", DelaySeconds: 180})

	// Ambiguous cancel without ID when 2 exist in t1
	if _, err := rm.Cancel("", "t1", false); err == nil {
		t.Fatal("expected error when cancelling without id across multiple reminders")
	}
	// Cancel r1 by id
	cancelled, err := rm.Cancel(r1.ID, "t1", false)
	if err != nil || len(cancelled) != 1 || cancelled[0].ID != r1.ID {
		t.Fatalf("unexpected single cancel: %+v err=%v", cancelled, err)
	}
	// Now r2 is the sole reminder in t1 -> cancels without ID
	cancelled2, err := rm.Cancel("", "t1", false)
	if err != nil || len(cancelled2) != 1 || cancelled2[0].ID != r2.ID {
		t.Fatalf("unexpected sole cancel: %+v err=%v", cancelled2, err)
	}
	// CancelThread clears t2
	if n := rm.CancelThread("t2"); n != 1 {
		t.Fatalf("expected CancelThread to cancel 1 reminder, got %d", n)
	}
	// Triggering all stopped timers must fire nothing
	for _, ft := range *timers {
		ft.trigger()
	}
	if len(fired) != 0 {
		t.Fatalf("expected 0 fired reminders after cancel, got %+v", fired)
	}
}

func TestRefinedReminderSkillAndToolSummaries(t *testing.T) {
	skills := BuildSkills(ComposerOptions{}, false, false, true, true, true, true, true, true, false)
	byName := map[string]SkillSpec{}
	for _, s := range skills {
		byName[s.Name] = s
	}
	found, ok := byName["notifications_and_timers"]
	if !ok {
		t.Fatal("expected notifications_and_timers skill")
	}
	for _, kw := range []string{"notify_schedule", "notify_list", "notify_update", "notify_cancel", "already completed", "increases or decreases", "push"} {
		if !strings.Contains(strings.ToLower(found.Instructions), strings.ToLower(kw)) {
			t.Fatalf("expected skill instructions to mention %q, got: %s", kw, found.Instructions)
		}
	}

	// Verify 3-way split across memory (preference notes), journal (personal notes), and notepad (generic notes)
	memSkill, ok := byName["user_memory_and_preferences"]
	if !ok || !strings.Contains(strings.ToLower(memSkill.Instructions), "preference notes") {
		t.Fatalf("expected preference notes guidance in memory skill, got: %+v", memSkill)
	}
	jrnSkill, ok := byName["personal_journal"]
	if !ok || !strings.Contains(strings.ToLower(jrnSkill.Instructions), "personal notes") || !strings.Contains(jrnSkill.Instructions, "journal_save") {
		t.Fatalf("expected personal notes guidance in journal skill, got: %+v", jrnSkill)
	}
	npSkill, ok := byName["generic_notepad"]
	if !ok || !strings.Contains(strings.ToLower(npSkill.Instructions), "generic notes") || !strings.Contains(npSkill.Instructions, "notepad_save") {
		t.Fatalf("expected generic notes guidance in notepad skill, got: %+v", npSkill)
	}
	statsSkill, ok := byName["user_prompt_trends"]
	if !ok || !strings.Contains(statsSkill.Instructions, "stats_trends") || !strings.Contains(statsSkill.Instructions, "```chart") || !strings.Contains(statsSkill.Instructions, "```applet") {
		t.Fatalf("expected trend visualization examples in stats skill, got: %+v", statsSkill)
	}
	mathSkill, ok := byName["code_math_and_algorithms"]
	if !ok || !strings.Contains(mathSkill.Instructions, "math_calc") || !strings.Contains(mathSkill.Instructions, "math_equation") || !strings.Contains(mathSkill.Instructions, "math_python") {
		t.Fatalf("expected code math skill with all 3 tools, got: %+v", mathSkill)
	}

	if ok, s := SummarizeToolResult("notify_schedule", map[string]any{"delay_seconds": 90.0}); !ok || s != "In 1m 30s" {
		t.Fatalf("unexpected notify_schedule summary: ok=%v s=%q", ok, s)
	}
	if ok, s := SummarizeToolResult("notify_update", map[string]any{"remaining_seconds": 300.0}); !ok || s != "Updated · 5m" {
		t.Fatalf("unexpected notify_update summary: ok=%v s=%q", ok, s)
	}
	if ok, s := SummarizeToolResult("notify_cancel", map[string]any{"cancelled_count": 1}); !ok || s != "Cancelled reminder" {
		t.Fatalf("unexpected notify_cancel summary: ok=%v s=%q", ok, s)
	}
	if ok, s := SummarizeToolResult("journal_save", map[string]any{"ok": true}); !ok || s != "Saved journal entry" {
		t.Fatalf("unexpected journal_save summary: ok=%v s=%q", ok, s)
	}
	if ok, s := SummarizeToolResult("notepad_list", map[string]any{"count": 3.0}); !ok || s != "3 notes" {
		t.Fatalf("unexpected notepad_list summary: ok=%v s=%q", ok, s)
	}
}
