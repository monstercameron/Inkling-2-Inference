package domain

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	MinReminderDelaySeconds = 1.0
	MaxReminderDelaySeconds = 86400.0
)

// ScheduledReminder represents a pending timed reminder tied to a conversation thread.
type ScheduledReminder struct {
	ID               string    `json:"id"`
	ThreadID         string    `json:"thread_id"`
	Title            string    `json:"title"`
	Message          string    `json:"message"`
	Context          string    `json:"context,omitempty"`
	Sound            bool      `json:"sound"`
	ScheduledAt      time.Time `json:"-"`
	FireAt           time.Time `json:"-"`
	ScheduledAtISO   string    `json:"scheduled_at_iso"`
	FireAtISO        string    `json:"fire_at_iso"`
	DelaySeconds     float64   `json:"delay_seconds"`
	RemainingSeconds float64   `json:"remaining_seconds,omitempty"`
}

// ScheduleReminderRequest describes a new reminder to schedule.
type ScheduleReminderRequest struct {
	ThreadID     string
	Title        string
	Message      string
	Context      string
	DelaySeconds float64
	Sound        bool
}

// UpdateReminderRequest describes in-place modifications to a pending reminder.
type UpdateReminderRequest struct {
	ID            string
	ThreadID      string
	AdjustSeconds *float64
	DelaySeconds  *float64
	Title         *string
	Message       *string
	Context       *string
	Sound         *bool
}

type reminderTimer interface {
	Stop() bool
}

type reminderEntry struct {
	rem   ScheduledReminder
	gen   uint64
	timer reminderTimer
}

// ReminderManager tracks pending per-thread reminders with thread-safe scheduling,
// updates (push back / pull closer / edit context), and cancellation.
type ReminderManager struct {
	mu        sync.Mutex
	seq       uint64
	entries   map[string]*reminderEntry
	onFire    func(ScheduledReminder, time.Time)
	now       func() time.Time
	afterFunc func(time.Duration, func()) reminderTimer
}

// NewReminderManager constructs a ReminderManager backed by the wall clock and time.AfterFunc.
func NewReminderManager(onFire func(ScheduledReminder, time.Time)) *ReminderManager {
	return &ReminderManager{
		entries: map[string]*reminderEntry{},
		onFire:  onFire,
		now:     time.Now,
		afterFunc: func(d time.Duration, fn func()) reminderTimer {
			return time.AfterFunc(d, fn)
		},
	}
}

func clampReminderDelay(sec float64) float64 {
	if math.IsNaN(sec) || math.IsInf(sec, 0) || sec < MinReminderDelaySeconds {
		return MinReminderDelaySeconds
	}
	if sec > MaxReminderDelaySeconds {
		return MaxReminderDelaySeconds
	}
	return sec
}

// Schedule registers and arms a timed reminder bound to req.ThreadID.
func (rm *ReminderManager) Schedule(req ScheduleReminderRequest) (ScheduledReminder, error) {
	title := strings.TrimSpace(req.Title)
	msg := strings.TrimSpace(req.Message)
	if title == "" && msg == "" {
		return ScheduledReminder{}, fmt.Errorf("reminder requires a title or message")
	}
	if title == "" {
		title = "Reminder"
	}
	if msg == "" {
		msg = title
	}
	if math.IsNaN(req.DelaySeconds) || math.IsInf(req.DelaySeconds, 0) || req.DelaySeconds <= 0 {
		return ScheduledReminder{}, fmt.Errorf("delay_seconds must be greater than 0")
	}
	delaySec := clampReminderDelay(req.DelaySeconds)

	rm.mu.Lock()
	rm.seq++
	id := fmt.Sprintf("rem_%d", rm.seq)
	gen := rm.seq
	now := rm.now()
	fireAt := now.Add(time.Duration(delaySec * float64(time.Second)))
	rem := ScheduledReminder{
		ID:               id,
		ThreadID:         req.ThreadID,
		Title:            title,
		Message:          msg,
		Context:          strings.TrimSpace(req.Context),
		Sound:            req.Sound,
		ScheduledAt:      now,
		FireAt:           fireAt,
		ScheduledAtISO:   now.Format(time.RFC3339),
		FireAtISO:        fireAt.Format(time.RFC3339),
		DelaySeconds:     math.Round(delaySec*100) / 100,
		RemainingSeconds: math.Round(delaySec*100) / 100,
	}
	entry := &reminderEntry{rem: rem, gen: gen}
	entry.timer = rm.afterFunc(fireAt.Sub(now), func() { rm.fire(id, gen) })
	rm.entries[id] = entry
	rm.mu.Unlock()
	return rem, nil
}

func (rm *ReminderManager) fire(id string, expectedGen uint64) {
	rm.mu.Lock()
	entry, ok := rm.entries[id]
	if !ok || entry.gen != expectedGen {
		rm.mu.Unlock()
		return
	}
	rem := entry.rem
	firedAt := rm.now()
	delete(rm.entries, id)
	cb := rm.onFire
	rm.mu.Unlock()

	if cb != nil {
		cb(rem, firedAt)
	}
}

// List returns pending reminders sorted by soonest fire time.
func (rm *ReminderManager) List(threadID string, includeAll bool) []ScheduledReminder {
	rm.mu.Lock()
	defer rm.mu.Unlock()
	now := rm.now()
	out := make([]ScheduledReminder, 0, len(rm.entries))
	for _, entry := range rm.entries {
		if !includeAll && threadID != "" && entry.rem.ThreadID != threadID {
			continue
		}
		snap := entry.rem
		remSec := snap.FireAt.Sub(now).Seconds()
		if remSec < 0 {
			remSec = 0
		}
		snap.RemainingSeconds = math.Round(remSec*100) / 100
		out = append(out, snap)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].FireAt.Equal(out[j].FireAt) {
			return out[i].ID < out[j].ID
		}
		return out[i].FireAt.Before(out[j].FireAt)
	})
	return out
}

func (rm *ReminderManager) resolveTargetLocked(id, threadID string) (*reminderEntry, error) {
	cleanID := strings.TrimSpace(id)
	if cleanID != "" {
		entry, ok := rm.entries[cleanID]
		if !ok {
			return nil, fmt.Errorf("pending reminder %q not found", cleanID)
		}
		return entry, nil
	}
	var matches []*reminderEntry
	for _, entry := range rm.entries {
		if threadID == "" || entry.rem.ThreadID == threadID {
			matches = append(matches, entry)
		}
	}
	if len(matches) == 0 {
		return nil, fmt.Errorf("no pending reminders found in this thread")
	}
	if len(matches) > 1 {
		ids := make([]string, 0, len(matches))
		for _, m := range matches {
			ids = append(ids, m.rem.ID)
		}
		sort.Strings(ids)
		return nil, fmt.Errorf("multiple pending reminders exist (%s); specify id", strings.Join(ids, ", "))
	}
	return matches[0], nil
}

// Update adjusts timing and/or metadata of a pending reminder in place.
func (rm *ReminderManager) Update(req UpdateReminderRequest) (ScheduledReminder, error) {
	rm.mu.Lock()
	defer rm.mu.Unlock()

	entry, err := rm.resolveTargetLocked(req.ID, req.ThreadID)
	if err != nil {
		return ScheduledReminder{}, err
	}

	now := rm.now()
	reschedule := false
	newDelaySec := entry.rem.FireAt.Sub(now).Seconds()

	if req.DelaySeconds != nil {
		if math.IsNaN(*req.DelaySeconds) || math.IsInf(*req.DelaySeconds, 0) || *req.DelaySeconds <= 0 {
			return ScheduledReminder{}, fmt.Errorf("delay_seconds must be greater than 0")
		}
		newDelaySec = clampReminderDelay(*req.DelaySeconds)
		reschedule = true
	} else if req.AdjustSeconds != nil {
		if math.IsNaN(*req.AdjustSeconds) || math.IsInf(*req.AdjustSeconds, 0) {
			return ScheduledReminder{}, fmt.Errorf("adjust_seconds must be a finite number")
		}
		newDelaySec = clampReminderDelay(newDelaySec + *req.AdjustSeconds)
		reschedule = true
	}

	if req.Title != nil {
		if t := strings.TrimSpace(*req.Title); t != "" {
			entry.rem.Title = t
		}
	}
	if req.Message != nil {
		if m := strings.TrimSpace(*req.Message); m != "" {
			entry.rem.Message = m
		}
	}
	if req.Context != nil {
		entry.rem.Context = strings.TrimSpace(*req.Context)
	}
	if req.Sound != nil {
		entry.rem.Sound = *req.Sound
	}

	if reschedule {
		if entry.timer != nil {
			entry.timer.Stop()
		}
		rm.seq++
		entry.gen = rm.seq
		fireAt := now.Add(time.Duration(newDelaySec * float64(time.Second)))
		entry.rem.FireAt = fireAt
		entry.rem.FireAtISO = fireAt.Format(time.RFC3339)
		entry.rem.DelaySeconds = math.Round(fireAt.Sub(entry.rem.ScheduledAt).Seconds()*100) / 100
		id := entry.rem.ID
		gen := entry.gen
		entry.timer = rm.afterFunc(fireAt.Sub(now), func() { rm.fire(id, gen) })
	}

	snap := entry.rem
	remSec := snap.FireAt.Sub(now).Seconds()
	if remSec < 0 {
		remSec = 0
	}
	snap.RemainingSeconds = math.Round(remSec*100) / 100
	return snap, nil
}

// Cancel stops and removes either one reminder (by id or sole pending reminder in thread)
// or all pending reminders in threadID when all is true.
func (rm *ReminderManager) Cancel(id, threadID string, all bool) ([]ScheduledReminder, error) {
	rm.mu.Lock()
	defer rm.mu.Unlock()

	if all {
		var cancelled []ScheduledReminder
		for key, entry := range rm.entries {
			if threadID != "" && entry.rem.ThreadID != threadID {
				continue
			}
			if entry.timer != nil {
				entry.timer.Stop()
			}
			cancelled = append(cancelled, entry.rem)
			delete(rm.entries, key)
		}
		sort.Slice(cancelled, func(i, j int) bool { return cancelled[i].ID < cancelled[j].ID })
		return cancelled, nil
	}

	entry, err := rm.resolveTargetLocked(id, threadID)
	if err != nil {
		return nil, err
	}
	if entry.timer != nil {
		entry.timer.Stop()
	}
	snap := entry.rem
	delete(rm.entries, entry.rem.ID)
	return []ScheduledReminder{snap}, nil
}

// CancelThread stops and removes all pending reminders bound to threadID.
func (rm *ReminderManager) CancelThread(threadID string) int {
	if threadID == "" {
		return 0
	}
	cancelled, _ := rm.Cancel("", threadID, true)
	return len(cancelled)
}

// FormatReminderDuration formats seconds as a concise human-readable duration (e.g. "45s", "5m", "1h 15m").
func FormatReminderDuration(seconds float64) string {
	total := int(math.Round(seconds))
	if total < 1 {
		total = 1
	}
	if total < 60 {
		return fmt.Sprintf("%ds", total)
	}
	h := total / 3600
	m := (total % 3600) / 60
	s := total % 60
	switch {
	case h > 0 && m > 0:
		return fmt.Sprintf("%dh %dm", h, m)
	case h > 0:
		return fmt.Sprintf("%dh", h)
	case s > 0:
		return fmt.Sprintf("%dm %ds", m, s)
	default:
		return fmt.Sprintf("%dm", m)
	}
}

// BuildReminderMessage creates the user-role contextual reminder prompt injected into
// the originating thread when a scheduled reminder fires.
func BuildReminderMessage(msgID string, rem ScheduledReminder, firedAt time.Time) ChatMessage {
	title := strings.TrimSpace(rem.Title)
	body := strings.TrimSpace(rem.Message)
	ctx := strings.TrimSpace(rem.Context)
	if title == "" {
		title = "Reminder"
	}
	if body == "" {
		body = title
	}
	var content strings.Builder
	content.WriteString("Reminder: ")
	content.WriteString(title)
	if !strings.EqualFold(title, body) {
		content.WriteString(" — ")
		content.WriteString(body)
	}
	if ctx != "" {
		content.WriteString("\nContext: ")
		content.WriteString(ctx)
	}
	delaySec := rem.DelaySeconds
	if !rem.ScheduledAt.IsZero() && !firedAt.IsZero() {
		if elapsed := firedAt.Sub(rem.ScheduledAt).Seconds(); elapsed > 0 {
			delaySec = math.Round(elapsed*100) / 100
		}
	}
	return ChatMessage{
		ID:      msgID,
		Role:    "user",
		Content: content.String(),
		Reminder: &ReminderMeta{
			ID:           rem.ID,
			Title:        title,
			Message:      body,
			Context:      ctx,
			ScheduledAt:  rem.ScheduledAtISO,
			FiredAt:      firedAt.Format(time.RFC3339),
			DelaySeconds: delaySec,
		},
	}
}

// FormatReminderPromptForModel returns the enriched prompt text sent to the LLM when a
// scheduled reminder fires in a thread, instructing the agent to act contextually.
func FormatReminderPromptForModel(m ChatMessage) string {
	if m.Reminder == nil {
		return m.Content
	}
	r := m.Reminder
	var b strings.Builder
	b.WriteString("[Scheduled Reminder Fired]\n")
	if r.ID != "" {
		b.WriteString("Reminder ID: " + r.ID + "\n")
	}
	if r.Title != "" {
		b.WriteString("Title: " + r.Title + "\n")
	}
	if r.Message != "" {
		b.WriteString("Message: " + r.Message + "\n")
	}
	if strings.TrimSpace(r.Context) != "" {
		b.WriteString("Context: " + strings.TrimSpace(r.Context) + "\n")
	}
	if r.ScheduledAt != "" {
		b.WriteString("Scheduled at: " + r.ScheduledAt + "\n")
	}
	if r.FiredAt != "" {
		b.WriteString("Fired at: " + r.FiredAt + "\n")
	}
	if r.DelaySeconds > 0 {
		b.WriteString("Elapsed: " + FormatReminderDuration(r.DelaySeconds) + "\n")
	}
	b.WriteString("\nThis scheduled reminder just fired in the conversation where it was created. Read the thread history above before responding:\n")
	b.WriteString("- Deliver the reminder naturally and add any helpful context from the conversation.\n")
	b.WriteString("- Check whether the user already completed, cancelled, or superseded it in later messages; if so, acknowledge that rather than nagging.\n")
	b.WriteString("- Reflect any updates, increases, decreases, or adjusted targets/intervals discussed since it was scheduled.\n")
	b.WriteString("- You may proactively offer or call notify_schedule, notify_update, notify_cancel, or memory_save if pushing back, adjusting, chaining a follow-up, or marking a reminder completed fits the context.")
	return b.String()
}
