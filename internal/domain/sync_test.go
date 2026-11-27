package domain

import "testing"

func msg(id, role, text string) ChatMessage {
	return ChatMessage{ID: id, Role: role, Content: text}
}

func TestMergeSyncedThreadsCombinesDesktopAndMobile(t *testing.T) {
	local := []Thread{
		{ID: "draft_1", CreatedAt: 500, UpdatedAt: 500},
		{ID: "t_desk", Title: "Desktop", CreatedAt: 100, UpdatedAt: 200, Messages: []ChatMessage{msg("m1", "user", "hi")}},
		{ID: "t_shared", Title: "Old", CreatedAt: 100, UpdatedAt: 300, Messages: []ChatMessage{msg("m1", "user", "q")}},
	}
	remote := []Thread{
		{ID: "t_mob", Title: "Phone", CreatedAt: 250, UpdatedAt: 400, Messages: []ChatMessage{msg("m2", "user", "on phone")}},
		{ID: "t_shared", Title: "Updated on phone", CreatedAt: 100, UpdatedAt: 350, Messages: []ChatMessage{msg("m1", "user", "q"), msg("m2", "assistant", "a")}},
	}

	got := MergeSyncedThreads(local, remote, nil, nil, true)
	if len(got) != 4 {
		t.Fatalf("expected 4 threads, got %d: %+v", len(got), got)
	}
	if got[0].ID != "draft_1" || got[1].ID != "t_mob" || got[2].ID != "t_shared" || got[3].ID != "t_desk" {
		t.Fatalf("unexpected order: %s, %s, %s, %s", got[0].ID, got[1].ID, got[2].ID, got[3].ID)
	}
	if got[2].Title != "Updated on phone" || len(got[2].Messages) != 2 {
		t.Fatalf("expected newer remote thread to win, got %+v", got[2])
	}

	// Mobile view omits empty drafts.
	gotMob := MergeSyncedThreads(local, remote, nil, nil, false)
	if len(gotMob) != 3 {
		t.Fatalf("mobile merge should drop empty drafts, got %d", len(gotMob))
	}
}

func TestMergeSyncedThreadsRespectsTombstonesAndRunningTurns(t *testing.T) {
	local := []Thread{
		{ID: "t_del", Title: "Deleted remotely", UpdatedAt: 200, Messages: []ChatMessage{msg("m1", "user", "bye")}},
		{ID: "t_live", Title: "Streaming now", UpdatedAt: 100, Messages: []ChatMessage{msg("m1", "user", "go"), msg("m2", "assistant", "partial...")}},
	}
	remote := []Thread{
		{ID: "t_live", Title: "Stale server copy", UpdatedAt: 999, Messages: []ChatMessage{msg("m1", "user", "go")}},
	}
	running := map[string]bool{"t_live": true}

	got := MergeSyncedThreads(local, remote, []string{"t_del", "t_live"}, running, true)
	if len(got) != 1 || got[0].ID != "t_live" {
		t.Fatalf("expected only running thread preserved, got %+v", got)
	}
	if len(got[0].Messages) != 2 || got[0].Messages[1].Content != "partial..." {
		t.Fatalf("running thread was clobbered: %+v", got[0])
	}
}

func TestMergeSyncedThreadsTieBreaksByMessageCount(t *testing.T) {
	local := []Thread{
		{ID: "t1", UpdatedAt: 500, Messages: []ChatMessage{msg("m1", "user", "a"), msg("m2", "assistant", "b")}},
	}
	remote := []Thread{
		{ID: "t1", UpdatedAt: 500, Messages: []ChatMessage{msg("m1", "user", "a")}},
	}
	got := MergeSyncedThreads(local, remote, nil, nil, false)
	if len(got) != 1 || len(got[0].Messages) != 2 {
		t.Fatalf("expected longer local thread to win tie, got %+v", got)
	}
}

func TestThreadsEqual(t *testing.T) {
	a := []Thread{{ID: "t1", Title: "Hello", UpdatedAt: 10, Messages: []ChatMessage{msg("m1", "user", "hi")}}}
	b := []Thread{{ID: "t1", Title: "Hello", UpdatedAt: 10, Messages: []ChatMessage{msg("m1", "user", "hi")}}}
	c := []Thread{{ID: "t1", Title: "Changed", UpdatedAt: 10, Messages: []ChatMessage{msg("m1", "user", "hi")}}}
	if !ThreadsEqual(a, b) {
		t.Fatal("identical thread slices should be equal")
	}
	if ThreadsEqual(a, c) {
		t.Fatal("different thread slices should not be equal")
	}
}

func TestNonEmptyThreads(t *testing.T) {
	in := []Thread{
		{ID: "draft", Title: "New conversation"},
		{ID: "t1", Title: "Active", Messages: []ChatMessage{msg("m1", "user", "hello")}},
		{ID: "draft2", Messages: []ChatMessage{}},
		{ID: "t2", Title: "Second", Messages: []ChatMessage{msg("m2", "user", "world")}},
	}
	got := NonEmptyThreads(in)
	if len(got) != 2 || got[0].ID != "t1" || got[1].ID != "t2" {
		t.Fatalf("unexpected non-empty threads: %+v", got)
	}
}
