package domain

import (
	"strings"
	"testing"
)

func TestCompactThreadsForStorageKeepsSmallDataIntact(t *testing.T) {
	threads := []Thread{{ID: "a", Messages: []ChatMessage{{ID: "m", Role: "user", Content: "hi", Images: []string{"data:x"}}}}}
	raw, omitted := CompactThreadsForStorage(threads, 1<<20)
	if omitted != 0 || !strings.Contains(raw, "data:x") {
		t.Fatalf("unexpected compaction: omitted=%d", omitted)
	}
}

func TestCompactThreadsForStorageDropsOldestImagesFirst(t *testing.T) {
	big := "data:image/png;base64," + strings.Repeat("A", 4000)
	threads := []Thread{
		{ID: "new", Messages: []ChatMessage{{ID: "n1", Role: "user", Content: "newest", Images: []string{big}}}},
		{ID: "old", Messages: []ChatMessage{{ID: "o1", Role: "user", Content: "oldest", Images: []string{big}}}},
	}
	raw, omitted := CompactThreadsForStorage(threads, 6000)
	if omitted != 1 {
		t.Fatalf("expected one image dropped, got %d", omitted)
	}
	if !strings.Contains(raw, "newest") || !strings.Contains(raw, "oldest") {
		t.Fatal("conversation text must be preserved")
	}
	restored := UnmarshalThreads(raw)
	if len(restored[0].Messages[0].Images) != 1 || len(restored[1].Messages[0].Images) != 0 {
		t.Fatal("expected the oldest thread's image to be dropped first")
	}
	if len(threads[1].Messages[0].Images) != 1 {
		t.Fatal("input threads must not be mutated")
	}
}
