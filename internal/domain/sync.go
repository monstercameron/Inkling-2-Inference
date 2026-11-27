package domain

import (
	"bytes"
	"encoding/json"
	"sort"
)

// ThreadSyncRequest is sent on initial mount and reconnect to reconcile
// client-local threads and tombstones with the Studio backend.
type ThreadSyncRequest struct {
	Threads    []Thread `json:"threads"`
	DeletedIDs []string `json:"deleted_ids,omitempty"`
	SinceRev   int64    `json:"since_rev,omitempty"`
}

// ThreadSyncResponse is returned by GET /api/threads and POST /api/threads/sync.
type ThreadSyncResponse struct {
	Rev        int64    `json:"rev"`
	Changed    bool     `json:"changed"`
	Threads    []Thread `json:"threads,omitempty"`
	DeletedIDs []string `json:"deleted_ids,omitempty"`
}

// ThreadUpsertResponse is returned by PUT /api/threads/{id}.
type ThreadUpsertResponse struct {
	OK      bool    `json:"ok"`
	Rev     int64   `json:"rev"`
	Changed bool    `json:"changed"`
	Thread  *Thread `json:"thread,omitempty"`
}

// ThreadDeleteResponse is returned by DELETE /api/threads/{id}.
type ThreadDeleteResponse struct {
	OK        bool   `json:"ok"`
	Rev       int64  `json:"rev"`
	Changed   bool   `json:"changed"`
	DeletedID string `json:"deleted_id"`
}

// NonEmptyThreads returns only threads that contain at least one message
// (empty starter/draft tabs remain client-local until the user sends a prompt).
func NonEmptyThreads(threads []Thread) []Thread {
	out := make([]Thread, 0, len(threads))
	for _, t := range threads {
		if len(t.Messages) > 0 {
			out = append(out, t)
		}
	}
	return out
}

// pickNewerThread resolves a conflict between a local and remote copy of the
// same thread ID using Last-Write-Wins on UpdatedAt, tie-breaking by message
// count and finally preferring remote for cross-device convergence.
func pickNewerThread(local, remote Thread) Thread {
	if local.UpdatedAt > remote.UpdatedAt {
		return local
	}
	if remote.UpdatedAt > local.UpdatedAt {
		return remote
	}
	if len(local.Messages) > len(remote.Messages) {
		return local
	}
	return remote
}

// MergeSyncedThreads reconciles client-local threads with a snapshot from the
// Studio backend without clobbering active streaming turns.
//
// Rules:
//   - Threads in runningIDs are always kept verbatim from local so an
//     in-progress generation is never overwritten mid-stream.
//   - Threads in deletedIDs are removed unless currently running.
//   - Shared non-running thread IDs merge via pickNewerThread.
//   - Local empty draft threads (len(Messages) == 0) are preserved when
//     keepEmptyDrafts is true (desktop) and omitted when false (mobile).
//   - Result is ordered newest UpdatedAt first (with local empty drafts kept at
//     the top if they were newer).
func MergeSyncedThreads(
	local []Thread,
	remote []Thread,
	deletedIDs []string,
	runningIDs map[string]bool,
	keepEmptyDrafts bool,
) []Thread {
	deleted := make(map[string]bool, len(deletedIDs))
	for _, id := range deletedIDs {
		if id != "" {
			deleted[id] = true
		}
	}

	merged := make(map[string]Thread, len(local)+len(remote))
	var emptyDrafts []Thread

	for _, t := range local {
		if t.ID == "" {
			continue
		}
		if len(t.Messages) == 0 {
			if keepEmptyDrafts {
				emptyDrafts = append(emptyDrafts, t)
			}
			continue
		}
		if runningIDs[t.ID] {
			merged[t.ID] = t
			continue
		}
		if deleted[t.ID] {
			continue
		}
		merged[t.ID] = t
	}

	for _, rt := range remote {
		if rt.ID == "" || len(rt.Messages) == 0 {
			continue
		}
		if runningIDs[rt.ID] {
			continue
		}
		if existing, ok := merged[rt.ID]; ok {
			merged[rt.ID] = pickNewerThread(existing, rt)
		} else {
			merged[rt.ID] = rt
		}
	}

	out := make([]Thread, 0, len(merged)+len(emptyDrafts))
	for _, t := range merged {
		out = append(out, t)
	}
	for _, d := range emptyDrafts {
		if _, exists := merged[d.ID]; !exists {
			out = append(out, d)
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		if out[i].UpdatedAt != out[j].UpdatedAt {
			return out[i].UpdatedAt > out[j].UpdatedAt
		}
		if out[i].CreatedAt != out[j].CreatedAt {
			return out[i].CreatedAt > out[j].CreatedAt
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// ThreadsEqual compares two thread slices by canonical JSON representation so
// no-op sync polls do not trigger unnecessary UI re-renders or storage writes.
func ThreadsEqual(a, b []Thread) bool {
	if len(a) != len(b) {
		return false
	}
	// These differences survive JSON encoding, including for legacy data.
	// Most changed snapshots can be rejected before encoding attachments and
	// message bodies. Keep canonical JSON as the authority for equal headers.
	for i := range a {
		x, y := &a[i], &b[i]
		if x.UpdatedAt != y.UpdatedAt || x.CreatedAt != y.CreatedAt || len(x.Messages) != len(y.Messages) ||
			x.Archived != y.Archived || x.TitleCustom != y.TitleCustom || x.TitleRefined != y.TitleRefined {
			return false
		}
	}
	ra, errA := json.Marshal(a)
	if errA != nil {
		return false
	}
	rb, errB := json.Marshal(b)
	return errB == nil && bytes.Equal(ra, rb)
}
