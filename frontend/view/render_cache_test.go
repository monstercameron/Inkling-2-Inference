package view

import (
	"errors"
	"strconv"
	"strings"
	"testing"

	"github.com/monstercameron/GoWebComponents/v8/ui"

	"inkling-studio/internal/domain"
)

func TestPresetCardsShareRequestsAndRetry(t *testing.T) {
	var cache onceCache
	var complete func(string, error)
	fetches := 0
	fetch := func(_ string, done func(string, error)) { fetches++; complete = done }
	failures, received := 0, 0
	notify := func(html string, err error) {
		if err != nil {
			failures++
			return
		}
		if html != "preset" {
			t.Fatalf("wrong cached content %q", html)
		}
		received++
	}
	cache.load("card", fetch, notify)
	cache.load("card", fetch, notify)
	if fetches != 1 {
		t.Fatalf("%d requests for overlapping cards", fetches)
	}
	complete("", errors.New("offline"))
	cache.load("card", fetch, notify)
	cache.load("card", fetch, notify)
	complete("preset", nil)
	cache.load("card", fetch, notify)
	if fetches != 2 || failures != 2 || received != 3 {
		t.Fatalf("fetches=%d failures=%d successes=%d", fetches, failures, received)
	}
}

func TestBuildingAppletKeepsLastLinesIncludingEmptyLines(t *testing.T) {
	lines := make([]string, buildTailLines+5)
	for i := range lines {
		lines[i] = strconv.Itoa(i)
	}
	for _, raw := range []string{"", "a\n\nb\n", strings.Join(lines, "\n") + "\n"} {
		all := strings.Split(raw, "\n")
		tail := all[max(0, len(all)-buildTailLines):]
		var expected strings.Builder
		for _, line := range tail {
			expected.WriteString(`<span class="build-line">` + line + "</span>")
		}
		out := renderIn(t, "en", func() ui.Node {
			return ui.CreateElement(AppletBuilding, appletProps{Raw: raw})
		})
		if strings.Count(out, `class="build-line"`) != len(tail) || !strings.Contains(out, expected.String()) {
			t.Errorf("rendered applet tail differs for %q", raw)
		}
	}
}

func TestTurnLayoutInvalidatesOnReorderAndResize(t *testing.T) {
	layout := turnLayout{heights: map[string]float64{}}
	turns := []domain.RenderTurn{{Anchor: domain.ChatMessage{ID: "a"}}, {Anchor: domain.ChatMessage{ID: "b"}}}
	layout.syncIDs(turns)
	layout.updateHeights(map[string]float64{"a": 100, "b": 200})
	first := layout.currentGeometry()
	layout.updateHeights(map[string]float64{"b": 200})
	layout.syncIDs(turns)
	if layout.currentGeometry() != first {
		t.Fatal("unchanged geometry rebuilt")
	}
	turns[0], turns[1] = turns[1], turns[0]
	layout.syncIDs(turns)
	if g := layout.currentGeometry(); layout.index["b"] != 0 || g.Offset(1) != 200 || g.Offset(2) != 300 {
		t.Fatal("stale geometry after reorder")
	}
	layout.updateHeights(map[string]float64{"a": 300})
	if g := layout.currentGeometry(); g.Offset(1) != 200 || g.Offset(2) != 500 {
		t.Fatal("stale geometry after resize")
	}
	turns = append(turns, domain.RenderTurn{Anchor: domain.ChatMessage{ID: "c"}})
	layout.syncIDs(turns)
	if g := layout.currentGeometry(); layout.index["c"] != 2 || g.Offset(3) != 750 {
		t.Fatal("appended row missing from geometry")
	}
	layout.syncIDs(turns[:1])
	if _, stale := layout.index["a"]; stale || len(layout.ids) != 1 {
		t.Fatal("removed rows retained in index")
	}
}
