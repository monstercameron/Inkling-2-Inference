package domain

import (
	"strconv"
	"strings"
	"testing"
)

// These fixtures exercise the data paths shared by both GWC clients.
func BenchmarkChatAlgorithms(b *testing.B) {
	b.Run("group-400-turns", func(b *testing.B) {
		messages := make([]ChatMessage, 400)
		for i := range messages {
			messages[i] = ChatMessage{ID: strconv.Itoa(i), Role: "user", Content: "Question"}
			if i%2 != 0 {
				messages[i].Role = "assistant"
				messages[i].Reasoning = " Some reasoning "
				messages[i].Content = "Answer"
			}
		}
		for b.Loop() {
			GroupMessagesForRender(messages)
		}
	})
	b.Run("markdown-fence", func(b *testing.B) {
		reply := "Here is the code.\n\n```go\n" + strings.Repeat("fmt.Println(42)\n", 1000) + "```"
		for b.Loop() {
			ParseMarkdown(reply)
		}
	})
	b.Run("markdown-table", func(b *testing.B) {
		reply := "| A | B | C |\n|---|---|---|\n" + strings.Repeat("| 42 | sample | example |\n", 250)
		for b.Loop() {
			ParseMarkdown(reply)
		}
	})
	b.Run("inline-unclosed-links", func(b *testing.B) {
		reply := strings.Repeat("[item ", 4000)
		for b.Loop() {
			ParseInline(reply)
		}
	})
	b.Run("mobile-preview", func(b *testing.B) {
		reply := strings.Repeat("The answer uses  Café and 東京.\n", 500)
		for b.Loop() {
			PreviewText(reply, 110)
		}
	})
	b.Run("scroll-10000-turns", func(b *testing.B) {
		pitches := make([]float64, 10000)
		for i := range pitches {
			pitches[i] = float64(60 + (i*97)%280)
		}
		geometry := IndexTurnPitches(pitches)
		row := 0
		for b.Loop() {
			row = (row + 17) % len(pitches)
			geometry.Window(geometry.Offset(row)+23, 900, 1350)
		}
	})
	b.Run("sync-updated-thread", func(b *testing.B) {
		t := Thread{ID: "chat", UpdatedAt: 1, Messages: make([]ChatMessage, 400)}
		for i := range t.Messages {
			t.Messages[i] = ChatMessage{ID: strconv.Itoa(i), Content: strings.Repeat("reply ", 40)}
		}
		a, changed := []Thread{t}, []Thread{t}
		changed[0].UpdatedAt++
		for b.Loop() {
			ThreadsEqual(a, changed)
		}
	})
}
