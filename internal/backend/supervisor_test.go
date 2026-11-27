package backend

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestSupervisorStatusAndControlCalls(t *testing.T) {
	loaded := false
	voiceWarmed := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			state := "unloaded"
			if loaded {
				state = "loaded"
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"state": state,
				"voice": map[string]any{
					"stt": map[string]any{"available": true, "state": "loaded"},
					"tts": map[string]any{"available": true, "engine": "magpie", "state": "loaded"},
				},
				"search": map[string]any{"available": true, "provider": "duckduckgo"},
			})
		case "/api/model/load":
			if r.Header.Get("Origin") == "" {
				http.Error(w, "missing origin", http.StatusForbidden)
				return
			}
			loaded = true
			_ = json.NewEncoder(w).Encode(map[string]any{"state": "loaded"})
		case "/api/model/unload":
			loaded = false
			_ = json.NewEncoder(w).Encode(map[string]any{"state": "unloaded"})
		case "/api/voice/stt/load", "/api/voice/tts/load":
			voiceWarmed = true
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	sup := NewSupervisor("", srv.URL)
	if !sup.IsRunning() {
		t.Fatalf("expected IsRunning() to be true")
	}
	ctx := context.Background()
	st, err := sup.FetchStatus(ctx)
	if err != nil {
		t.Fatalf("FetchStatus failed: %v", err)
	}
	if st.State != "unloaded" || st.Search.Provider != "duckduckgo" || st.Voice.TTS.Engine != "magpie" {
		t.Fatalf("unexpected status snapshot: %+v", st)
	}
	if err := sup.LoadModel(ctx); err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}
	st, _ = sup.FetchStatus(ctx)
	if st.State != "loaded" {
		t.Fatalf("expected loaded state after LoadModel, got %q", st.State)
	}
	if err := sup.WarmVoice(ctx); err != nil || !voiceWarmed {
		t.Fatalf("WarmVoice failed: %v", err)
	}
	if err := sup.UnloadModel(ctx); err != nil {
		t.Fatalf("UnloadModel failed: %v", err)
	}
}

func TestProxyHandlerFlushesSSEImmediately(t *testing.T) {
	releaseSecond := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Errorf("upstream ResponseWriter does not implement http.Flusher")
			return
		}
		_, _ = w.Write([]byte("data: first\n\n"))
		flusher.Flush()
		<-releaseSecond
		_, _ = w.Write([]byte("data: second\n\n"))
		flusher.Flush()
	}))
	defer upstream.Close()
	defer close(releaseSecond)

	sup := NewSupervisor("", upstream.URL)
	proxySrv := httptest.NewServer(sup.ProxyHandler())
	defer proxySrv.Close()

	start := time.Now()
	resp, err := http.Get(proxySrv.URL + "/v1/chat/completions")
	if err != nil {
		t.Fatalf("GET through proxy failed: %v", err)
	}
	defer resp.Body.Close()

	line, err := bufio.NewReader(resp.Body).ReadString('\n')
	if err != nil {
		t.Fatalf("read first SSE line failed: %v", err)
	}
	elapsed := time.Since(start)
	if line != "data: first\n" {
		t.Fatalf("unexpected first SSE line: %q", line)
	}
	if elapsed > 25*time.Millisecond {
		t.Fatalf("expected immediate SSE flush (<25ms), took %v", elapsed)
	}
}
