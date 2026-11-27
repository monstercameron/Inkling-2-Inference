package backend

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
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
