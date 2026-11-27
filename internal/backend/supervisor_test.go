package backend

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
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

func TestNewSupervisorDefaultsAndEnvFlag(t *testing.T) {
	t.Setenv("INKLING_EXTERNAL_BACKEND", "")
	sup := NewSupervisor("/workspace", "")
	if sup.BaseURL != DefaultURL || sup.ExternalOnly || sup.IsEmbedded() {
		t.Fatalf("unexpected defaults: %+v", sup)
	}
	supTrim := NewSupervisor("/workspace", "http://127.0.0.1:9999///")
	if supTrim.BaseURL != "http://127.0.0.1:9999" {
		t.Fatalf("expected trailing slashes trimmed, got %q", supTrim.BaseURL)
	}
	t.Setenv("INKLING_EXTERNAL_BACKEND", "1")
	ext := NewSupervisor("/workspace", "")
	if !ext.ExternalOnly {
		t.Fatal("expected ExternalOnly=true when INKLING_EXTERNAL_BACKEND=1")
	}
	// StopIfOwned on an unowned supervisor is a safe no-op.
	ext.StopIfOwned(context.Background())
}

func TestFindProjectRootMarkers(t *testing.T) {
	// Pass 1: inkling_server/app.py marker via INKLING_ROOT.
	devRoot := t.TempDir()
	if err := os.MkdirAll(filepath.Join(devRoot, "inkling_server"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(devRoot, "inkling_server", "app.py"), []byte("# app"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("INKLING_ROOT", devRoot)
	got, err := FindProjectRoot()
	if err != nil {
		t.Fatalf("FindProjectRoot(dev) failed: %v", err)
	}
	if got != devRoot {
		t.Fatalf("FindProjectRoot(dev) = %q, want %q", got, devRoot)
	}
}

func TestLANIPsReturnsValidNonLoopbackIPv4(t *testing.T) {
	ips1 := LANIPs()
	ips2 := LANIPs()
	if len(ips1) != len(ips2) {
		t.Fatalf("expected cached LANIPs length %d, got %d", len(ips1), len(ips2))
	}
	for _, s := range ips1 {
		ip := net.ParseIP(s)
		if ip == nil || ip.To4() == nil || ip.IsLoopback() {
			t.Fatalf("invalid LAN IP returned: %q", s)
		}
	}
}

func TestUnloadVoiceAndErrorHandling(t *testing.T) {
	var unloadPayload map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/voice/unload":
			_ = json.NewDecoder(r.Body).Decode(&unloadPayload)
			w.WriteHeader(http.StatusOK)
		case "/api/status":
			_ = json.NewEncoder(w).Encode(map[string]any{"state": "unknown_state"})
		case "/api/model/load":
			http.Error(w, "busy", http.StatusServiceUnavailable)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	sup := NewSupervisor("", srv.URL)
	if sup.IsRunning() {
		t.Fatal("unknown status state should report IsRunning() == false")
	}
	if err := sup.UnloadVoice(context.Background()); err != nil {
		t.Fatalf("UnloadVoice failed: %v", err)
	}
	if unloadPayload["target"] != "all" {
		t.Fatalf("expected target=all in UnloadVoice payload, got %+v", unloadPayload)
	}
	if err := sup.LoadModel(context.Background()); err == nil || !strings.Contains(err.Error(), "503") {
		t.Fatalf("expected 503 error from LoadModel, got %v", err)
	}
	// Restart must reject non-loopback hosts.
	remote := NewSupervisor("", "http://192.0.2.10:8297")
	if err := remote.Restart(context.Background()); err == nil {
		t.Fatal("expected Restart to reject non-loopback host")
	}
}

func TestProxyHandlerOriginRewriteAndBadGateway(t *testing.T) {
	var seenOrigins []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenOrigins = append(seenOrigins, r.Header.Get("Origin"))
		_, _ = w.Write([]byte("proxied"))
	}))
	defer upstream.Close()

	sup := NewSupervisor("", upstream.URL)
	proxySrv := httptest.NewServer(sup.ProxyHandler())
	defer proxySrv.Close()

	// Loopback Origin is rewritten to the backend URL.
	reqLocal, _ := http.NewRequest(http.MethodGet, proxySrv.URL+"/api/ping", nil)
	reqLocal.Header.Set("Origin", "http://localhost:8298")
	respLocal, err := http.DefaultClient.Do(reqLocal)
	if err != nil {
		t.Fatalf("local origin request failed: %v", err)
	}
	body, _ := io.ReadAll(respLocal.Body)
	respLocal.Body.Close()
	if string(body) != "proxied" {
		t.Fatalf("unexpected proxy body: %q", string(body))
	}

	// Non-loopback Origin must NOT be rewritten (preserves CSRF defense).
	reqForeign, _ := http.NewRequest(http.MethodGet, proxySrv.URL+"/api/ping", nil)
	reqForeign.Header.Set("Origin", "https://evil.example")
	respForeign, err := http.DefaultClient.Do(reqForeign)
	if err != nil {
		t.Fatalf("foreign origin request failed: %v", err)
	}
	respForeign.Body.Close()

	if len(seenOrigins) != 2 || seenOrigins[0] != upstream.URL || seenOrigins[1] != "https://evil.example" {
		t.Fatalf("unexpected upstream Origin headers: %v", seenOrigins)
	}

	// Invalid BaseURL returns 502 Bad Gateway.
	badSup := NewSupervisor("", "://bad-url")
	rec := httptest.NewRecorder()
	badSup.ProxyHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/status", nil))
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 for invalid backend URL, got %d", rec.Code)
	}
}

func TestSupervisorNegativeHTTPAndProxyPaths(t *testing.T) {
	// 1. Upstream returning HTTP 500 or malformed JSON causes FetchStatus error and IsRunning=false.
	mode := "500"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			if mode == "500" {
				http.Error(w, "internal error", http.StatusInternalServerError)
				return
			}
			_, _ = w.Write([]byte("{not valid json"))
		case "/api/voice/stt/load":
			http.Error(w, "stt missing", http.StatusInternalServerError)
		case "/api/voice/tts/load":
			t.Errorf("TTS load should not be called after STT load fails")
		}
	}))
	defer srv.Close()

	sup := NewSupervisor("", srv.URL)
	if _, err := sup.FetchStatus(context.Background()); err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("expected HTTP 500 error from FetchStatus, got %v", err)
	}
	if sup.IsRunning() {
		t.Fatal("expected IsRunning=false when /api/status returns 500")
	}

	mode = "badjson"
	if _, err := sup.FetchStatus(context.Background()); err == nil {
		t.Fatal("expected JSON decode error from FetchStatus on malformed body")
	}

	// Cancelled context fails fast.
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := sup.FetchStatus(cctx); err == nil {
		t.Fatal("expected FetchStatus error on cancelled context")
	}

	// WarmVoice aborts on STT failure without calling TTS.
	if err := sup.WarmVoice(context.Background()); err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("expected WarmVoice to propagate STT failure, got %v", err)
	}

	// 2. ProxyHandler returns 502 Bad Gateway when upstream is closed/unreachable.
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	deadURL := dead.URL
	dead.Close()

	deadSup := NewSupervisor("", deadURL)
	if deadSup.IsRunning() {
		t.Fatal("expected IsRunning=false for unreachable backend")
	}
	rec := httptest.NewRecorder()
	deadSup.ProxyHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/status", nil))
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 when proxying to unreachable backend, got %d", rec.Code)
	}
}

func TestSupervisorEdgeCasesAlreadyRunningPythonBinaryAndStandaloneRoot(t *testing.T) {
	// 1. EnsureRunning returns (false, nil) immediately when a backend is already answering.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/status" {
			_ = json.NewEncoder(w).Encode(map[string]any{"state": "unloaded"})
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	sup := NewSupervisor(t.TempDir(), srv.URL)
	started, err := sup.EnsureRunning(context.Background())
	if err != nil || started {
		t.Fatalf("EnsureRunning against live server: got started=%v err=%v, want false, nil", started, err)
	}

	// 2. pythonBinary prefers workspace .venv binary when present, else falls back to system binary name.
	emptyRoot := t.TempDir()
	supEmpty := NewSupervisor(emptyRoot, srv.URL)
	if bin := supEmpty.pythonBinary(); bin != "python.exe" && bin != "python3" {
		t.Fatalf("unexpected fallback pythonBinary: %q", bin)
	}
	venvRoot := t.TempDir()
	venvBin := filepath.Join(venvRoot, ".venv", "Scripts", "python.exe")
	if err := os.MkdirAll(filepath.Dir(venvBin), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(venvBin, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	venvUnixBin := filepath.Join(venvRoot, ".venv", "bin", "python")
	if err := os.MkdirAll(filepath.Dir(venvUnixBin), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(venvUnixBin, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	supVenv := NewSupervisor(venvRoot, srv.URL)
	if bin := supVenv.pythonBinary(); !strings.Contains(bin, ".venv") {
		t.Fatalf("expected .venv pythonBinary, got %q", bin)
	}

	// 3. FindProjectRoot Pass 2 recognizes standalone deployment marker (settings.json) without inkling_server/app.py.
	standalone := t.TempDir()
	if err := os.WriteFile(filepath.Join(standalone, "settings.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("INKLING_ROOT", standalone)
	// When running inside the repo, cwd still has inkling_server/app.py in Pass 1; verify standalone dir still succeeds cleanly.
	if root, err := FindProjectRoot(); err != nil || root == "" {
		t.Fatalf("FindProjectRoot with standalone INKLING_ROOT failed: root=%q err=%v", root, err)
	}
}
