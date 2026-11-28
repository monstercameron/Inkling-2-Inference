package remote

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const testCode = "12345678"

type fixture struct {
	gw      *httptest.Server
	backend *httptest.Server
	origins []string // Origin headers seen by the backend
	host    string
}

func newFixture(t *testing.T) *fixture {
	t.Helper()
	f := &fixture{}
	f.backend = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.origins = append(f.origins, r.Header.Get("Origin"))
		if r.Header.Get("Cookie") != "" {
			t.Errorf("session cookie leaked to Studio: %q", r.Header.Get("Cookie"))
		}
		switch r.URL.Path {
		case "/api/status":
			_, _ = io.WriteString(w, `{"state":"loaded"}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fl := w.(http.Flusher)
			for _, tok := range []string{"a", "b"} {
				_, _ = io.WriteString(w, "data: "+tok+"\n\n")
				fl.Flush()
				time.Sleep(30 * time.Millisecond)
			}
		default:
			_, _ = io.WriteString(w, `{"ok":true}`)
		}
	}))
	t.Cleanup(f.backend.Close)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "mobile.wasm"), []byte(strings.Repeat("wasm", 4096)), 0o644); err != nil {
		t.Fatal(err)
	}
	f.gw = httptest.NewUnstartedServer(nil)
	f.host = f.gw.Listener.Addr().String()
	gw, err := New(Config{Auth: NewAuth(testCode, "test-session-key-0123456789abcdef"), BackendURL: f.backend.URL, AssetDir: dir, Version: "test"},
		Site{Host: f.host})
	if err != nil {
		t.Fatal(err)
	}
	f.gw.Config.Handler = gw
	f.gw.Start()
	t.Cleanup(f.gw.Close)
	return f
}

func (f *fixture) do(t *testing.T, method, path, body string, cookie *http.Cookie, hdr map[string]string) *http.Response {
	t.Helper()
	req, _ := http.NewRequest(method, f.gw.URL+path, strings.NewReader(body))
	if method != http.MethodGet {
		req.Header.Set("Origin", "http://"+f.host)
	}
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	if cookie != nil {
		req.AddCookie(cookie)
	}
	res, err := http.DefaultTransport.RoundTrip(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { res.Body.Close() })
	return res
}

func (f *fixture) pair(t *testing.T) *http.Cookie {
	t.Helper()
	res := f.do(t, http.MethodPost, "/gateway/pair", `{"code":"1234 5678"}`, nil, nil)
	if res.StatusCode != http.StatusOK {
		t.Fatalf("pair: %d", res.StatusCode)
	}
	for _, c := range res.Cookies() {
		if c.Name == sessionCookie && c.HttpOnly && c.SameSite == http.SameSiteStrictMode {
			return c
		}
	}
	t.Fatal("no session cookie")
	return nil
}

func health(t *testing.T, res *http.Response) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.NewDecoder(res.Body).Decode(&m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestShellAndInstallAssets(t *testing.T) {
	f := newFixture(t)
	res := f.do(t, http.MethodGet, "/", "", nil, nil)
	body, _ := io.ReadAll(res.Body)
	csp := res.Header.Get("Content-Security-Policy")
	if res.StatusCode != 200 || !strings.Contains(string(body), `/mobile.wasm`) || !strings.Contains(csp, "'wasm-unsafe-eval'") {
		t.Fatalf("shell: %d csp=%q", res.StatusCode, csp)
	}
	if !strings.Contains(string(body), `nonce="`) || !strings.Contains(csp, "'nonce-") {
		t.Fatal("inline loader is not nonce-bound")
	}
	for _, name := range []string{"/manifest.webmanifest", "/icon-192.png", "/icon-512.png"} {
		if r := f.do(t, http.MethodGet, name, "", nil, nil); r.StatusCode != 200 {
			t.Errorf("%s: %d", name, r.StatusCode)
		}
	}
	gz := f.do(t, http.MethodGet, "/mobile.wasm", "", nil, map[string]string{"Accept-Encoding": "gzip"})
	if d := gz.Header.Get("X-Decoded-Length"); d != "16384" {
		t.Fatalf("X-Decoded-Length=%q; the splash needs the decoded size for progress", d)
	}
	if gz.Header.Get("Content-Encoding") != "gzip" || gz.Header.Get("Content-Type") != "application/wasm" {
		t.Fatalf("wasm not compressed: %v", gz.Header)
	}
	zr, err := gzip.NewReader(gz.Body)
	if err != nil {
		t.Fatal(err)
	}
	if raw, _ := io.ReadAll(zr); len(raw) != 4*4096 {
		t.Fatalf("decompressed %d bytes", len(raw))
	}
	if r := f.do(t, http.MethodGet, "/../go.mod", "", nil, nil); r.StatusCode != 404 {
		t.Fatalf("unknown file served: %d", r.StatusCode)
	}
}

func TestHostAndOriginGuards(t *testing.T) {
	f := newFixture(t)
	req, _ := http.NewRequest(http.MethodGet, f.gw.URL+"/", nil)
	req.Host = "evil.example" // DNS rebinding: right socket, wrong name
	res, err := http.DefaultTransport.RoundTrip(req)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	if res.StatusCode != 403 {
		t.Fatalf("foreign host: %d", res.StatusCode)
	}
	if r := f.do(t, http.MethodPost, "/gateway/pair", `{"code":"12345678"}`, nil, map[string]string{"Origin": "https://evil.example"}); r.StatusCode != 403 {
		t.Fatalf("foreign origin pair: %d", r.StatusCode)
	}
}

func TestPairingAndRateLimit(t *testing.T) {
	f := newFixture(t)
	if h := health(t, f.do(t, http.MethodGet, "/gateway/health", "", nil, nil)); h["signed_in"] != false || h["backend"] != false {
		t.Fatalf("signed-out health leaks backend state: %v", h)
	}
	for i := 0; i < 5; i++ {
		if r := f.do(t, http.MethodPost, "/gateway/pair", `{"code":"00000000"}`, nil, nil); r.StatusCode != 401 {
			t.Fatalf("wrong code %d: %d", i, r.StatusCode)
		}
	}
	if r := f.do(t, http.MethodPost, "/gateway/pair", `{"code":"12345678"}`, nil, nil); r.StatusCode != 429 {
		t.Fatalf("rate limit: %d", r.StatusCode)
	}
}

func TestSignedInProxy(t *testing.T) {
	f := newFixture(t)
	if r := f.do(t, http.MethodGet, "/api/status", "", nil, nil); r.StatusCode != 401 {
		t.Fatalf("anonymous proxy: %d", r.StatusCode)
	}
	cookie := f.pair(t)
	if h := health(t, f.do(t, http.MethodGet, "/gateway/health", "", cookie, nil)); h["signed_in"] != true || h["backend"] != true {
		t.Fatalf("health: %v", h)
	}
	for _, denied := range [][2]string{{"GET", "/api/settings"}, {"POST", "/api/settings"}, {"GET", "/api/fs/tools"}, {"POST", "/api/fs/call"}, {"POST", "/api/browser/action"}, {"GET", "/api/browser/tools"}, {"POST", "/api/decision/load"}, {"GET", "/v1/chat/completions"}, {"GET", "/api/../settings"}, {"POST", "/api/search/tools"}} {
		if r := f.do(t, denied[0], denied[1], "{}", cookie, nil); r.StatusCode != 404 {
			t.Errorf("%s %s reachable remotely: %d", denied[0], denied[1], r.StatusCode)
		}
	}
	for _, allowed := range [][2]string{{"GET", "/api/status"}, {"POST", "/api/model/load"}, {"GET", "/api/memory"}, {"POST", "/api/memory/call"}, {"POST", "/api/search/call"}, {"POST", "/api/voice/tts"}, {"GET", "/api/stats/tools"}, {"POST", "/api/stats/call"}, {"GET", "/api/applets/preset/pomodoro"}, {"GET", "/api/applets/actions"}, {"POST", "/api/applets/actions/vol_set/run"}, {"POST", "/api/applets/call"}, {"GET", "/api/threads"}, {"POST", "/api/threads/sync"}, {"PUT", "/api/threads/t1"}, {"DELETE", "/api/threads/t1"}} {
		if r := f.do(t, allowed[0], allowed[1], "{}", cookie, nil); r.StatusCode != 200 {
			t.Errorf("%s %s: %d", allowed[0], allowed[1], r.StatusCode)
		}
	}
	for _, o := range f.origins {
		if o != "" && o != f.backend.URL {
			t.Errorf("Studio saw origin %q; want its own loopback origin", o)
		}
	}
	// Tokens arrive as they are produced, not after the reply completes.
	res := f.do(t, http.MethodPost, "/v1/chat/completions", `{"stream":true}`, cookie, nil)
	start := time.Now()
	line, err := bufio.NewReader(res.Body).ReadString('\n')
	if err != nil || line != "data: a\n" || time.Since(start) > 25*time.Millisecond {
		t.Fatalf("first token %q after %v (err %v)", line, time.Since(start), err)
	}
}

func TestGatewayNegativeAuthOriginPayloadMethodAndWakePaths(t *testing.T) {
	f := newFixture(t)

	// 1. Forged, malformed, and expired session cookies are rejected.
	expiredCookie := &http.Cookie{Name: sessionCookie, Value: "100.forged"}
	tamperedCookie := &http.Cookie{Name: sessionCookie, Value: "9999999999.invalidsignature"}
	malformedCookie := &http.Cookie{Name: sessionCookie, Value: "not-even-dotted"}
	for _, c := range []*http.Cookie{expiredCookie, tamperedCookie, malformedCookie} {
		if r := f.do(t, http.MethodGet, "/api/status", "", c, nil); r.StatusCode != http.StatusUnauthorized {
			t.Errorf("cookie %q should be rejected with 401, got %d", c.Value, r.StatusCode)
		}
		if h := health(t, f.do(t, http.MethodGet, "/gateway/health", "", c, nil)); h["signed_in"] != false {
			t.Errorf("cookie %q reported signed_in=true on health", c.Value)
		}
	}

	// 2. Malformed JSON and oversized (>1 KiB) pairing payloads return 400.
	if r := f.do(t, http.MethodPost, "/gateway/pair", "{bad json", nil, nil); r.StatusCode != http.StatusBadRequest {
		t.Fatalf("malformed pair JSON: got %d, want 400", r.StatusCode)
	}
	bigBody := `{"code":"` + strings.Repeat("1", 2048) + `"}`
	if r := f.do(t, http.MethodPost, "/gateway/pair", bigBody, nil, nil); r.StatusCode != http.StatusBadRequest {
		t.Fatalf("oversized pair body: got %d, want 400", r.StatusCode)
	}

	// 3. Missing Origin on state-changing POST or WebSocket upgrade returns 403.
	if r := f.do(t, http.MethodPost, "/gateway/sign-out", "", nil, map[string]string{"Origin": ""}); r.StatusCode != http.StatusForbidden {
		t.Fatalf("missing origin on POST: got %d, want 403", r.StatusCode)
	}
	if r := f.do(t, http.MethodGet, "/api/voice/ws", "", nil, map[string]string{"Upgrade": "websocket", "Origin": "https://evil.example"}); r.StatusCode != http.StatusForbidden {
		t.Fatalf("foreign origin on websocket upgrade: got %d, want 403", r.StatusCode)
	}

	// 4. Disallowed HTTP method on shell returns 405.
	if r := f.do(t, http.MethodPost, "/", "", nil, nil); r.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("POST /: got %d, want 405", r.StatusCode)
	}

	// 5. Wake endpoint: 401 signed out, 501 when Wake callback is nil.
	if r := f.do(t, http.MethodPost, "/gateway/wake", "", nil, nil); r.StatusCode != http.StatusUnauthorized {
		t.Fatalf("signed-out wake: got %d, want 401", r.StatusCode)
	}
	cookie := f.pair(t)
	if r := f.do(t, http.MethodPost, "/gateway/wake", "", cookie, nil); r.StatusCode != http.StatusNotImplemented {
		t.Fatalf("nil wake callback: got %d, want 501", r.StatusCode)
	}

	// 6. Wake failure returns 502 and dead backend proxy returns 502 laptop_offline.
	gwFail, err := New(Config{
		Auth:       NewAuth(testCode, "test-session-key-0123456789abcdef"),
		BackendURL: f.backend.URL,
		AssetDir:   t.TempDir(),
		Wake:       func(context.Context) error { return errors.New("wake failed") },
	}, Site{Host: f.host})
	if err != nil {
		t.Fatal(err)
	}
	reqWake := httptest.NewRequest(http.MethodPost, "http://"+f.host+"/gateway/wake", nil)
	reqWake.Host = f.host
	reqWake.Header.Set("Origin", "http://"+f.host)
	reqWake.AddCookie(cookie)
	recWake := httptest.NewRecorder()
	gwFail.ServeHTTP(recWake, reqWake)
	if recWake.Code != http.StatusBadGateway {
		t.Fatalf("failing wake callback: got %d, want 502", recWake.Code)
	}

	f.backend.Close()
	if r := f.do(t, http.MethodGet, "/api/status", "", cookie, nil); r.StatusCode != http.StatusBadGateway {
		t.Fatalf("proxied request with closed backend: got %d, want 502", r.StatusCode)
	}
}
