package main

import (
	"context"
	"errors"
	"html"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"inkling-studio/internal/backend"
)

const testDomain = "inkling.example"
const testCode = "01234567"
const testSessionKey = "unit-test-session-key"

func testAuth() *phoneAuth { return &phoneAuth{code: testCode, sessionKey: testSessionKey} }

func perform(h http.Handler, path, origin string, form url.Values) *httptest.ResponseRecorder {
	method, body := http.MethodGet, ""
	if form != nil {
		method, body = http.MethodPost, form.Encode()
	}
	req := httptest.NewRequest(method, "https://"+testDomain+path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Origin", origin)
	req.AddCookie(&http.Cookie{Name: sessionName, Value: signSession(testSessionKey, strconv.FormatInt(time.Now().Add(time.Hour).Unix(), 10))})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w
}

func TestPrivateBoundary(t *testing.T) {
	c := newChat(t.Context(), nil)
	denied := privateApp(testDomain, &phoneAuth{code: testCode, sessionKey: "another-key"}, true, c)
	if !strings.Contains(perform(denied, "/", "", nil).Body.String(), "Phone sign-in code") {
		t.Fatal("invalid cookie allowed")
	}
	h := privateApp(testDomain, testAuth(), true, c)
	if res := perform(h, "/login", "https://"+testDomain, url.Values{"code": {"wrong"}}); res.Code != 401 {
		t.Fatal("bad code accepted")
	}
	res := perform(h, "/login", "https://"+testDomain, url.Values{"code": {testCode}})
	if cookies := res.Result().Cookies(); len(cookies) != 1 || !cookies[0].Secure || !cookies[0].HttpOnly {
		t.Fatal("missing secure session")
	}
	for _, path := range []string{"/api/settings", "/mcp", "/v1/chat/completions", "/api/fs/call", "/assets/chat.html"} {
		if perform(h, path, "", nil).Code != 404 {
			t.Fatal(path)
		}
	}
	for _, path := range []string{"/", "/app.css", "/manifest.webmanifest", "/icon-192.png", "/icon-512.png"} {
		if res := perform(h, path, "", nil); res.Code != 200 || res.Body.Len() == 0 {
			t.Fatal(path, res.Code)
		}
	}
	if perform(h, "/send", "https://elsewhere.example", url.Values{}).Code != 403 {
		t.Fatal("foreign origin allowed")
	}
	for _, path := range []string{"/api/voice/wake", "/api/voice/stt/realtime"} {
		if perform(h, path, "https://elsewhere.example", nil).Code != 403 ||
			perform(h, path, "", nil).Code != 403 ||
			perform(denied, path, "https://"+testDomain, nil).Code != 403 ||
			perform(h, path, "https://"+testDomain, nil).Code != 400 {
			t.Fatalf("invalid origin, session or upgrade accepted at %s", path)
		}
	}
}

var formField = regexp.MustCompile(`name="form" value="([^"]+)"`)

func formID(t *testing.T, h http.Handler) string {
	t.Helper()
	body := perform(h, "/", "", nil).Body.String()
	match := formField.FindStringSubmatch(body)
	if len(match) < 2 {
		t.Fatal("missing form id")
	}
	return html.UnescapeString(match[1])
}

func waitIdle(t *testing.T, c *chat) {
	t.Helper()
	for deadline := time.Now().Add(4 * time.Second); time.Now().Before(deadline); {
		c.mu.Lock()
		busy := c.view.Busy
		c.mu.Unlock()
		if !busy {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("generation did not finish")
}

func TestConversationLifecycle(t *testing.T) {
	calls := make(chan []message, 3)
	c := newChat(t.Context(), func(ctx context.Context, m []message, progress, emit func(string)) error {
		calls <- m
		if m[len(m)-1].Content == "cancel" {
			<-ctx.Done()
			return ctx.Err()
		}
		emit("<answer>")
		return nil
	})
	h := privateApp(testDomain, testAuth(), true, c)
	post := func(path, id, prompt string) {
		t.Helper()
		res := perform(h, path, "https://"+testDomain, url.Values{"form": {id}, "prompt": {prompt}})
		if res.Code != 303 {
			t.Fatalf("%s: %d %s", path, res.Code, res.Body.String())
		}
	}
	first := formID(t, h)
	post("/send", first, "hello")
	waitIdle(t, c)
	if len(<-calls) != 1 {
		t.Fatal("first turn")
	}
	post("/send", first, "hello")
	if len(calls) != 0 {
		t.Fatal("replayed request ran twice")
	}
	if body := perform(h, "/", "", nil).Body.String(); !strings.Contains(body, "&lt;answer&gt;") {
		t.Fatal("reply not escaped")
	}
	post("/send", formID(t, h), "cancel")
	m := <-calls
	if len(m) != 3 || m[1].Content != "<answer>" {
		t.Fatal("follow-up lost context")
	}
	post("/stop", formID(t, h), "")
	waitIdle(t, c)
	if !strings.Contains(perform(h, "/", "", nil).Body.String(), "Reply stopped.") {
		t.Fatal("no retry state")
	}
	post("/retry", formID(t, h), "")
	if m = <-calls; len(m) != 3 {
		t.Fatal("retry duplicated a prompt")
	}
	post("/stop", formID(t, h), "")
	waitIdle(t, c)
	post("/new", formID(t, h), "")
	if len(c.view.Turns) != 0 {
		t.Fatal("new chat retained history")
	}
}

func TestLaptopChatLoadsAndReadsStream(t *testing.T) {
	var loaded, completed bool
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			io.WriteString(w, `{"state":"unloaded"}`)
		case "/api/model/load":
			loaded = true
			io.WriteString(w, "{}")
		case "/v1/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			if !loaded || !strings.Contains(string(raw), `"tool_choice":"none"`) {
				t.Error("invalid chat request")
			}
			completed = true
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
		default:
			t.Error(r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer s.Close()
	m := laptopModel{backend.NewSupervisor("", s.URL)}
	var text strings.Builder
	err := m.generate(t.Context(), []message{{"user", "hello"}}, func(string) {}, func(s string) { text.WriteString(s) })
	if err != nil || !completed || text.String() != "hi" {
		t.Fatalf("%q %v", text.String(), err)
	}
	if err := readCompletion(strings.NewReader(""), func(string) {}); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatal("truncated stream accepted")
	}
}

// Opt in when a real checkpoint is available. Uses the same load and
// generation path as a phone and leaves the backend ready for the next chat.
func TestLiveCheckpoint(t *testing.T) {
	if os.Getenv("INKLING_REMOTE_LIVE_TEST") != "1" {
		t.Skip("requires the laptop checkpoint")
	}
	root, err := backend.FindProjectRoot()
	if err != nil {
		t.Fatal(err)
	}
	m := laptopModel{backend.NewSupervisor(root, backend.DefaultURL)}
	ctx, cancel := context.WithTimeout(t.Context(), 12*time.Minute)
	defer cancel()
	var answer strings.Builder
	err = m.generate(ctx, []message{{"user", "What is 2 plus 2? Reply with the digit only."}}, func(string) {}, func(s string) { answer.WriteString(s) })
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(answer.String(), "4") {
		t.Fatalf("unexpected answer %q", answer.String())
	}
	t.Logf("Live checkpoint replied %q", strings.TrimSpace(answer.String()))
}

func TestAndroidChromeFlow(t *testing.T) {
	if os.Getenv("INKLING_REMOTE_BROWSER_TEST") != "1" {
		t.Skip("requires project Playwright and Edge")
	}
	c := newChat(t.Context(), func(ctx context.Context, m []message, progress, emit func(string)) error {
		emit("Hello from Inkling.")
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(2600 * time.Millisecond):
			return nil
		}
	})
	server := httptest.NewUnstartedServer(nil)
	server.Config.Handler = privateApp(server.Listener.Addr().String(), testAuth(), true, c)
	server.StartTLS()
	defer server.Close()
	root, err := backend.FindProjectRoot()
	if err != nil {
		t.Fatal(err)
	}
	python := filepath.Join(root, ".venv", "Scripts", "python.exe")
	cmd := exec.CommandContext(t.Context(), python, "browser_smoke.py", server.URL)
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("browser smoke: %v\n%s", err, output)
	}
}
