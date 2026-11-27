package e2e

import (
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"

	"inkling-studio/internal/remote"
)

// MobilePairCode is the gateway sign-in code used by phone-app tests.
const MobilePairCode = "12345678"

// NewMobileSession serves the standalone phone app through a real Inkling
// Remote gateway (internal/remote) in front of the mock Studio backend, and
// opens it in a phone-sized, touch-enabled browser context. Session.WebHost
// is the gateway.
func NewMobileSession(t *testing.T, configureBackend ...func(*MockBackend)) *Session {
	t.Helper()
	suite, err := LaunchSuite()
	if err != nil {
		t.Fatalf("Playwright suite failed to start: %v", err)
	}
	mb := NewMockBackend()
	for _, fn := range configureBackend {
		if fn != nil {
			fn(mb)
		}
	}
	gw := httptest.NewUnstartedServer(nil)
	handler, err := remote.New(remote.Config{
		Auth:       remote.NewAuth(MobilePairCode, "e2e-session-key-0123456789abcdefghij"),
		BackendURL: mb.Server.URL,
		AssetDir:   filepath.Join("..", "..", "gwc_assets", "dist"),
		Version:    "e2e",
	}, remote.Site{Host: gw.Listener.Addr().String()})
	if err != nil {
		mb.Close()
		t.Fatal(err)
	}
	gw.Config.Handler = handler
	gw.Start()

	ctx, err := suite.browser.NewContext(playwright.BrowserNewContextOptions{
		Viewport:          &playwright.Size{Width: 412, Height: 915},
		DeviceScaleFactor: playwright.Float(2),
		IsMobile:          playwright.Bool(true),
		HasTouch:          playwright.Bool(true),
		Permissions:       []string{"microphone", "clipboard-read", "clipboard-write"},
	})
	if err != nil {
		gw.Close()
		mb.Close()
		t.Fatalf("create mobile context: %v", err)
	}
	page, err := ctx.NewPage()
	if err != nil {
		_ = ctx.Close()
		gw.Close()
		mb.Close()
		t.Fatal(err)
	}
	s := &Session{T: t, Backend: mb, WebHost: gw, Context: ctx, Page: page}
	page.OnConsole(func(msg playwright.ConsoleMessage) {
		if msg.Type() == "error" {
			s.mu.Lock()
			s.consoleErrors = append(s.consoleErrors, msg.Text())
			s.mu.Unlock()
		}
	})
	page.OnResponse(func(res playwright.Response) {
		if res.Status() >= 400 {
			s.mu.Lock()
			s.consoleErrors = append(s.consoleErrors, res.Request().Method()+" "+res.URL()+" -> "+res.StatusText())
			s.mu.Unlock()
		}
	})
	page.OnPageError(func(err error) {
		s.mu.Lock()
		s.pageErrors = append(s.pageErrors, err.Error())
		s.mu.Unlock()
	})
	t.Cleanup(func() {
		if t.Failed() {
			t.Logf("console errors: %v; page errors: %v", s.ConsoleErrors(), s.PageErrors())
			s.saveFailureScreenshot()
		}
		_ = ctx.Close()
		gw.Close()
		mb.Close()
	})
	if _, err := page.Goto(gw.URL, playwright.PageGotoOptions{WaitUntil: playwright.WaitUntilStateDomcontentloaded, Timeout: playwright.Float(25000)}); err != nil {
		t.Fatalf("open phone app: %v", err)
	}
	if err := page.Locator("#app-shell").WaitFor(playwright.LocatorWaitForOptions{State: playwright.WaitForSelectorStateVisible, Timeout: playwright.Float(30000)}); err != nil {
		t.Fatalf("phone app failed to mount: %v (console=%v page=%v)", err, s.ConsoleErrors(), s.PageErrors())
	}
	return s
}

// PairMobile signs the phone in with the gateway code and waits for the chats screen.
func PairMobile(t *testing.T, s *Session) {
	t.Helper()
	p := s.Page
	code := p.Locator("#m-pair-code")
	waitVisible(t, code, "pairing code field")
	if err := code.Fill(MobilePairCode); err != nil {
		t.Fatal(err)
	}
	click(t, p.Locator(".m-pair-form button[type=submit]"), "connect")
	waitVisible(t, p.Locator("#m-new-chat"), "chats screen after pairing")
	WaitUntil(t, 8*time.Second, "connected", func() bool {
		n, _ := p.Locator(".m-appbar .m-dot.is-online").Count()
		return n == 1
	})
}
