// Package e2e provides a pure-Go Playwright browser testing framework for
// Inkling Studio's GoWebComponents v8 WASM frontend and Go web host.
package e2e

import (
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mxschmitt/playwright-go"

	"inkling-studio/internal/backend"
	"inkling-studio/internal/webhost"
)

// Suite manages a shared Playwright runtime + headless browser instance across
// all tests in a package run for fast execution.
type Suite struct {
	pw      *playwright.Playwright
	browser playwright.Browser
}

var (
	sharedSuiteOnce sync.Once
	sharedSuite     *Suite
	sharedSuiteErr  error
)

// LaunchSuite initializes Playwright and launches a single headless Chromium/Edge
// browser with fake media-stream flags so real Web Audio + getUserMedia + WakeGate
// flows run deterministically without permission prompts.
func LaunchSuite() (*Suite, error) {
	sharedSuiteOnce.Do(func() {
		pw, err := playwright.Run()
		if err != nil {
			// Install only the Playwright driver if missing on a fresh machine.
			_ = playwright.Install(&playwright.RunOptions{SkipInstallBrowsers: true})
			pw, err = playwright.Run()
			if err != nil {
				sharedSuiteErr = fmt.Errorf("start playwright driver: %w", err)
				return
			}
		}

		args := []string{
			"--use-fake-device-for-media-stream",
			"--use-fake-ui-for-media-stream",
			"--autoplay-policy=no-user-gesture-required",
		}
		var browser playwright.Browser
		// Prefer locally installed Chromium, falling back to system Microsoft Edge.
		launchAttempts := []playwright.BrowserTypeLaunchOptions{
			{Headless: playwright.Bool(true), Args: args},
			{Headless: playwright.Bool(true), Channel: playwright.String("msedge"), Args: args},
		}
		var lastErr error
		for _, opts := range launchAttempts {
			b, lerr := pw.Chromium.Launch(opts)
			if lerr == nil {
				browser = b
				break
			}
			lastErr = lerr
		}
		if browser == nil {
			_ = pw.Stop()
			sharedSuiteErr = fmt.Errorf("launch browser (chromium/msedge): %w", lastErr)
			return
		}
		sharedSuite = &Suite{pw: pw, browser: browser}
	})
	return sharedSuite, sharedSuiteErr
}

// Close shuts down the shared browser and Playwright driver.
func CloseSharedSuite() {
	if sharedSuite != nil {
		if sharedSuite.browser != nil {
			_ = sharedSuite.browser.Close()
		}
		if sharedSuite.pw != nil {
			_ = sharedSuite.pw.Stop()
		}
		sharedSuite = nil
	}
}

// Session bundles an isolated browser context, page, mock backend, and real Go
// webhost server for a single UI E2E test.
type Session struct {
	T       *testing.T
	Backend *MockBackend
	WebHost *httptest.Server
	Context playwright.BrowserContext
	Page    playwright.Page

	mu            sync.Mutex
	consoleErrors []string
	pageErrors    []string
}

// NewSession boots a fresh MockBackend + real webhost.NewHandler + isolated
// Playwright BrowserContext/Page, navigates to the GWC WASM app, and waits for
// the app shell to finish mounting.
func NewSession(t *testing.T, configureBackend ...func(*MockBackend)) *Session {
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
	sup := backend.NewSupervisor("", mb.Server.URL)
	wh := httptest.NewServer(webhost.NewHandler(sup, "web", false))

	ctx, err := suite.browser.NewContext(playwright.BrowserNewContextOptions{
		Viewport:    &playwright.Size{Width: 1440, Height: 900},
		Permissions: []string{"microphone", "clipboard-read", "clipboard-write"},
	})
	if err != nil {
		wh.Close()
		mb.Close()
		t.Fatalf("create browser context: %v", err)
	}
	page, err := ctx.NewPage()
	if err != nil {
		_ = ctx.Close()
		wh.Close()
		mb.Close()
		t.Fatalf("create browser page: %v", err)
	}

	s := &Session{
		T:       t,
		Backend: mb,
		WebHost: wh,
		Context: ctx,
		Page:    page,
	}

	page.OnConsole(func(msg playwright.ConsoleMessage) {
		if msg.Type() == "error" {
			txt := msg.Text()
			s.mu.Lock()
			s.consoleErrors = append(s.consoleErrors, txt)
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
			if ce := s.ConsoleErrors(); len(ce) > 0 {
				t.Logf("browser console errors: %v", ce)
			}
			if pe := s.PageErrors(); len(pe) > 0 {
				t.Logf("uncaught page errors: %v", pe)
			}
			if diag, err := page.Evaluate(`() => {
				const el = document.getElementById('composer-input');
				const btn = document.querySelector('button.send-btn');
				return {
					composerVal: el ? el.value : null,
					hasKeyDown: el ? typeof el.onkeydown : null,
					hasInput: el ? typeof el.oninput : null,
					activeId: document.activeElement ? document.activeElement.id : null,
					sendDisabled: btn ? btn.getAttribute('aria-disabled') : null,
					msgCount: document.querySelectorAll('.messages > li').length,
					modelChip: document.querySelector('.model-chip') ? document.querySelector('.model-chip').textContent : null
				};
			}`); err == nil {
				t.Logf("failure DOM diag: %+v", diag)
			}
			s.saveFailureScreenshot()
		}
		_ = ctx.Close()
		wh.Close()
		mb.Close()
	})

	if _, err := page.Goto(wh.URL, playwright.PageGotoOptions{
		WaitUntil: playwright.WaitUntilStateDomcontentloaded,
		Timeout:   playwright.Float(25000),
	}); err != nil {
		t.Fatalf("navigate to %s: %v", wh.URL, err)
	}

	// Wait for GoWebComponents v8 WASM mount (app shell visible and boot-banner hidden).
	if err := page.Locator("#app-shell, .studio-shell").First().WaitFor(playwright.LocatorWaitForOptions{
		State:   playwright.WaitForSelectorStateVisible,
		Timeout: playwright.Float(25000),
	}); err != nil {
		t.Fatalf("GWC WASM app failed to mount: %v (console=%v pageErrors=%v)", err, s.ConsoleErrors(), s.PageErrors())
	}

	return s
}

func (s *Session) saveFailureScreenshot() {
	dir := filepath.Join("..", "..", "test-artifacts")
	_ = os.MkdirAll(dir, 0o755)
	safe := strings.NewReplacer("/", "_", "\\", "_", " ", "_").Replace(s.T.Name())
	dst := filepath.Join(dir, safe+".png")
	_, _ = s.Page.Screenshot(playwright.PageScreenshotOptions{
		Path:     playwright.String(dst),
		FullPage: playwright.Bool(true),
	})
}

func (s *Session) ConsoleErrors() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.consoleErrors...)
}

func (s *Session) PageErrors() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.pageErrors...)
}

// AssertNoRuntimeErrors fails the test if any JS console.error or uncaught pageerror occurred.
func (s *Session) AssertNoRuntimeErrors() {
	s.T.Helper()
	if errs := s.PageErrors(); len(errs) > 0 {
		s.T.Fatalf("uncaught page errors: %v", errs)
	}
	if errs := s.ConsoleErrors(); len(errs) > 0 {
		s.T.Fatalf("browser console errors: %v", errs)
	}
}

// WaitUntil polls cond until it returns true or timeout expires.
func WaitUntil(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("timed out after %v waiting for: %s", timeout, desc)
}
