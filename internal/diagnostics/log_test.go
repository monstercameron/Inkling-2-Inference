package diagnostics

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	_ "modernc.org/sqlite"
)

type loggedRow struct {
	level     string
	component string
	event     string
	message   string
	requestID sql.NullString
	method    sql.NullString
	route     sql.NullString
	status    sql.NullInt64
	errorType sql.NullString
}

func queryEvents(t *testing.T, dbPath string) []loggedRow {
	t.Helper()
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open diagnostics db: %v", err)
	}
	defer db.Close()

	rows, err := db.Query(`SELECT level, component, event, message, request_id, method, route, status, error_type FROM events ORDER BY id ASC`)
	if err != nil {
		t.Fatalf("query events: %v", err)
	}
	defer rows.Close()

	var out []loggedRow
	for rows.Next() {
		var r loggedRow
		if err := rows.Scan(&r.level, &r.component, &r.event, &r.message, &r.requestID, &r.method, &r.route, &r.status, &r.errorType); err != nil {
			t.Fatalf("scan event row: %v", err)
		}
		out = append(out, r)
	}
	if err := rows.Err(); err != nil {
		t.Fatalf("iterate event rows: %v", err)
	}
	return out
}

func TestStartEmitRequestFailureAndFailure(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "diag.db")
	t.Setenv("INKLING_DIAGNOSTICS_DB", dbPath)
	t.Setenv("INKLING_LOG_LEVEL", "DEBUG")

	stop := Start(t.TempDir(), "webhost")

	Emit("INFO", "webhost", "boot.ready", "Server ready.", nil)
	Emit("ERROR", "webhost", "io.broken", "Failed to read file.", fmt.Errorf("wrap: %w", syscall.ENOENT))

	req := httptest.NewRequest(http.MethodPost, "/api/chat", nil)
	req.Header.Set("X-Request-ID", "0123456789abcdef0123456789abcdef")
	RequestFailure("webhost", "proxy.failed", "Backend unreachable.", req, errors.New("connection refused"))

	// http.ErrServerClosed must be silently ignored by Failure.
	Failure("webhost", "serve", http.ErrServerClosed)
	Failure("webhost", "reload", errors.New("boom"))

	stop()

	events := queryEvents(t, dbPath)
	if len(events) != 5 {
		t.Fatalf("expected 5 persisted events (host.started + 2 Emit + 1 RequestFailure + 1 Failure), got %d: %+v", len(events), events)
	}
	if events[0].event != "host.started" || events[0].component != "webhost" {
		t.Fatalf("unexpected startup event: %+v", events[0])
	}
	if events[1].event != "boot.ready" || events[1].errorType.Valid {
		t.Fatalf("unexpected info event: %+v", events[1])
	}
	if events[2].event != "io.broken" || !strings.Contains(events[2].message, "OS error") || events[2].errorType.String != "syscall.Errno" {
		t.Fatalf("expected unwrapped syscall.Errno details, got %+v", events[2])
	}
	if events[3].event != "proxy.failed" || events[3].requestID.String != "0123456789abcdef0123456789abcdef" || !events[3].errorType.Valid {
		t.Fatalf("unexpected RequestFailure row: %+v", events[3])
	}
	if events[4].event != "reload.failed" || events[4].level != "ERROR" {
		t.Fatalf("unexpected Failure row: %+v", events[4])
	}
}

func TestMinimumLogLevelFiltering(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "level.db")
	t.Setenv("INKLING_DIAGNOSTICS_DB", dbPath)
	t.Setenv("INKLING_LOG_LEVEL", "warning")

	stop := Start(t.TempDir(), "desktop")
	Emit("DEBUG", "desktop", "debug.skip", "skipped", nil)
	Emit("INFO", "desktop", "info.skip", "skipped", nil)
	Emit("WARNING", "desktop", "warn.keep", "kept warning", nil)
	Emit("ERROR", "desktop", "err.keep", "kept error", nil)
	stop()

	events := queryEvents(t, dbPath)
	if len(events) != 2 {
		t.Fatalf("expected only WARNING and ERROR events, got %d: %+v", len(events), events)
	}
	if events[0].event != "warn.keep" || events[1].event != "err.keep" {
		t.Fatalf("unexpected filtered events: %+v", events)
	}
}

func TestTraceMiddlewareNormalizesRoutesStatusAndRequestID(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "trace.db")
	t.Setenv("INKLING_DIAGNOSTICS_DB", dbPath)
	t.Setenv("INKLING_LOG_LEVEL", "DEBUG")

	stop := Start(t.TempDir(), "webhost")

	h := Trace("webhost", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			// Add a duplicate header to verify WriteHeader collapses X-Request-ID to one value.
			w.Header().Add("X-Request-ID", "duplicate-value")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("ok"))
		case "/v1/chat/completions":
			http.NewResponseController(w).Flush()
			_, _ = w.Write([]byte("stream"))
		case "/mcp":
			w.WriteHeader(http.StatusBadRequest)
		case "/unknown/secret/path":
			w.WriteHeader(http.StatusInternalServerError)
		case "/panic":
			panic("synthetic boom")
		default:
			_, _ = w.Write([]byte("home"))
		}
	}))

	// 1. Valid 32-hex lowercase X-Request-ID is preserved.
	validID := "abcdef0123456789abcdef0123456789"
	req1 := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	req1.Header.Set("X-Request-ID", validID)
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, req1)
	if got := rec1.Header().Values("X-Request-ID"); len(got) != 1 || got[0] != validID {
		t.Fatalf("expected single preserved X-Request-ID %q, got %v", validID, got)
	}

	// 2. Invalid uppercase X-Request-ID is replaced with a fresh 32-hex lowercase ID.
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	req2.Header.Set("X-Request-ID", "ABCDEF0123456789ABCDEF0123456789")
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	genID := rec2.Header().Get("X-Request-ID")
	if len(genID) != 32 || genID == strings.ToUpper(genID) {
		t.Fatalf("expected fresh 32-char lowercase hex request ID, got %q", genID)
	}

	// 3. 4xx maps to WARNING and preserves exact /mcp route.
	req3 := httptest.NewRequest(http.MethodPost, "/mcp", nil)
	h.ServeHTTP(httptest.NewRecorder(), req3)

	// 4. Unknown method maps to OTHER, unknown path maps to /<resource>, 5xx maps to ERROR.
	req4 := httptest.NewRequest("PROPFIND", "/unknown/secret/path", nil)
	h.ServeHTTP(httptest.NewRecorder(), req4)

	// 5. Root path "/" is logged verbatim.
	req5 := httptest.NewRequest(http.MethodGet, "/", nil)
	h.ServeHTTP(httptest.NewRecorder(), req5)

	// 6. Panicking handler is logged as ERROR 500 and re-panicked.
	panicked := false
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/panic", nil))
	}()
	if !panicked {
		t.Fatal("expected Trace to re-panic after recording the failure")
	}

	stop()

	events := queryEvents(t, dbPath)
	// Index 0 is host.started; requests are indices 1..6.
	if len(events) != 7 {
		t.Fatalf("expected 7 events, got %d: %+v", len(events), events)
	}
	checks := []struct {
		idx    int
		level  string
		method string
		route  string
		status int64
	}{
		{1, "DEBUG", "GET", "/api/*", 200},
		{2, "INFO", "POST", "/v1/*", 200},
		{3, "WARNING", "POST", "/mcp", 400},
		{4, "ERROR", "OTHER", "/<resource>", 500},
		{5, "DEBUG", "GET", "/", 200},
		{6, "ERROR", "GET", "/<resource>", 500},
	}
	for _, c := range checks {
		got := events[c.idx]
		if got.level != c.level || got.method.String != c.method || got.route.String != c.route || got.status.Int64 != c.status {
			t.Errorf("event[%d] mismatch: got level=%s method=%s route=%s status=%d; want level=%s method=%s route=%s status=%d",
				c.idx, got.level, got.method.String, got.route.String, got.status.Int64,
				c.level, c.method, c.route, c.status)
		}
	}
}

func TestStartInvalidDBPathFallsBackGracefully(t *testing.T) {
	// Place a regular file where a parent directory is required so MkdirAll/sqlite open fails.
	blocker := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("INKLING_DIAGNOSTICS_DB", filepath.Join(blocker, "diag.db"))

	stop := Start(t.TempDir(), "webhost")
	// Must never panic when emitting without an active DB sink.
	Emit("ERROR", "webhost", "fallback.test", "should fall back to stderr", errors.New("disk full"))
	Failure("webhost", "shutdown", errors.New("timeout"))
	stop()
}

func TestTraceCanceledContextLogs499(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "cancel.db")
	t.Setenv("INKLING_DIAGNOSTICS_DB", dbPath)
	t.Setenv("INKLING_LOG_LEVEL", "DEBUG")

	stop := Start(t.TempDir(), "webhost")

	h := Trace("webhost", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Simulate client disconnect before any status/body is written.
	}))

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := httptest.NewRequest(http.MethodGet, "/api/chat", nil).WithContext(ctx)
	h.ServeHTTP(httptest.NewRecorder(), req)
	stop()

	events := queryEvents(t, dbPath)
	if len(events) != 2 {
		t.Fatalf("expected 2 events (host.started + canceled request), got %d", len(events))
	}
	if events[1].status.Int64 != 499 || events[1].level != "WARNING" {
		t.Fatalf("expected status 499 WARNING for canceled request, got status=%d level=%s", events[1].status.Int64, events[1].level)
	}
}
