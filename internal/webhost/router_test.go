package webhost

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"inkling-studio/internal/backend"
)

func TestRouterServesRuntimeAndProxiesAPI(t *testing.T) {
	mockBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			_ = json.NewEncoder(w).Encode(map[string]any{"state": "loaded"})
		default:
			http.NotFound(w, r)
		}
	}))
	defer mockBackend.Close()

	sup := backend.NewSupervisor("", mockBackend.URL)
	handler := NewHandler(sup, "desktop", true, 8298)

	// 1. /_gwc/runtime reports desktop + tray + LAN metadata
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/_gwc/runtime", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /_gwc/runtime, got %d", rec.Code)
	}
	var rt RuntimeInfo
	if err := json.Unmarshal(rec.Body.Bytes(), &rt); err != nil {
		t.Fatalf("invalid runtime json: %v", err)
	}
	if rt.Mode != "desktop" || !rt.TrayActive || rt.BackendURL != mockBackend.URL {
		t.Fatalf("unexpected runtime info: %+v", rt)
	}
	if len(backend.LANIPs()) > 0 {
		if len(rt.LANURLs) == 0 || len(rt.BackendLANs) == 0 {
			t.Fatalf("expected LAN URLs when host has LAN IPs, got %+v", rt)
		}
	}

	// 2. /api/status proxies transparently to backend
	recAPI := httptest.NewRecorder()
	handler.ServeHTTP(recAPI, httptest.NewRequest(http.MethodGet, "/api/status", nil))
	if recAPI.Code != http.StatusOK || recAPI.Body.String() == "" {
		t.Fatalf("expected proxied /api/status 200, got %d %q", recAPI.Code, recAPI.Body.String())
	}
}
