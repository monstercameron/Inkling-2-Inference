// Package webhost provides the unified HTTP server handler shared by the
// GoWebComponents v8 standalone web host (cmd/web) and the native Windows
// WebView2 desktop + system tray host (cmd/desktop).
package webhost

import (
	"encoding/json"
	"io/fs"
	"net/http"
	"net/url"
	"path"
	"strconv"
	"strings"

	gwcassets "inkling-studio/gwc_assets"
	"inkling-studio/internal/backend"
	"inkling-studio/internal/diagnostics"
)

// RuntimeInfo describes the host runtime environment for the GWC WASM frontend.
type RuntimeInfo struct {
	Mode        string   `json:"mode"`
	TrayActive  bool     `json:"tray_active"`
	BackendURL  string   `json:"backend_url"`
	MCPURL      string   `json:"mcp_url"`
	LANURLs     []string `json:"lan_urls,omitempty"`
	BackendLANs []string `json:"backend_lan_urls,omitempty"`
}

// NewHandler serves the embedded GoWebComponents v8 WASM app at `/` while
// reverse-proxying `/api/*`, `/v1/*`, and `/mcp` (including SSE & WebSockets)
// to the local Inkling Studio Python inference backend.
func NewHandler(sup *backend.Supervisor, mode string, trayActive bool, lanPort ...int) http.Handler {
	distFS, err := fs.Sub(gwcassets.Dist, "dist")
	if err != nil {
		panic("embedded gwc_assets/dist missing: " + err.Error())
	}
	fileServer := http.FileServer(http.FS(distFS))
	proxy := sup.ProxyHandler()
	webPort := 0
	if len(lanPort) > 0 {
		webPort = lanPort[0]
	}

	gwcPaths := map[string]bool{
		"/":                   true,
		"/index.html":         true,
		"/app.css":            true,
		"/tokens.css":         true,
		"/wasm_exec.js":       true,
		"/app.wasm":           true,
		"/agent-icon.png":     true,
		"/inkling-studio.ico": true,
	}

	return diagnostics.Trace(mode, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Path

		if p == "/_gwc/runtime" {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Cache-Control", "no-store")
			ips := backend.LANIPs()
			backendPort := "8297"
			if parsed, err := url.Parse(sup.BaseURL); err == nil && parsed.Port() != "" {
				backendPort = parsed.Port()
			}
			var lanURLs, backendLANs []string
			for _, ip := range ips {
				if webPort > 0 {
					lanURLs = append(lanURLs, "http://"+ip+":"+strconv.Itoa(webPort))
				}
				backendLANs = append(backendLANs, "http://"+ip+":"+backendPort)
			}
			_ = json.NewEncoder(w).Encode(RuntimeInfo{
				Mode:        mode,
				TrayActive:  trayActive,
				BackendURL:  sup.BaseURL,
				MCPURL:      sup.BaseURL + "/mcp",
				LANURLs:     lanURLs,
				BackendLANs: backendLANs,
			})
			return
		}

		if strings.HasPrefix(p, "/api/") || strings.HasPrefix(p, "/v1/") || p == "/mcp" {
			proxy.ServeHTTP(w, r)
			return
		}

		if gwcPaths[p] {
			if path.Ext(p) == ".wasm" {
				w.Header().Set("Content-Type", "application/wasm")
			}
			w.Header().Set("Cache-Control", "no-cache")
			fileServer.ServeHTTP(w, r)
			return
		}

		http.NotFound(w, r)
	}))
}
