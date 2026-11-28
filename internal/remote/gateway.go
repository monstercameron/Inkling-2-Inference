// Package remote is the Inkling Remote gateway: it serves the standalone
// phone web app (a static GWC WASM shell that keeps its own state) and an
// authenticated pass-through to the Studio server's JSON, streaming and voice
// APIs. Studio itself only listens on loopback; the gateway is what a phone
// reaches, over the LAN TLS proxy or the VPS reverse tunnel.
package remote

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"embed"
	"encoding/json"
	"html/template"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"inkling-studio/internal/diagnostics"
	"inkling-studio/internal/domain"
)

//go:embed assets
var assets embed.FS

var shell = template.Must(template.ParseFS(assets, "assets/index.html"))

// maxProxyBody bounds proxied requests (base64 image attachments included).
const maxProxyBody = 32 << 20

// Site is one host name the gateway answers for.
type Site struct {
	Host   string // exact Host header, e.g. "127.0.0.1:8300" or the phone domain
	Secure bool   // reached over HTTPS: Secure cookies and an https:// origin
}

// Origin is the only browser origin allowed to change state on this site.
func (s Site) Origin() string {
	if s.Secure {
		return "https://" + s.Host
	}
	return "http://" + s.Host
}

// Config wires a gateway to the laptop.
type Config struct {
	Auth       *Auth
	BackendURL string // Studio server, e.g. http://127.0.0.1:8297
	AssetDir   string // built web assets (gwc_assets/dist): mobile.wasm, mobile.css, wasm_exec.js
	// Wake starts the Studio server when it is down; nil disables waking.
	Wake    func(ctx context.Context) error
	Version string
}

// Gateway serves one Site.
type Gateway struct {
	cfg     Config
	site    Site
	backend *url.URL
	proxy   *httputil.ReverseProxy
	static  *assetCache
	health  *healthCache
}

// New builds the handler for site. Gateways for several sites of one laptop
// share cfg (and therefore one Auth and one backend health cache).
func New(cfg Config, site Site) (*Gateway, error) {
	backend, err := url.Parse(cfg.BackendURL)
	if err != nil {
		return nil, err
	}
	g := &Gateway{cfg: cfg, site: site, backend: backend, static: sharedAssets(cfg.AssetDir), health: sharedHealth(cfg.BackendURL)}
	g.proxy = &httputil.ReverseProxy{
		Rewrite: func(p *httputil.ProxyRequest) {
			p.SetURL(backend)
			p.Out.Host = backend.Host
			// Studio's CSRF guard accepts only loopback origins; the gateway has
			// already verified the phone's origin and session.
			if p.In.Header.Get("Origin") != "" {
				p.Out.Header.Set("Origin", backend.Scheme+"://"+backend.Host)
			}
			p.Out.Header.Del("Cookie")
			p.Out.Header.Del("Referer")
		},
		FlushInterval: -1, // stream SSE tokens as they arrive
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			g.health.invalidate()
			if r.Context().Err() != nil {
				return
			}
			diagnostics.RequestFailure("gateway", "proxy.failed", "The remote gateway could not reach the Studio backend.", r, err)
			writeJSON(w, http.StatusBadGateway, map[string]string{"error": "laptop_offline"})
		},
	}
	return g, nil
}

func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h := w.Header()
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Referrer-Policy", "same-origin")
	h.Set("X-Frame-Options", "DENY")
	if r.Host != g.site.Host {
		http.Error(w, "Unknown host.", http.StatusForbidden)
		return
	}
	// State changes and WebSockets must come from the app's own origin.
	isWS := strings.EqualFold(r.Header.Get("Upgrade"), "websocket")
	if (isWS || (r.Method != http.MethodGet && r.Method != http.MethodHead)) && r.Header.Get("Origin") != g.site.Origin() {
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "origin"})
		return
	}
	path := r.URL.Path
	switch {
	case path == "/" || path == "/index.html":
		g.serveShell(w, r)
	case path == "/gateway/health" && r.Method == http.MethodGet:
		g.serveHealth(w, r)
	case path == "/gateway/pair" && r.Method == http.MethodPost:
		g.servePair(w, r)
	case path == "/gateway/sign-out" && r.Method == http.MethodPost:
		clearSession(w, g.site.Secure)
		writeJSON(w, http.StatusOK, map[string]bool{"signed_in": false})
	case path == "/gateway/wake" && r.Method == http.MethodPost:
		g.serveWake(w, r)
	case proxied(r.Method, path):
		if !g.cfg.Auth.SignedIn(r) {
			writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "signed_out"})
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxProxyBody)
		// Replies stream for minutes; lift the server's write timeout.
		_ = http.NewResponseController(w).SetWriteDeadline(time.Time{})
		h.Set("Cache-Control", "no-store")
		g.proxy.ServeHTTP(w, r)
	default:
		if r.Method == http.MethodGet || r.Method == http.MethodHead {
			if g.static.serve(w, r, strings.TrimPrefix(path, "/")) {
				return
			}
		}
		http.NotFound(w, r)
	}
}

// laptopOnly are tool groups and admin surfaces that never leave the laptop:
// files on disk, the automated browser, settings, and decision-model admin.
var laptopOnly = map[string]bool{"fs": true, "browser": true, "settings": true, "decision": true}

// proxied is the Studio API surface a phone may use. Tool groups are not
// listed one by one: any group's schema (GET /api/<group>/tools) and call
// (POST /api/<group>/call) endpoints pass, so new tool groups reach the phone
// without a gateway change, unless the group is laptop-only.
func proxied(method, path string) bool {
	switch path {
	case "/api/status", "/v1/models":
		return method == http.MethodGet
	case "/api/diagnostics/client", "/api/model/load", "/api/model/unload", "/v1/chat/completions":
		return method == http.MethodPost
	}
	rest, ok := strings.CutPrefix(path, "/api/")
	if !ok {
		return false
	}
	group, sub, _ := strings.Cut(rest, "/")
	if !toolGroup.MatchString(group) || laptopOnly[group] {
		return false
	}
	switch {
	case sub == "tools":
		return method == http.MethodGet
	case sub == "call":
		return method == http.MethodPost
	}
	// Feature APIs the phone app uses directly beyond tool calls.
	switch group {
	case "memory", "journal", "notepad", "voice", "threads", "extensions":
		return true
	case "applets":
		if method == http.MethodGet {
			return strings.HasPrefix(sub, "preset/") || sub == "presets" || sub == "actions"
		}
		if method == http.MethodPost {
			return strings.HasPrefix(sub, "actions/") && strings.HasSuffix(sub, "/run")
		}
		return false
	}
	return false
}

var toolGroup = regexp.MustCompile(`^[a-z][a-z0-9_-]{0,31}$`)

func (g *Gateway) serveShell(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "Method not allowed.", http.StatusMethodNotAllowed)
		return
	}
	nonce := rand.Text()
	h := w.Header()
	h.Set("Content-Type", "text/html; charset=utf-8")
	h.Set("Cache-Control", "no-cache")
	// Applets render in sandboxed srcdoc frames and need inline script there.
	h.Set("Content-Security-Policy", "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' 'nonce-"+nonce+"'; "+
		"style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "+
		"frame-src 'self' about: data:; manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
	if err := shell.Execute(w, struct{ Nonce, Version string }{nonce, g.cfg.Version}); err != nil {
		diagnostics.Failure("gateway", "render_shell", err)
	}
}

func (g *Gateway) serveHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	signed := g.cfg.Auth.SignedIn(r)
	res := domain.GatewayHealth{SignedIn: signed, Version: g.cfg.Version}
	if signed {
		res.Backend = g.health.up(r.Context())
	}
	writeJSON(w, http.StatusOK, res)
}

func (g *Gateway) servePair(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Code string `json:"code"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1024)).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "bad_request"})
		return
	}
	switch status := g.cfg.Auth.Check(domain.NormalizePairingCode(req.Code)); status {
	case http.StatusOK:
		setSession(w, g.cfg.Auth, g.site.Secure)
		writeJSON(w, http.StatusOK, map[string]bool{"signed_in": true})
	case http.StatusTooManyRequests:
		w.Header().Set("Retry-After", "60")
		writeJSON(w, status, map[string]string{"error": "rate_limited"})
	default:
		writeJSON(w, status, map[string]string{"error": "wrong_code"})
	}
}

func (g *Gateway) serveWake(w http.ResponseWriter, r *http.Request) {
	if !g.cfg.Auth.SignedIn(r) {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "signed_out"})
		return
	}
	if g.cfg.Wake == nil {
		writeJSON(w, http.StatusNotImplemented, map[string]string{"error": "wake_unsupported"})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 90*time.Second)
	defer cancel()
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(100 * time.Second))
	if err := g.cfg.Wake(ctx); err != nil {
		diagnostics.Failure("gateway", "wake", err)
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "wake_failed"})
		return
	}
	g.health.invalidate()
	writeJSON(w, http.StatusOK, map[string]bool{"backend": true})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// ---- Backend health ---------------------------------------------------------

type healthCache struct {
	url string
	mu  sync.Mutex
	at  time.Time
	ok  bool
}

var (
	healthMu  sync.Mutex
	healthFor = map[string]*healthCache{}
)

func sharedHealth(backendURL string) *healthCache {
	healthMu.Lock()
	defer healthMu.Unlock()
	if h, ok := healthFor[backendURL]; ok {
		return h
	}
	h := &healthCache{url: strings.TrimRight(backendURL, "/") + "/api/status"}
	healthFor[backendURL] = h
	return h
}

func (h *healthCache) invalidate() {
	h.mu.Lock()
	h.at = time.Time{}
	h.mu.Unlock()
}

// up reports whether Studio answers, caching the answer for a second so a
// room full of polling phones costs one probe.
func (h *healthCache) up(ctx context.Context) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	if time.Since(h.at) < time.Second {
		return h.ok
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, h.url, nil)
	ok := false
	if err == nil {
		if res, err := http.DefaultClient.Do(req); err == nil {
			_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 1<<20))
			res.Body.Close()
			ok = res.StatusCode == http.StatusOK
		}
	}
	h.at, h.ok = time.Now(), ok
	return ok
}

// ---- Static assets ----------------------------------------------------------

// Embedded install assets, and built files read from the asset directory.
var embedded = map[string]string{
	"manifest.webmanifest": "application/manifest+json",
	"icon-192.png":         "image/png",
	"icon-512.png":         "image/png",
}
var built = map[string]string{
	"mobile.wasm":    "application/wasm",
	"mobile.css":     "text/css; charset=utf-8",
	"tokens.css":     "text/css; charset=utf-8", // design tokens (docs/design-tokens.md)
	"app.css":        "text/css; charset=utf-8", // Studio design system (transcript, Markdown, menus)
	"agent-icon.png": "image/png",               // the mascot
	"wasm_exec.js":   "text/javascript; charset=utf-8",
}

type cachedFile struct {
	mod      time.Time
	size     int64
	raw, gz  []byte
	mimeType string
}

type assetCache struct {
	dir   string
	mu    sync.Mutex
	files map[string]*cachedFile
}

var (
	assetsMu  sync.Mutex
	assetsFor = map[string]*assetCache{}
)

func sharedAssets(dir string) *assetCache {
	assetsMu.Lock()
	defer assetsMu.Unlock()
	if a, ok := assetsFor[dir]; ok {
		return a
	}
	a := &assetCache{dir: dir, files: map[string]*cachedFile{}}
	assetsFor[dir] = a
	return a
}

// serve answers name from the embedded set or the built asset directory,
// gzip-compressed when the phone accepts it (the WASM shrinks roughly 4×).
func (a *assetCache) serve(w http.ResponseWriter, r *http.Request, name string) bool {
	var f *cachedFile
	if mimeType, ok := embedded[name]; ok {
		raw, err := assets.ReadFile("assets/" + name)
		if err != nil {
			return false
		}
		f = &cachedFile{raw: raw, mimeType: mimeType}
	} else if mimeType, ok := built[name]; ok {
		var err error
		if f, err = a.load(name, mimeType); err != nil {
			return false
		}
	} else {
		return false
	}
	h := w.Header()
	h.Set("Content-Type", f.mimeType)
	h.Set("Cache-Control", "no-cache") // revalidate: a rebuilt app must reach phones
	h.Set("Vary", "Accept-Encoding")
	body := f.raw
	if f.gz != nil && strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
		h.Set("Content-Encoding", "gzip")
		// The splash shows real download progress: it counts decoded bytes.
		h.Set("X-Decoded-Length", strconv.Itoa(len(f.raw)))
		body = f.gz
	}
	http.ServeContent(w, r, name, f.mod, bytes.NewReader(body))
	return true
}

func (a *assetCache) load(name, mimeType string) (*cachedFile, error) {
	path := filepath.Join(a.dir, name)
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if f, ok := a.files[name]; ok && f.mod.Equal(info.ModTime()) && f.size == info.Size() {
		return f, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	f := &cachedFile{mod: info.ModTime(), size: info.Size(), raw: raw, mimeType: mimeType}
	var buf bytes.Buffer
	if zw, err := gzip.NewWriterLevel(&buf, gzip.BestCompression); err == nil {
		_, _ = zw.Write(raw)
		if zw.Close() == nil && buf.Len() < len(raw) {
			f.gz = buf.Bytes()
		}
	}
	a.files[name] = f
	return f, nil
}
