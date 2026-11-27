// Package backend supervises the local Inkling Studio FastAPI server and
// provides typed control calls and reverse-proxy routing for both the native
// Windows desktop + system tray host and the standalone GWC web server.
package backend

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

const (
	DefaultBindHost = "0.0.0.0"
	DefaultHost     = "127.0.0.1"
	DefaultPort     = 8297
	DefaultURL      = "http://127.0.0.1:8297"
)

var (
	lanIPCacheMu sync.RWMutex
	lanIPCacheAt time.Time
	lanIPCache   []string
)

// LANIPs returns active non-loopback IPv4 LAN addresses for this machine (30s TTL cache).
func LANIPs() []string {
	lanIPCacheMu.RLock()
	if !lanIPCacheAt.IsZero() && time.Since(lanIPCacheAt) < 30*time.Second {
		out := append([]string(nil), lanIPCache...)
		lanIPCacheMu.RUnlock()
		return out
	}
	lanIPCacheMu.RUnlock()

	var ips []string
	seen := map[string]struct{}{}
	if conn, err := net.Dial("udp", "192.0.2.1:80"); err == nil {
		if udpAddr, ok := conn.LocalAddr().(*net.UDPAddr); ok {
			if ip4 := udpAddr.IP.To4(); ip4 != nil && !ip4.IsLoopback() && !ip4.IsLinkLocalUnicast() {
				s := ip4.String()
				seen[s] = struct{}{}
				ips = append(ips, s)
			}
		}
		_ = conn.Close()
	}
	ifaces, err := net.Interfaces()
	if err != nil {
		return ips
	}
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, a := range addrs {
			var ip net.IP
			switch v := a.(type) {
			case *net.IPNet:
				ip = v.IP
			case *net.IPAddr:
				ip = v.IP
			}
			ip4 := ip.To4()
			if ip4 == nil || ip4.IsLoopback() || ip4.IsLinkLocalUnicast() {
				continue
			}
			s := ip4.String()
			if _, ok := seen[s]; !ok {
				seen[s] = struct{}{}
				ips = append(ips, s)
			}
		}
	}
	lanIPCacheMu.Lock()
	lanIPCache = append([]string(nil), ips...)
	lanIPCacheAt = time.Now()
	lanIPCacheMu.Unlock()
	return ips
}

// GPUMemory reflects the GPU allocation metrics reported by /api/status.
type GPUMemory struct {
	AllocatedGiB float64 `json:"allocated_gib"`
	ReservedGiB  float64 `json:"reserved_gib"`
	DedicatedGiB float64 `json:"dedicated_gib"`
	BudgetGiB    float64 `json:"budget_gib"`
}

// StatusSnapshot holds the subset of /api/status used by the tray menu and host.
type StatusSnapshot struct {
	State     string     `json:"state"`
	Error     *string    `json:"error"`
	GPUMemory *GPUMemory `json:"gpu_memory"`
	Voice     struct {
		STT struct {
			Available bool   `json:"available"`
			State     string `json:"state"`
		} `json:"stt"`
		TTS struct {
			Available bool   `json:"available"`
			Engine    string `json:"engine"`
			State     string `json:"state"`
		} `json:"tts"`
	} `json:"voice"`
	Search struct {
		Available bool   `json:"available"`
		Provider  string `json:"provider"`
	} `json:"search"`
}

// Supervisor manages the lifecycle of the local Inkling Studio Python server.
type Supervisor struct {
	BaseURL     string
	ProjectRoot string

	mu    sync.Mutex
	cmd   *exec.Cmd
	owned bool
	http  *http.Client
}

// FindProjectRoot locates the Inkling Studio directory containing inkling_server/app.py.
func FindProjectRoot() (string, error) {
	candidates := []string{}
	if envRoot := strings.TrimSpace(os.Getenv("INKLING_ROOT")); envRoot != "" {
		candidates = append(candidates, envRoot)
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		candidates = append(candidates, dir, filepath.Dir(dir), filepath.Dir(filepath.Dir(dir)))
	}
	if cwd, err := os.Getwd(); err == nil {
		candidates = append(candidates, cwd, filepath.Dir(cwd), filepath.Dir(filepath.Dir(cwd)))
	}
	seen := map[string]struct{}{}
	for _, c := range candidates {
		abs, err := filepath.Abs(c)
		if err != nil {
			continue
		}
		if _, ok := seen[abs]; ok {
			continue
		}
		seen[abs] = struct{}{}
		if info, err := os.Stat(filepath.Join(abs, "inkling_server", "app.py")); err == nil && !info.IsDir() {
			return abs, nil
		}
	}
	return "", errors.New("could not locate Inkling Studio project root (inkling_server/app.py)")
}

func newLowLatencyTransport(disableCompression bool) *http.Transport {
	return &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   3 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       4 * time.Second, // Stay below uvicorn's 5s keep-alive timeout to avoid stale-socket errors on PUT/POST.
		ResponseHeaderTimeout: 0,
		ExpectContinueTimeout: 0,
		DisableCompression:    disableCompression,
	}
}

// NewSupervisor creates a Supervisor targeting DefaultURL (or baseURL if non-empty).
func NewSupervisor(projectRoot, baseURL string) *Supervisor {
	if strings.TrimSpace(baseURL) == "" {
		baseURL = DefaultURL
	}
	return &Supervisor{
		BaseURL:     strings.TrimRight(baseURL, "/"),
		ProjectRoot: projectRoot,
		http: &http.Client{
			Timeout:   4 * time.Second,
			Transport: newLowLatencyTransport(false),
		},
	}
}

func (s *Supervisor) pythonBinary() string {
	if runtime.GOOS == "windows" {
		venvPy := filepath.Join(s.ProjectRoot, ".venv", "Scripts", "python.exe")
		if _, err := os.Stat(venvPy); err == nil {
			return venvPy
		}
		return "python.exe"
	}
	venvPy := filepath.Join(s.ProjectRoot, ".venv", "bin", "python")
	if _, err := os.Stat(venvPy); err == nil {
		return venvPy
	}
	return "python3"
}

// IsRunning returns true if an Inkling Studio server is answering at BaseURL.
func (s *Supervisor) IsRunning() bool {
	ctx, cancel := context.WithTimeout(context.Background(), 1500*time.Millisecond)
	defer cancel()
	st, err := s.FetchStatus(ctx)
	if err != nil {
		return false
	}
	switch st.State {
	case "unloaded", "loading", "loaded", "unloading", "error":
		return true
	default:
		return false
	}
}

// EnsureRunning reuses a live server or launches uvicorn silently in the background.
func (s *Supervisor) EnsureRunning(ctx context.Context) (bool, error) {
	if s.IsRunning() {
		return false, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.IsRunning() {
		return false, nil
	}
	if s.ProjectRoot == "" {
		root, err := FindProjectRoot()
		if err != nil {
			return false, err
		}
		s.ProjectRoot = root
	}
	logDir := filepath.Join(s.ProjectRoot, "logs")
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return false, fmt.Errorf("create logs dir: %w", err)
	}
	logFile, err := os.OpenFile(filepath.Join(logDir, "server.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return false, fmt.Errorf("open server.log: %w", err)
	}

	u, err := url.Parse(s.BaseURL)
	if err != nil {
		logFile.Close()
		return false, fmt.Errorf("invalid backend url: %w", err)
	}
	bindHost := DefaultBindHost
	if envHost := strings.TrimSpace(os.Getenv("INKLING_HOST")); envHost != "" {
		bindHost = envHost
	}
	port := u.Port()
	if port == "" {
		port = fmt.Sprintf("%d", DefaultPort)
	}

	cmd := exec.Command(
		s.pythonBinary(),
		"-m", "uvicorn", "inkling_server.app:app",
		"--host", bindHost,
		"--port", port,
		"--no-access-log",
	)
	cmd.Dir = s.ProjectRoot
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	configureDetachedProcess(cmd)

	if err := cmd.Start(); err != nil {
		logFile.Close()
		return false, fmt.Errorf("start inkling server: %w", err)
	}
	s.cmd = cmd
	s.owned = true

	// Reap the process asynchronously when it exits so we never leave zombies.
	go func(c *exec.Cmd, f *os.File) {
		_ = c.Wait()
		_ = f.Close()
		s.mu.Lock()
		if s.cmd == c {
			s.cmd = nil
			s.owned = false
		}
		s.mu.Unlock()
	}(cmd, logFile)

	deadline := time.Now().Add(35 * time.Second)
	for time.Now().Before(deadline) {
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		if s.IsRunning() {
			return true, nil
		}
		if cmd.ProcessState != nil && cmd.ProcessState.Exited() {
			return false, fmt.Errorf("inkling server exited during startup; check %s", filepath.Join(logDir, "server.log"))
		}
		time.Sleep(100 * time.Millisecond)
	}
	return false, fmt.Errorf("inkling server did not become ready within 35s; check %s", filepath.Join(logDir, "server.log"))
}

// FetchStatus reads /api/status from the local Inkling Studio server.
func (s *Supervisor) FetchStatus(ctx context.Context) (StatusSnapshot, error) {
	var snap StatusSnapshot
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.BaseURL+"/api/status", nil)
	if err != nil {
		return snap, err
	}
	resp, err := s.http.Do(req)
	if err != nil {
		return snap, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return snap, fmt.Errorf("status HTTP %d", resp.StatusCode)
	}
	if err := json.NewDecoder(resp.Body).Decode(&snap); err != nil {
		return snap, err
	}
	return snap, nil
}

func (s *Supervisor) postJSON(ctx context.Context, path string, body any, timeout time.Duration) error {
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.BaseURL+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Origin", s.BaseURL)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: timeout, Transport: s.http.Transport}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("%s failed (%d): %s", path, resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	return nil
}

// LoadModel asks the backend to load Inkling 2 Mini onto GPU.
func (s *Supervisor) LoadModel(ctx context.Context) error {
	return s.postJSON(ctx, "/api/model/load", map[string]any{}, 10*time.Minute)
}

// UnloadModel asks the backend to release Inkling 2 Mini from GPU memory.
func (s *Supervisor) UnloadModel(ctx context.Context) error {
	return s.postJSON(ctx, "/api/model/unload", map[string]any{}, 30*time.Second)
}

// WarmVoice preloads Nemotron ASR and the active TTS engine (default MagpieTTS).
func (s *Supervisor) WarmVoice(ctx context.Context) error {
	if err := s.postJSON(ctx, "/api/voice/stt/load", map[string]any{}, 2*time.Minute); err != nil {
		return err
	}
	return s.postJSON(ctx, "/api/voice/tts/load", map[string]any{"engine": "magpie"}, 2*time.Minute)
}

// UnloadVoice releases STT and TTS engines from memory.
func (s *Supervisor) UnloadVoice(ctx context.Context) error {
	return s.postJSON(ctx, "/api/voice/unload", map[string]any{"target": "all"}, 30*time.Second)
}

// StopIfOwned cleanly unloads and stops the uvicorn server if this process started it.
func (s *Supervisor) StopIfOwned(ctx context.Context) {
	s.mu.Lock()
	owned := s.owned
	cmd := s.cmd
	s.mu.Unlock()
	if !owned || cmd == nil || cmd.Process == nil {
		return
	}
	unloadCtx, cancel := context.WithTimeout(ctx, 8*time.Second)
	_ = s.UnloadModel(unloadCtx)
	_ = s.UnloadVoice(unloadCtx)
	cancel()
	_ = cmd.Process.Kill()
}

// Restart stops an owned server (if any) and starts a fresh backend instance.
func (s *Supervisor) Restart(ctx context.Context) error {
	s.StopIfOwned(ctx)
	time.Sleep(400 * time.Millisecond)
	_, err := s.EnsureRunning(ctx)
	return err
}

// ProxyHandler returns an HTTP reverse proxy targeting the local Inkling Studio server.
// Rewrites Origin to the backend origin so local CSRF checks succeed seamlessly.
func (s *Supervisor) ProxyHandler() http.Handler {
	target, err := url.Parse(s.BaseURL)
	if err != nil {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "invalid backend URL", http.StatusBadGateway)
		})
	}
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxy.Transport = newLowLatencyTransport(true)
	origDirector := proxy.Director
	proxy.Director = func(req *http.Request) {
		origDirector(req)
		req.Host = target.Host
		if origin := req.Header.Get("Origin"); origin != "" {
			if ou, oerr := url.Parse(origin); oerr == nil {
				h := strings.ToLower(ou.Hostname())
				if h == "127.0.0.1" || h == "localhost" || h == "::1" {
					req.Header.Set("Origin", s.BaseURL)
				}
			}
		}
	}
	// Negative FlushInterval flushes every SSE chunk immediately with zero buffering delay.
	proxy.FlushInterval = -1
	return proxy
}
