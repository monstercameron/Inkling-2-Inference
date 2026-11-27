// Inkling Remote serves the standalone phone app and its authenticated API
// gateway (internal/remote) on loopback. An optional outbound SSH reverse
// forward connects that listener to a TLS reverse proxy on the user's VPS.
package main

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"html/template"
	"math/big"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"inkling-studio/internal/backend"
	"inkling-studio/internal/diagnostics"
	"inkling-studio/internal/remote"
)

const setupAddr = "127.0.0.1:8299"
const chatAddr = "127.0.0.1:8300"
const forward = "127.0.0.1:18300:" + chatAddr

type config struct {
	Domain     string
	SSHHost    string
	Identity   string
	Code       string
	SessionKey string
}

var hostPattern = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9.-]*$`)
var phoneCodePattern = regexp.MustCompile(`^[0-9]{8}$`)

func readConfig() (config, error) {
	var c config
	dir, err := os.UserConfigDir()
	if err != nil {
		return c, err
	}
	return loadConfig(filepath.Join(dir, "Inkling Studio", "remote-host.json"))
}

func loadConfig(path string) (config, error) {
	var c config
	raw, err := os.ReadFile(path)
	if err != nil {
		return c, fmt.Errorf("prepare the laptop with remote/prepare.py: %w", err)
	}
	if err = json.Unmarshal(raw, &c); err != nil {
		return c, err
	}
	if !hostPattern.MatchString(c.Domain) || !hostPattern.MatchString(c.SSHHost) || !filepath.IsAbs(c.Identity) {
		return c, errors.New("invalid remote-host configuration")
	}
	if c.SessionKey == "" && len(c.Code) >= 24 {
		n, err := rand.Int(rand.Reader, big.NewInt(100000000))
		if err != nil {
			return c, err
		}
		c.Code = fmt.Sprintf("%08d", n)
		c.SessionKey = rand.Text()
		file, err := os.CreateTemp(filepath.Dir(path), ".remote-host-*.tmp")
		if err != nil {
			return c, err
		}
		defer os.Remove(file.Name())
		err = json.NewEncoder(file).Encode(c)
		closeErr := file.Close()
		if err = errors.Join(err, closeErr); err != nil {
			return c, err
		}
		if err = os.Rename(file.Name(), path); err != nil {
			return c, err
		}
	}
	if !phoneCodePattern.MatchString(c.Code) || len(c.SessionKey) < 24 {
		return c, errors.New("invalid phone credentials")
	}
	return c, nil
}

var setupPage = template.Must(template.New("setup").Parse(`<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Inkling Remote setup</title>
</head><body><main><h1>Inkling Remote</h1>
{{if .Connect}}<p>SSH connection mode is enabled. Once the VPS is configured, open <strong>https://{{.Domain}}</strong> on your phone.</p>
{{else}}<p>Local preview is running. The planned phone address is <strong>{{.Domain}}</strong>. The SSH tunnel is off.</p>{{end}}
<p><a href="http://127.0.0.1:8300/">Open the phone app on this laptop</a></p>
<details><summary>Show phone sign-in code</summary><p><code>{{.Code}}</code></p></details>
<p>After deployment, open the phone address in Android Chrome and choose Add to Home screen → Install.</p>
</main></body></html>`))

func tunnel(ctx context.Context, c config) {
	for ctx.Err() == nil {
		cmd := exec.CommandContext(ctx, "ssh", "-F", "none", "-nNT", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
			"-o", "StrictHostKeyChecking=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10",
			"-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", "-i", c.Identity,
			"-R", forward, "inkling-tunnel@"+c.SSHHost)
		cmd.Stderr = os.Stderr
		err := runSSH(cmd)
		if ctx.Err() != nil {
			return
		}
		diagnostics.Emit("WARNING", "gateway", "tunnel.closed", "SSH tunnel closed. Reconnecting in ten seconds.", err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(10 * time.Second):
		}
	}
}

func run(ctx context.Context, connect bool) error {
	setupListener, err := net.Listen("tcp4", setupAddr)
	if err != nil {
		return err
	}
	defer setupListener.Close()
	c, err := readConfig()
	if err != nil {
		return err
	}
	root, err := backend.FindProjectRoot()
	if err != nil {
		return err
	}
	if err := os.Setenv("INKLING_HOST", backend.DefaultHost); err != nil {
		return err
	}
	chatListener, err := net.Listen("tcp4", chatAddr)
	if err != nil {
		return err
	}
	defer chatListener.Close()
	setup := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Host != setupAddr || r.URL.Path != "/" || r.Method != http.MethodGet {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Referrer-Policy", "no-referrer")
		w.Header().Set("Content-Security-Policy", "default-src 'none'; base-uri 'none'; frame-ancestors 'none'")
		w.Header().Set("X-Inkling-Remote", "setup")
		if connect {
			w.Header().Set("X-Inkling-Mode", "tunnel")
		} else {
			w.Header().Set("X-Inkling-Mode", "local")
		}
		_ = setupPage.Execute(w, struct {
			Domain, Code string
			Connect      bool
		}{c.Domain, c.Code, connect})
	})
	supervisor := backend.NewSupervisor(root, backend.DefaultURL)
	cfg := remote.Config{
		Auth:       remote.NewAuth(c.Code, c.SessionKey),
		BackendURL: backend.DefaultURL,
		AssetDir:   filepath.Join(root, "gwc_assets", "dist"),
		Wake: func(ctx context.Context) error {
			_, err := supervisor.EnsureRunning(ctx)
			return err
		},
		Version: version(root),
	}
	// The same app answers on loopback (laptop preview, LAN proxy upstream)
	// and on the phone domain (VPS tunnel and LAN proxy, which sends it).
	local, err := remote.New(cfg, remote.Site{Host: chatAddr})
	if err != nil {
		return err
	}
	public, err := remote.New(cfg, remote.Site{Host: c.Domain, Secure: true})
	if err != nil {
		return err
	}
	phone := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Host == chatAddr {
			local.ServeHTTP(w, r)
			return
		}
		public.ServeHTTP(w, r)
	})
	// No WriteTimeout: proxied replies stream for minutes; the gateway sets
	// per-request deadlines where it needs them.
	setupServer := &http.Server{Handler: diagnostics.Trace("gateway", setup), ReadHeaderTimeout: 10 * time.Second, WriteTimeout: 30 * time.Second, IdleTimeout: time.Minute, MaxHeaderBytes: 16384}
	chatServer := &http.Server{Handler: diagnostics.Trace("gateway", phone), ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 2 * time.Minute, IdleTimeout: 2 * time.Minute, MaxHeaderBytes: 16384}
	defer setupServer.Close()
	defer chatServer.Close()
	result := make(chan error, 2)
	go func() { result <- setupServer.Serve(setupListener) }()
	go func() { result <- chatServer.Serve(chatListener) }()
	if connect {
		go tunnel(ctx, c)
	}
	diagnostics.Emit("INFO", "gateway", "gateway.ready", "Remote gateway is listening.", nil)
	select {
	case <-ctx.Done():
		return nil
	case err := <-result:
		return err
	}
}

// version reads the repository's VERSION file for the app's about screen.
func version(root string) string {
	raw, err := os.ReadFile(filepath.Join(root, "VERSION"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}

func main() { os.Exit(startRemote()) }

func startRemote() int {
	root, _ := backend.FindProjectRoot()
	defer diagnostics.Start(root, "gateway")()
	connect := flag.Bool("connect", false, "enable the outbound tunnel to the configured VPS")
	flag.Parse()
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if err := run(ctx, *connect); err != nil {
		diagnostics.Failure("gateway", "startup", err)
		return 1
	}
	return 0
}
