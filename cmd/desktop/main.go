// Native Windows Desktop + Notification Area System Tray process for Inkling Studio.
//
// Hosts the shared GoWebComponents v8 WebAssembly UI inside a native Edge WebView2
// window, automatically starts/supervises the local Inkling Studio inference server
// silently in the background, and stays alive in the Windows notification area tray
// when the window is closed so you can reopen Inkling Studio in one click.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"sync/atomic"
	"time"

	"github.com/wailsapp/wails/v3/pkg/application"
	"github.com/wailsapp/wails/v3/pkg/events"

	gwcassets "inkling-studio/gwc_assets"
	"inkling-studio/internal/backend"
	"inkling-studio/internal/webhost"
)

func openInBrowser(targetURL string) {
	switch runtime.GOOS {
	case "windows":
		_ = exec.Command("rundll32", "url.dll,FileProtocolHandler", targetURL).Start()
	case "darwin":
		_ = exec.Command("open", targetURL).Start()
	default:
		_ = exec.Command("xdg-open", targetURL).Start()
	}
}

func loadTrayIcons() (iconPNG []byte, iconICO []byte) {
	iconPNG, _ = fs.ReadFile(gwcassets.Dist, "dist/agent-icon.png")
	iconICO, _ = fs.ReadFile(gwcassets.Dist, "dist/inkling-studio.ico")
	if len(iconPNG) == 0 {
		iconPNG = iconICO
	}
	return iconPNG, iconICO
}

type smokeReport struct {
	OK          bool   `json:"ok"`
	Mode        string `json:"mode"`
	TrayActive  bool   `json:"tray_active"`
	LocalURL    string `json:"local_url"`
	WasmBytes   int    `json:"wasm_bytes"`
	IconBytes   int    `json:"icon_bytes"`
	BackendUp   bool   `json:"backend_up"`
	Error       string `json:"error,omitempty"`
}

func runSmokeTest(localURL string, sup *backend.Supervisor) int {
	rep := smokeReport{
		Mode:       "desktop",
		TrayActive: true,
		LocalURL:   localURL,
		BackendUp:  sup.IsRunning(),
	}
	wasmData, err := fs.ReadFile(gwcassets.Dist, "dist/app.wasm")
	if err != nil || len(wasmData) < 1024 {
		rep.Error = "embedded dist/app.wasm missing or empty"
		_ = json.NewEncoder(os.Stdout).Encode(rep)
		return 1
	}
	rep.WasmBytes = len(wasmData)

	iconPNG, _ := loadTrayIcons()
	if len(iconPNG) == 0 {
		rep.Error = "embedded tray icon missing"
		_ = json.NewEncoder(os.Stdout).Encode(rep)
		return 1
	}
	rep.IconBytes = len(iconPNG)

	resp, err := http.Get(localURL + "/_gwc/runtime")
	if err != nil {
		rep.Error = "local GWC server unreachable: " + err.Error()
		_ = json.NewEncoder(os.Stdout).Encode(rep)
		return 1
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		rep.Error = fmt.Sprintf("/_gwc/runtime HTTP %d", resp.StatusCode)
		_ = json.NewEncoder(os.Stdout).Encode(rep)
		return 1
	}

	wasmResp, err := http.Get(localURL + "/app.wasm")
	if err != nil {
		rep.Error = "failed to fetch /app.wasm: " + err.Error()
		_ = json.NewEncoder(os.Stdout).Encode(rep)
		return 1
	}
	wasmResp.Body.Close()
	if wasmResp.StatusCode != http.StatusOK {
		rep.Error = fmt.Sprintf("/app.wasm HTTP %d", wasmResp.StatusCode)
		_ = json.NewEncoder(os.Stdout).Encode(rep)
		return 1
	}

	rep.OK = true
	_ = json.NewEncoder(os.Stdout).Encode(rep)
	return 0
}

func main() {
	trayOnly := flag.Bool("tray-only", false, "Start minimized in the Windows notification area tray")
	lanAddr := flag.String("lan-addr", "0.0.0.0:8298", "Bind address for LAN-accessible GWC web server (empty for localhost-only ephemeral port)")
	backendURL := flag.String("backend", backend.DefaultURL, "Local Inkling Studio FastAPI backend URL")
	smoke := flag.Bool("smoke-test", false, "Verify embedded GoWebComponents desktop bundle and exit with JSON")
	noStartBackend := flag.Bool("no-start-backend", false, "Do not auto-start the local Python inference server")
	flag.Parse()

	root, _ := backend.FindProjectRoot()
	sup := backend.NewSupervisor(root, *backendURL)

	// Listen on LAN (default 0.0.0.0:8298) when enabled, falling back cleanly to 127.0.0.1:0
	// if another instance already holds port 8298. WebView2 loads http://127.0.0.1:<port>/
	// so mic, AudioWorklet wake word, WebSockets, and SSE run in a W3C Secure Context.
	var ln net.Listener
	var err error
	lanExposed := false
	if !*smoke && *lanAddr != "" {
		if l, lerr := net.Listen("tcp", *lanAddr); lerr == nil {
			ln = l
			lanExposed = true
		}
	}
	if ln == nil {
		ln, err = net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			fmt.Fprintf(os.Stderr, "listen failed: %v\n", err)
			os.Exit(1)
		}
	}
	port := ln.Addr().(*net.TCPAddr).Port
	localURL := fmt.Sprintf("http://127.0.0.1:%d", port)
	lanPort := 0
	if lanExposed {
		lanPort = port
	}
	httpSrv := &http.Server{
		Handler: webhost.NewHandler(sup, "desktop", true, lanPort),
	}
	go func() {
		_ = httpSrv.Serve(ln)
	}()
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(ctx)
	}()

	if *smoke {
		os.Exit(runSmokeTest(localURL, sup))
	}

	// Ensure the local Inkling Studio inference backend is running in the background.
	if !*noStartBackend {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
			defer cancel()
			_, _ = sup.EnsureRunning(ctx)
		}()
	}

	iconPNG, iconICO := loadTrayIcons()
	var quitting atomic.Bool

	app := application.New(application.Options{
		Name:        "Inkling Studio",
		Description: "Local Inkling 2 Mini AI Studio (GoWebComponents v8 Desktop + System Tray)",
		Icon:        iconPNG,
		Windows: application.WindowsOptions{
			DisableQuitOnLastWindowClosed: true,
		},
	})

	mainWin := app.Window.NewWithOptions(application.WebviewWindowOptions{
		Name:             "inkling-main",
		Title:            "Inkling Studio · GoWebComponents",
		Width:            1360,
		Height:           880,
		MinWidth:         760,
		MinHeight:        540,
		X:                90,
		Y:                60,
		InitialPosition:  application.WindowXY,
		URL:              localURL + "/",
		Hidden:           *trayOnly,
		BackgroundColour: application.NewRGBA(8, 19, 31, 255),
	})

	// Closing the window hides Inkling Studio to the Windows notification area tray
	// instead of terminating the background process.
	mainWin.RegisterHook(events.Common.WindowClosing, func(e *application.WindowEvent) {
		if quitting.Load() {
			return
		}
		e.Cancel()
		mainWin.Hide()
	})

	showWindow := func() {
		mainWin.Show()
		mainWin.Restore()
		mainWin.Focus()
	}
	toggleWindow := func() {
		if mainWin.IsVisible() {
			mainWin.Hide()
		} else {
			showWindow()
		}
	}

	// Configure Windows notification area System Tray icon + live menu.
	tray := app.SystemTray.New()
	trayIcon := iconPNG
	if len(trayIcon) == 0 {
		trayIcon = iconICO
	}
	if len(trayIcon) > 0 {
		tray.SetIcon(trayIcon)
		tray.SetDarkModeIcon(trayIcon)
	}
	tray.SetTooltip("Inkling Studio — Local AI")
	tray.OnClick(toggleWindow)
	tray.OnDoubleClick(showWindow)

	menu := application.NewMenu()
	statusItem := menu.Add("Status: Starting backend…")
	statusItem.SetEnabled(false)
	menu.AddSeparator()
	menu.Add("Show / Hide Inkling Studio").OnClick(func(_ *application.Context) {
		toggleWindow()
	})
	menu.Add("Open GWC Web App in Browser").OnClick(func(_ *application.Context) {
		openInBrowser(localURL + "/")
	})
	if lanIPs := backend.LANIPs(); len(lanIPs) > 0 && lanPort > 0 {
		lanURL := fmt.Sprintf("http://%s:%d/", lanIPs[0], lanPort)
		menu.Add(fmt.Sprintf("Open LAN URL (%s)", lanURL)).OnClick(func(_ *application.Context) {
			openInBrowser(lanURL)
		})
	}
	menu.AddSeparator()
	menu.Add("Load Inkling 2 Mini (GPU)").OnClick(func(_ *application.Context) {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
			defer cancel()
			_, _ = sup.EnsureRunning(ctx)
			_ = sup.LoadModel(ctx)
		}()
	})
	menu.Add("Unload Model (Free VRAM)").OnClick(func(_ *application.Context) {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			_ = sup.UnloadModel(ctx)
		}()
	})
	menu.Add("Warm Voice (Nemotron ASR + MagpieTTS)").OnClick(func(_ *application.Context) {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
			defer cancel()
			_, _ = sup.EnsureRunning(ctx)
			_ = sup.WarmVoice(ctx)
		}()
	})
	menu.Add("Unload Voice Engines").OnClick(func(_ *application.Context) {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			_ = sup.UnloadVoice(ctx)
		}()
	})
	menu.AddSeparator()
	menu.Add("Restart Backend Server").OnClick(func(_ *application.Context) {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
			defer cancel()
			_ = sup.Restart(ctx)
		}()
	})
	menu.Add("Quit Inkling Studio").OnClick(func(_ *application.Context) {
		quitting.Store(true)
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			sup.StopIfOwned(ctx)
			tray.Destroy()
			app.Quit()
		}()
	})
	tray.SetMenu(menu)

	// Periodically refresh the tray tooltip and status label from /api/status (only update Win32 menu on change).
	go func() {
		ticker := time.NewTicker(3 * time.Second)
		defer ticker.Stop()
		lastLabel, lastTip := "", ""
		for range ticker.C {
			if quitting.Load() {
				return
			}
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			st, err := sup.FetchStatus(ctx)
			cancel()
			label := "Status: Backend offline"
			tip := "Inkling Studio — Starting…"
			if err == nil {
				switch st.State {
				case "loaded":
					if st.GPUMemory != nil {
						label = fmt.Sprintf("Status: Ready (%.1f/%.0f GiB)", st.GPUMemory.AllocatedGiB, st.GPUMemory.DedicatedGiB)
					} else {
						label = "Status: Inkling Ready"
					}
					tip = "Inkling Studio — Ready"
				case "loading":
					label = "Status: Loading Inkling 2 Mini…"
					tip = "Inkling Studio — Loading model…"
				case "unloaded":
					label = "Status: Server Ready (Model Unloaded)"
					tip = "Inkling Studio — Ready (click to open)"
				default:
					label = "Status: " + st.State
					tip = "Inkling Studio — " + st.State
				}
			}
			if label == lastLabel && tip == lastTip {
				continue
			}
			lastLabel, lastTip = label, tip
			l, tp := label, tip
			application.InvokeAsync(func() {
				statusItem.SetLabel(l)
				tray.SetTooltip(tp)
				menu.Update()
			})
		}
	}()

	if err := app.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "Inkling Studio desktop host failed: %v\n", err)
		os.Exit(1)
	}
}
