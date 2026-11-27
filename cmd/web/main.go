// Standalone GoWebComponents v8 web host for Inkling Studio.
// Ensures the local Inkling Studio inference backend is running and serves the
// compiled GWC WebAssembly frontend over HTTP.
package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"inkling-studio/internal/backend"
	"inkling-studio/internal/diagnostics"
	"inkling-studio/internal/pyhost"
	"inkling-studio/internal/webhost"
)

func main() {
	if code, handled := pyhost.MaybeRunSubcommand(os.Args); handled {
		os.Exit(code)
	}
	os.Exit(run())
}

func run() int {
	addr := flag.String("addr", "0.0.0.0:8298", "HTTP listen address for the GWC web server (0.0.0.0 serves on LAN)")
	backendURL := flag.String("backend", backend.DefaultURL, "Local Inkling Studio FastAPI backend URL")
	noStartBackend := flag.Bool("no-start-backend", false, "Do not auto-start the Python inference server")
	externalBackend := flag.Bool("external-backend", false, "Launch the Python backend as an external python.exe subprocess instead of hosting it in-process")
	flag.Parse()

	root, _ := backend.FindProjectRoot()
	defer diagnostics.Start(root, "web")()
	sup := backend.NewSupervisor(root, *backendURL)
	if *externalBackend {
		sup.ExternalOnly = true
	}
	if !*noStartBackend {
		ctx, cancel := context.WithTimeout(context.Background(), 40*time.Second)
		started, err := sup.EnsureRunning(ctx)
		cancel()
		if err != nil {
			diagnostics.Emit("WARNING", "web", "backend.unavailable", "Backend did not become ready. Check the supervisor startup events.", err)
		} else if started {
			if sup.IsEmbedded() {
				diagnostics.Emit("INFO", "web", "backend.started", "Started the embedded in-process Python inference backend.", nil)
			} else {
				diagnostics.Emit("INFO", "web", "backend.started", "Started the inference backend.", nil)
			}
		} else {
			diagnostics.Emit("INFO", "web", "backend.reused", "Connected to the existing inference backend.", nil)
		}
	}

	lanPort := 8298
	if _, portStr, err := net.SplitHostPort(*addr); err == nil {
		if p, err := strconv.Atoi(portStr); err == nil {
			lanPort = p
		}
	}
	srv := &http.Server{
		Addr:    *addr,
		Handler: webhost.NewHandler(sup, "web", false, lanPort),
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sigCh
		ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		sup.StopIfOwned(ctx)
		pyhost.Shutdown()
	}()

	modeLabel := "external backend"
	if sup.IsEmbedded() {
		modeLabel = fmt.Sprintf("single-exe in-process Python, %d embedded modules", pyhost.EmbeddedFileCount())
	}
	fmt.Printf("Inkling Studio (GoWebComponents v8 Web · %s) listening on http://127.0.0.1:%d\n", modeLabel, lanPort)
	for _, ip := range backend.LANIPs() {
		fmt.Printf("  LAN GWC Web:     http://%s:%d\n", ip, lanPort)
		fmt.Printf("  LAN Classic/API: http://%s:8297\n", ip)
	}
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		diagnostics.Failure("web", "listen", err)
		return 1
	}
	return 0
}
