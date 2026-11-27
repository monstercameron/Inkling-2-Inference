// Standalone GoWebComponents v8 web host for Inkling Studio.
// Ensures the local Inkling Studio inference backend is running and serves the
// compiled GWC WebAssembly frontend over HTTP.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"inkling-studio/internal/backend"
	"inkling-studio/internal/webhost"
)

func main() {
	addr := flag.String("addr", "0.0.0.0:8298", "HTTP listen address for the GWC web server (0.0.0.0 serves on LAN)")
	backendURL := flag.String("backend", backend.DefaultURL, "Local Inkling Studio FastAPI backend URL")
	noStartBackend := flag.Bool("no-start-backend", false, "Do not auto-start the Python inference server")
	flag.Parse()

	root, _ := backend.FindProjectRoot()
	sup := backend.NewSupervisor(root, *backendURL)
	if !*noStartBackend {
		ctx, cancel := context.WithTimeout(context.Background(), 40*time.Second)
		started, err := sup.EnsureRunning(ctx)
		cancel()
		if err != nil {
			log.Printf("warning: backend not ready yet: %v", err)
		} else if started {
			log.Printf("started Inkling Studio backend at %s", sup.BaseURL)
		} else {
			log.Printf("reusing running Inkling Studio backend at %s", sup.BaseURL)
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
	}()

	fmt.Printf("Inkling Studio (GoWebComponents v8 Web) listening on http://127.0.0.1:%d\n", lanPort)
	for _, ip := range backend.LANIPs() {
		fmt.Printf("  LAN GWC Web:     http://%s:%d\n", ip, lanPort)
		fmt.Printf("  LAN Classic/API: http://%s:8297\n", ip)
	}
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("web server error: %v", err)
	}
}
