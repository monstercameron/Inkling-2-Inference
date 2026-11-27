// Build tool for Inkling Studio's GoWebComponents v8 Web & Windows Desktop project.
//
// Usage:
//
//	go run ./tools/build                # builds WASM + unified bin/InklingStudio.exe (GUI + --headless) + remote gateway
//	go run ./tools/build -target studio # builds WASM + unified bin/InklingStudio.exe (GUI + --headless)
//	go run ./tools/build -target remote # builds mobile WASM + bin/inkling-remote.exe
package main

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"inkling-studio/internal/diagnostics"
)

func cleanEnv(base []string) []string {
	out := make([]string, 0, len(base))
	for _, kv := range base {
		k, _, _ := strings.Cut(kv, "=")
		switch strings.ToUpper(k) {
		case "GOOS", "GOARCH", "CGO_ENABLED", "GOFLAGS":
			continue
		}
		out = append(out, kv)
	}
	return out
}

func runGo(dir string, extraEnv []string, args ...string) error {
	cmd := exec.Command("go", args...)
	cmd.Dir = dir
	cmd.Env = append(cleanEnv(os.Environ()), extraEnv...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("go %v: %w", args, err)
	}
	return nil
}

func copyFile(src, dst string) error {
	raw, err := os.ReadFile(src)
	if err != nil {
		return fmt.Errorf("read %s: %w", src, err)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.WriteFile(dst, raw, 0o644)
}

func findWasmExecJS() (string, error) {
	out, err := exec.Command("go", "env", "GOROOT").Output()
	if err != nil {
		return "", err
	}
	goroot := strings.TrimSpace(string(out))
	for _, rel := range []string{
		filepath.Join("lib", "wasm", "wasm_exec.js"),
		filepath.Join("misc", "wasm", "wasm_exec.js"),
	} {
		cand := filepath.Join(goroot, rel)
		if _, err := os.Stat(cand); err == nil {
			return cand, nil
		}
	}
	return "", fmt.Errorf("wasm_exec.js not found under GOROOT=%s", goroot)
}

func main() {
	target := flag.String("target", "all", "build target: all, studio (desktop+headless single exe), desktop, web, mobile (phone app only), or remote (phone app + gateway)")
	flag.Parse()

	root, err := os.Getwd()
	if err != nil {
		panic(err)
	}
	defer diagnostics.Start(root, "build")()
	defer func() {
		if failure := recover(); failure != nil {
			diagnostics.Emit("ERROR", "build", "build.failed", "Compilation or asset packaging failed. Check the build output.", fmt.Errorf("%v", failure))
			panic(failure)
		}
	}()
	distDir := filepath.Join(root, "gwc_assets", "dist")
	binDir := filepath.Join(root, "bin")
	if err := os.MkdirAll(distDir, 0o755); err != nil {
		panic(err)
	}
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		panic(err)
	}

	// 1. Copy static GWC frontend files & matching wasm_exec.js + icons into gwc_assets/dist
	for _, name := range []string{"index.html", "tokens.css", "app.css"} {
		if err := copyFile(filepath.Join(root, "gwc_assets", "src", name), filepath.Join(distDir, name)); err != nil {
			panic(err)
		}
	}
	wasmExec, err := findWasmExecJS()
	if err != nil {
		panic(err)
	}
	if err := copyFile(wasmExec, filepath.Join(distDir, "wasm_exec.js")); err != nil {
		panic(err)
	}
	if err := copyFile(filepath.Join(root, "assets", "agent-icon.png"), filepath.Join(distDir, "agent-icon.png")); err != nil {
		panic(err)
	}
	if err := copyFile(filepath.Join(root, "assets", "inkling-studio.ico"), filepath.Join(distDir, "inkling-studio.ico")); err != nil {
		panic(err)
	}

	// 2. Compile GoWebComponents v8 frontend to WebAssembly (js/wasm)
	fmt.Println("[1/3] Building GoWebComponents v8 frontend -> gwc_assets/dist/app.wasm")
	if err := runGo(root, []string{"GOOS=js", "GOARCH=wasm", "CGO_ENABLED=0"},
		"build", "-trimpath", "-o", filepath.Join(distDir, "app.wasm"), "./frontend"); err != nil {
		panic(err)
	}

	// 2b. Inkling Remote phone app: the same runtime with the phone UI.
	if *target == "all" || *target == "mobile" || *target == "remote" {
		if err := copyFile(filepath.Join(root, "gwc_assets", "src", "mobile.css"), filepath.Join(distDir, "mobile.css")); err != nil {
			panic(err)
		}
		fmt.Println("[1b] Building Inkling Remote phone app -> gwc_assets/dist/mobile.wasm")
		if err := runGo(root, []string{"GOOS=js", "GOARCH=wasm", "CGO_ENABLED=0"},
			"build", "-trimpath", "-tags", "inkling_mobile", "-o", filepath.Join(distDir, "mobile.wasm"), "./frontend"); err != nil {
			panic(err)
		}
	}

	ext := ""
	if runtime.GOOS == "windows" {
		ext = ".exe"
	}
	nativeEnv := []string{
		"GOOS=" + runtime.GOOS,
		"GOARCH=" + runtime.GOARCH,
		"CGO_ENABLED=0",
	}

	// 3. Build unified single-exe InklingStudio (Desktop + System Tray + --headless server + embedded Python backend)
	if *target == "all" || *target == "studio" || *target == "desktop" || *target == "web" {
		studioOut := filepath.Join(binDir, "InklingStudio"+ext)
		fmt.Printf("[2/2] Building unified InklingStudio (GUI + --headless + embedded Python) -> %s\n", studioOut)
		args := []string{"build", "-trimpath"}
		if runtime.GOOS == "windows" {
			args = append(args, "-ldflags", "-H=windowsgui")
		}
		args = append(args, "-o", studioOut, "./cmd/desktop")
		if err := runGo(root, nativeEnv, args...); err != nil {
			panic(err)
		}
	}

	// 5. Inkling Remote gateway (serves the phone app; optional VPS tunnel)
	if *target == "all" || *target == "remote" {
		remoteOut := filepath.Join(binDir, "inkling-remote"+ext)
		fmt.Printf("[remote] Building Inkling Remote gateway -> %s\n", remoteOut)
		if err := runGo(root, nativeEnv, "build", "-trimpath", "-o", remoteOut, "./remote"); err != nil {
			panic(err)
		}
	}

	diagnostics.Emit("INFO", "build", "build.completed", "Build completed.", nil)
	fmt.Println("Build complete.")
}
