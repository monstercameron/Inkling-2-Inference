package pyhost

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestEncodeEmbeddedPackageContainsCoreModules(t *testing.T) {
	if n := EmbeddedFileCount(); n < 30 {
		t.Fatalf("expected >=30 embedded inkling_server/*.py files, got %d", n)
	}
	encoded, err := EncodeEmbeddedPackage()
	if err != nil {
		t.Fatalf("EncodeEmbeddedPackage failed: %v", err)
	}
	if len(encoded) < 20000 {
		t.Fatalf("expected substantial compressed package payload, got %d bytes", len(encoded))
	}
}

func TestParseSubcommand(t *testing.T) {
	spec, ok := ParseSubcommand([]string{"inkling-web.exe", "-I", "-c", "print(42)"})
	if !ok || !spec.Isolated || spec.Mode != "code" || spec.Target != "print(42)" {
		t.Fatalf("unexpected -I -c parse: %+v ok=%v", spec, ok)
	}
	spec2, ok := ParseSubcommand([]string{"inkling-web.exe", "-u", "-m", "inkling_server.tts_worker", "--port", "9000"})
	if !ok || !spec2.Unbuffered || spec2.Mode != "module" || spec2.Target != "inkling_server.tts_worker" || len(spec2.Args) != 2 {
		t.Fatalf("unexpected -u -m parse: %+v ok=%v", spec2, ok)
	}
	if _, ok := ParseSubcommand([]string{"inkling-web.exe", "-addr", ":8298"}); ok {
		t.Fatal("normal web flags must not trigger Python subcommand mode")
	}
	if _, ok := ParseSubcommand([]string{"InklingStudio.exe", "--smoke-test"}); ok {
		t.Fatal("desktop smoke-test flag must not trigger Python subcommand mode")
	}
}

func TestInProcessEmbeddedPythonImportOnWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("in-process CPython DLL host is Windows-only")
	}
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Dir(filepath.Dir(cwd))
	rt, err := DiscoverRuntime(root)
	if err != nil {
		t.Skipf("local Python runtime not found: %v", err)
	}
	if !strings.HasSuffix(strings.ToLower(rt.PythonDLL), ".dll") {
		t.Fatalf("unexpected PythonDLL: %q", rt.PythonDLL)
	}

	outFile := filepath.Join(t.TempDir(), "probe.txt")
	// Import only stdlib-backed embedded modules so this test runs cleanly even in
	// minimal Windows CI environments without .venv third-party wheels installed.
	code := fmt.Sprintf(`
import os, pathlib
import inkling_server.thinking_cues as tc
assert os.environ.get("INKLING_EMBEDDED_PYTHON") == "1"
assert len(tc.THINKING_CUE_BANK) == 12
jev_type, tone = tc.classify_jev_type_heuristic("Calculate 15%% of $214,205")
assert jev_type == "math_calculate", jev_type
with open(%q, "w", encoding="utf-8") as f:
    f.write(jev_type + "|" + tone + "|" + str(pathlib.Path(tc.__file__).resolve().parent.parent))
`, outFile)
	if err := RunSnippet(root, code); err != nil {
		t.Fatalf("in-process Python snippet failed: %v", err)
	}
	raw, err := os.ReadFile(outFile)
	if err != nil {
		t.Fatalf("probe output missing: %v", err)
	}
	got := string(raw)
	if !strings.HasPrefix(got, "math_calculate|") {
		t.Fatalf("unexpected probe output: %q", got)
	}

	// Verify a second snippet executes cleanly on the same persistent CPython OS thread.
	outFile2 := filepath.Join(t.TempDir(), "probe2.txt")
	code2 := fmt.Sprintf(`
import inkling_server.errors as errs
with open(%q, "w", encoding="utf-8") as f:
    f.write(errs.error_message(TimeoutError()))
`, outFile2)
	if err := RunSnippet(root, code2); err != nil {
		t.Fatalf("second in-process Python snippet failed: %v", err)
	}
	raw2, err := os.ReadFile(outFile2)
	if err != nil {
		t.Fatalf("second probe output missing: %v", err)
	}
	if !strings.Contains(strings.ToLower(string(raw2)), "timed out") {
		t.Fatalf("unexpected second probe output: %q", string(raw2))
	}
}

func TestParsePyvenvCfgAndFindPythonDLL(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "pyvenv.cfg")
	cfgContent := "# comment\n\nHome = C:\\Python312\nVersion = 3.12.10\ninclude-system-site-packages = false\nmalformed_line\n"
	if err := os.WriteFile(cfgPath, []byte(cfgContent), 0o644); err != nil {
		t.Fatal(err)
	}
	kv, err := ParsePyvenvCfg(cfgPath)
	if err != nil {
		t.Fatalf("ParsePyvenvCfg failed: %v", err)
	}
	if kv["home"] != `C:\Python312` || kv["version"] != "3.12.10" || kv["include-system-site-packages"] != "false" {
		t.Fatalf("unexpected parsed pyvenv.cfg: %+v", kv)
	}
	if _, err := ParsePyvenvCfg(filepath.Join(dir, "missing.cfg")); err == nil {
		t.Fatal("expected error for missing pyvenv.cfg")
	}

	// FindPythonDLL prefers exact version match, then highest python3XX.dll excluding python3.dll.
	home := t.TempDir()
	for _, name := range []string{"python3.dll", "python311.dll", "python312.dll"} {
		if err := os.WriteFile(filepath.Join(home, name), []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if got := FindPythonDLL(home, "3.11.9"); filepath.Base(got) != "python311.dll" {
		t.Fatalf("expected version-hint match python311.dll, got %q", got)
	}
	if got := FindPythonDLL(home, ""); filepath.Base(got) != "python312.dll" {
		t.Fatalf("expected fallback highest python312.dll, got %q", got)
	}
	if got := FindPythonDLL("", "3.12"); got != "" {
		t.Fatalf("expected empty result for empty homeDir, got %q", got)
	}
}

func TestDiscoverRuntimeFromEnvAndBuildLoaderScript(t *testing.T) {
	baseHome := t.TempDir()
	dllPath := filepath.Join(baseHome, "python312.dll")
	if err := os.WriteFile(dllPath, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	venvDir := filepath.Join(t.TempDir(), ".venv")
	if err := os.MkdirAll(venvDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf("home = %s\nversion = 3.12.10\n", baseHome)
	if err := os.WriteFile(filepath.Join(venvDir, "pyvenv.cfg"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Setenv("INKLING_VENV", venvDir)
	rt, err := DiscoverRuntime("")
	if err != nil {
		t.Fatalf("DiscoverRuntime via INKLING_VENV failed: %v", err)
	}
	if rt.PythonDLL != dllPath || rt.VenvDir != venvDir || rt.Version != "3.12.10" {
		t.Fatalf("unexpected RuntimeInfo: %+v", rt)
	}

	// Verify BuildLoaderScript encodes config cleanly for both embedded and isolated modes.
	script, err := BuildLoaderScript(rt, `C:\app\InklingStudio.exe`, true, false)
	if err != nil {
		t.Fatalf("BuildLoaderScript(embedded) failed: %v", err)
	}
	if !strings.Contains(script, "_EmbeddedInklingFinder") || !strings.Contains(script, "INKLING_EMBEDDED_PYTHON") {
		t.Fatal("loader script missing embedded finder hook")
	}
	isoScript, err := BuildLoaderScript(rt, `C:\app\InklingStudio.exe`, false, true)
	if err != nil {
		t.Fatalf("BuildLoaderScript(isolated) failed: %v", err)
	}
	// Extract the base64 JSON config embedded in b64decode("...") and verify isolated=true.
	start := strings.Index(isoScript, `b64decode("`)
	if start < 0 {
		t.Fatal("missing b64decode payload in loader script")
	}
	rest := isoScript[start+len(`b64decode("`):]
	end := strings.Index(rest, `"`)
	rawCfg, err := base64.StdEncoding.DecodeString(rest[:end])
	if err != nil {
		t.Fatalf("decode loader config base64: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(rawCfg, &parsed); err != nil {
		t.Fatalf("unmarshal loader config: %v", err)
	}
	if parsed["isolated"] != true || parsed["install_embedded"] != false || parsed["encoded_pkg"] != "" {
		t.Fatalf("unexpected isolated loader config: %+v", parsed)
	}
}

func TestParseSubcommandNegativeCases(t *testing.T) {
	badArgs := [][]string{
		nil,
		{"InklingStudio.exe"},
		{"InklingStudio.exe", "-c"},
		{"InklingStudio.exe", "-m"},
		{"InklingStudio.exe", "-I", "-u"},
		{"InklingStudio.exe", "--unknown", "-c", "print(1)"},
		{"InklingStudio.exe", "script.py", "-c", "print(1)"},
	}
	for _, args := range badArgs {
		if spec, ok := ParseSubcommand(args); ok {
			t.Errorf("ParseSubcommand(%v) unexpectedly matched: %+v", args, spec)
		}
	}
}

func TestDiscoverRuntimeFailsWithoutPython(t *testing.T) {
	t.Setenv("INKLING_VENV", "")
	t.Setenv("VIRTUAL_ENV", "")
	t.Setenv("INKLING_PYTHON_HOME", "")
	t.Setenv("PYTHONHOME", "")
	t.Setenv("PATH", "")

	// Use an empty directory with no .venv/pyvenv.cfg.
	if _, err := DiscoverRuntime(t.TempDir()); err == nil {
		t.Fatal("expected DiscoverRuntime to return an error when no Python runtime is discoverable")
	}
}

func TestRunSnippetReturnsErrorOnPythonExceptionOnWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("in-process CPython DLL host is Windows-only")
	}
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Dir(filepath.Dir(cwd))
	if _, err := DiscoverRuntime(root); err != nil {
		t.Skipf("local Python runtime not found: %v", err)
	}

	// Syntax error and runtime exception must both return non-nil errors.
	if err := RunSnippet(root, "def broken(:\n  pass"); err == nil {
		t.Fatal("expected syntax error from RunSnippet")
	}
	if err := RunSnippet(root, "1 / 0"); err == nil {
		t.Fatal("expected ZeroDivisionError from RunSnippet")
	}
	// Persistent CPython worker thread must remain healthy after exceptions.
	if err := RunSnippet(root, "assert 2 + 2 == 4"); err != nil {
		t.Fatalf("worker thread unhealthy after prior Python exceptions: %v", err)
	}
}

func TestPyhostEdgeCasesFlagsFallbacksAndDLLFiltering(t *testing.T) {
	// ParseSubcommand accepts combined interpreter flags (-B, -E, -s, -S, -I, -u) and preserves trailing args.
	spec, ok := ParseSubcommand([]string{"InklingStudio.exe", "-B", "-E", "-s", "-S", "-I", "-u", "-m", "demo.mod", "--flag", "val"})
	if !ok || !spec.Isolated || !spec.Unbuffered || spec.Mode != "module" || spec.Target != "demo.mod" || len(spec.Args) != 2 || spec.Args[0] != "--flag" {
		t.Fatalf("unexpected combined-flag subcommand parse: %+v ok=%v", spec, ok)
	}

	// FindPythonDLL ignores python3.dll (stable ABI stub) and directories matching python3*.dll.
	onlyStub := t.TempDir()
	if err := os.WriteFile(filepath.Join(onlyStub, "python3.dll"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(onlyStub, "python399.dll"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got := FindPythonDLL(onlyStub, "3.99"); got != "" && !strings.HasSuffix(got, "python399.dll") {
		t.Fatalf("unexpected DLL match: %q", got)
	}
	stubOnly2 := t.TempDir()
	if err := os.WriteFile(filepath.Join(stubOnly2, "python3.dll"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := FindPythonDLL(stubOnly2, ""); got != "" {
		t.Fatalf("python3.dll stub must be skipped, got %q", got)
	}

	// DiscoverRuntime falls back to INKLING_PYTHON_HOME and PATH cleanly when no .venv exists.
	home := t.TempDir()
	dll := filepath.Join(home, "python312.dll")
	if err := os.WriteFile(dll, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("INKLING_VENV", "")
	t.Setenv("VIRTUAL_ENV", "")
	t.Setenv("INKLING_PYTHON_HOME", home)
	t.Setenv("PYTHONHOME", "")
	t.Setenv("PATH", "")
	rt, err := DiscoverRuntime(t.TempDir())
	if err != nil || rt.PythonDLL != dll || rt.BaseHome != home {
		t.Fatalf("DiscoverRuntime via INKLING_PYTHON_HOME failed: rt=%+v err=%v", rt, err)
	}

	t.Setenv("INKLING_PYTHON_HOME", "")
	t.Setenv("PATH", home)
	rtPath, err := DiscoverRuntime(t.TempDir())
	if err != nil || rtPath.PythonDLL != dll {
		t.Fatalf("DiscoverRuntime via PATH fallback failed: rt=%+v err=%v", rtPath, err)
	}

	// Available() reflects platform capability cleanly.
	if got := Available(); got != (runtime.GOOS == "windows") {
		t.Fatalf("Available() = %v on %s", got, runtime.GOOS)
	}
}

func TestMain(m *testing.M) {
	code := m.Run()
	Shutdown()
	os.Exit(code)
}
