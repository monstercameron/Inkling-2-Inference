package pyhost

import (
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
}

func TestMain(m *testing.M) {
	code := m.Run()
	Shutdown()
	os.Exit(code)
}
