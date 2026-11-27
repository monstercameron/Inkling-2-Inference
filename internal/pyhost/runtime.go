// Package pyhost hosts the embedded inkling_server Python package in-process
// inside the Inkling Studio Go executables (CGO_ENABLED=0) so a single .exe
// runs both the GoWebComponents web/desktop host and the FastAPI/CUDA backend.
package pyhost

import (
	"bufio"
	"bytes"
	"compress/zlib"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	inklingserver "inkling-studio/inkling_server"
)

// ErrUnsupported is returned on platforms where in-process CPython hosting is not implemented.
var ErrUnsupported = errors.New("in-process Python hosting is only implemented on Windows")

// RuntimeInfo describes the resolved local CPython DLL and virtual environment paths.
type RuntimeInfo struct {
	ProjectRoot  string
	BaseHome     string
	VenvDir      string
	SitePackages string
	ScriptsDir   string
	PythonDLL    string
	Version      string
}

// ServerConfig configures an in-process uvicorn/FastAPI server run.
type ServerConfig struct {
	ProjectRoot string
	Host        string
	Port        int
	LogPath     string
	UseDiskCode bool
}

// SubcommandSpec describes a Python -c or -m invocation delegated to the same Go exe.
type SubcommandSpec struct {
	Isolated   bool
	Unbuffered bool
	Mode       string   // "code" | "module"
	Target     string   // Python code string (-c) or module name (-m)
	Args       []string // Remaining arguments placed in sys.argv[1:]
}

// ParseSubcommand detects whether os.Args invokes the Go executable as a Python
// child process (e.g. from math_engine -I -c, applet_actions -c, or tts_worker -u -m).
func ParseSubcommand(args []string) (SubcommandSpec, bool) {
	if len(args) < 3 {
		return SubcommandSpec{}, false
	}
	var spec SubcommandSpec
	i := 1
	for i < len(args) {
		a := args[i]
		switch a {
		case "-I":
			spec.Isolated = true
			i++
		case "-u":
			spec.Unbuffered = true
			i++
		case "-B", "-E", "-s", "-S":
			i++
		case "-c":
			if i+1 >= len(args) {
				return SubcommandSpec{}, false
			}
			spec.Mode = "code"
			spec.Target = args[i+1]
			spec.Args = append([]string(nil), args[i+2:]...)
			return spec, true
		case "-m":
			if i+1 >= len(args) {
				return SubcommandSpec{}, false
			}
			spec.Mode = "module"
			spec.Target = args[i+1]
			spec.Args = append([]string(nil), args[i+2:]...)
			return spec, true
		default:
			return SubcommandSpec{}, false
		}
	}
	return SubcommandSpec{}, false
}

// ParsePyvenvCfg parses key = value entries from a Python virtual environment's pyvenv.cfg.
func ParsePyvenvCfg(path string) (map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := make(map[string]string)
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		out[strings.ToLower(strings.TrimSpace(k))] = strings.TrimSpace(v)
	}
	return out, sc.Err()
}

// FindPythonDLL locates the versioned CPython DLL (e.g. python312.dll) inside homeDir.
func FindPythonDLL(homeDir, versionHint string) string {
	if homeDir == "" {
		return ""
	}
	// Prefer exact version match from pyvenv.cfg (e.g. 3.12.10 -> python312.dll).
	parts := strings.Split(strings.TrimSpace(versionHint), ".")
	if len(parts) >= 2 && parts[0] != "" && parts[1] != "" {
		cand := filepath.Join(homeDir, fmt.Sprintf("python%s%s.dll", parts[0], parts[1]))
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			return cand
		}
	}
	matches, _ := filepath.Glob(filepath.Join(homeDir, "python3*.dll"))
	sort.Strings(matches)
	for i := len(matches) - 1; i >= 0; i-- {
		base := strings.ToLower(filepath.Base(matches[i]))
		if base == "python3.dll" {
			continue
		}
		return matches[i]
	}
	return ""
}

// DiscoverRuntime locates the Python runtime DLL and virtual environment for projectRoot.
func DiscoverRuntime(projectRoot string) (RuntimeInfo, error) {
	rt := RuntimeInfo{ProjectRoot: projectRoot}
	venvCandidates := []string{}
	if envVenv := strings.TrimSpace(os.Getenv("INKLING_VENV")); envVenv != "" {
		venvCandidates = append(venvCandidates, envVenv)
	}
	if projectRoot != "" {
		venvCandidates = append(venvCandidates, filepath.Join(projectRoot, ".venv"))
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		venvCandidates = append(venvCandidates,
			filepath.Join(dir, ".venv"),
			filepath.Join(filepath.Dir(dir), ".venv"),
		)
	}
	if envVenv := strings.TrimSpace(os.Getenv("VIRTUAL_ENV")); envVenv != "" {
		venvCandidates = append(venvCandidates, envVenv)
	}

	for _, venv := range venvCandidates {
		cfgPath := filepath.Join(venv, "pyvenv.cfg")
		kv, err := ParsePyvenvCfg(cfgPath)
		if err != nil {
			continue
		}
		home := kv["home"]
		ver := kv["version"]
		dll := FindPythonDLL(home, ver)
		if dll == "" {
			continue
		}
		rt.VenvDir = venv
		rt.BaseHome = home
		rt.Version = ver
		rt.PythonDLL = dll
		rt.SitePackages = filepath.Join(venv, "Lib", "site-packages")
		rt.ScriptsDir = filepath.Join(venv, "Scripts")
		return rt, nil
	}

	// Fallback: explicit INKLING_PYTHON_HOME or PYTHONHOME (standalone Python install).
	for _, envName := range []string{"INKLING_PYTHON_HOME", "PYTHONHOME"} {
		if home := strings.TrimSpace(os.Getenv(envName)); home != "" {
			if dll := FindPythonDLL(home, ""); dll != "" {
				rt.BaseHome = home
				rt.PythonDLL = dll
				rt.SitePackages = filepath.Join(home, "Lib", "site-packages")
				rt.ScriptsDir = filepath.Join(home, "Scripts")
				return rt, nil
			}
		}
	}

	// Fallback: scan PATH for python.exe with a sibling python3XX.dll.
	for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
		if dir == "" {
			continue
		}
		if dll := FindPythonDLL(dir, ""); dll != "" {
			rt.BaseHome = dir
			rt.PythonDLL = dll
			rt.SitePackages = filepath.Join(dir, "Lib", "site-packages")
			rt.ScriptsDir = filepath.Join(dir, "Scripts")
			return rt, nil
		}
	}

	return RuntimeInfo{}, errors.New("could not locate CPython DLL (python3XX.dll) via .venv/pyvenv.cfg, INKLING_PYTHON_HOME, or PATH")
}

// EmbeddedFileCount returns the number of Python source files embedded in this executable.
func EmbeddedFileCount() int {
	entries, err := fs.ReadDir(inklingserver.Sources, ".")
	if err != nil {
		return 0
	}
	n := 0
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".py") {
			n++
		}
	}
	return n
}

// EncodeEmbeddedPackage packs all embedded inkling_server/*.py sources into a
// zlib-compressed base64 JSON map for zero-disk-write in-memory import inside CPython.
func EncodeEmbeddedPackage() (string, error) {
	entries, err := fs.ReadDir(inklingserver.Sources, ".")
	if err != nil {
		return "", fmt.Errorf("read embedded inkling_server sources: %w", err)
	}
	files := make(map[string]string, len(entries))
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".py") {
			continue
		}
		raw, err := fs.ReadFile(inklingserver.Sources, e.Name())
		if err != nil {
			return "", fmt.Errorf("read embedded %s: %w", e.Name(), err)
		}
		files[e.Name()] = string(raw)
	}
	if len(files) == 0 {
		return "", errors.New("no embedded inkling_server/*.py files found")
	}
	rawJSON, err := json.Marshal(files)
	if err != nil {
		return "", err
	}
	var buf bytes.Buffer
	zw, err := zlib.NewWriterLevel(&buf, zlib.BestSpeed)
	if err != nil {
		return "", err
	}
	if _, err := zw.Write(rawJSON); err != nil {
		_ = zw.Close()
		return "", err
	}
	if err := zw.Close(); err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

// BuildLoaderScript produces the Python snippet that configures venv site-packages,
// DLL directories, sys.executable, and the in-memory MetaPathFinder for inkling_server.
func BuildLoaderScript(rt RuntimeInfo, exePath string, installEmbedded bool, isolated bool) (string, error) {
	var encoded string
	if installEmbedded {
		var err error
		encoded, err = EncodeEmbeddedPackage()
		if err != nil {
			return "", err
		}
	}

	cfg := map[string]any{
		"project_root":     rt.ProjectRoot,
		"base_home":        rt.BaseHome,
		"venv_dir":         rt.VenvDir,
		"site_packages":    rt.SitePackages,
		"scripts_dir":      rt.ScriptsDir,
		"exe_path":         exePath,
		"install_embedded": installEmbedded,
		"isolated":         isolated,
		"encoded_pkg":      encoded,
	}
	cfgJSON, err := json.Marshal(cfg)
	if err != nil {
		return "", err
	}
	// Safely embed cfgJSON as a Python raw-string literal decoded by json.loads.
	cfgB64 := base64.StdEncoding.EncodeToString(cfgJSON)

	return fmt.Sprintf(`
import base64 as _b64, importlib.abc as _iabc, importlib.machinery as _imach, json as _json, os as _os, site as _site, sys as _sys, zlib as _zlib

_cfg = _json.loads(_b64.b64decode(%q).decode("utf-8"))
if _cfg["exe_path"]:
    _sys.executable = _cfg["exe_path"]

if not _cfg["isolated"]:
    if _cfg["venv_dir"]:
        _sys.prefix = _cfg["venv_dir"]
        _sys.exec_prefix = _cfg["venv_dir"]
        _os.environ.setdefault("VIRTUAL_ENV", _cfg["venv_dir"])
    if hasattr(_os, "add_dll_directory"):
        for _d in (_cfg["base_home"], _os.path.join(_cfg["base_home"], "DLLs") if _cfg["base_home"] else "", _cfg["scripts_dir"]):
            if _d and _os.path.isdir(_d):
                try:
                    _os.add_dll_directory(_d)
                except OSError:
                    pass
    _sp = _cfg["site_packages"]
    if _sp and _os.path.isdir(_sp):
        _site.addsitedir(_sp)
    # Honor explicit PYTHONPATH entries (such as engines/tts-site) ahead of site-packages.
    _pp = _os.environ.get("PYTHONPATH", "")
    if _pp:
        for _entry in reversed([_p for _p in _pp.split(_os.pathsep) if _p]):
            if _entry in _sys.path:
                _sys.path.remove(_entry)
            _sys.path.insert(0, _entry)

if _cfg["install_embedded"] and _cfg["encoded_pkg"]:
    _sources = _json.loads(_zlib.decompress(_b64.b64decode(_cfg["encoded_pkg"])).decode("utf-8"))
    _root = _cfg["project_root"] or _os.getcwd()
    _pkg_dir = _os.path.join(_root, "inkling_server")

    class _EmbeddedInklingLoader(_iabc.InspectLoader):
        def __init__(self, fullname, filename, source, is_pkg):
            self.fullname = fullname
            self.filename = filename
            self.source = source
            self.is_pkg = is_pkg
        def get_source(self, fullname):
            return self.source
        def get_filename(self, fullname):
            return self.filename
        def is_package(self, fullname):
            return self.is_pkg
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            module.__file__ = self.filename
            if self.is_pkg:
                module.__path__ = [_pkg_dir]
                module.__package__ = self.fullname
            else:
                module.__package__ = self.fullname.rpartition(".")[0]
            code = compile(self.source, self.filename, "exec")
            exec(code, module.__dict__)

    class _EmbeddedInklingFinder(_iabc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "inkling_server":
                src = _sources.get("__init__.py", "")
                fname = _os.path.join(_pkg_dir, "__init__.py")
                loader = _EmbeddedInklingLoader(fullname, fname, src, True)
                spec = _imach.ModuleSpec(fullname, loader, origin=fname, is_package=True)
                spec.submodule_search_locations = [_pkg_dir]
                return spec
            if fullname.startswith("inkling_server."):
                rel = fullname[len("inkling_server."):]
                if "." not in rel:
                    key = rel + ".py"
                    if key in _sources:
                        fname = _os.path.join(_pkg_dir, key)
                        loader = _EmbeddedInklingLoader(fullname, fname, _sources[key], False)
                        return _imach.ModuleSpec(fullname, loader, origin=fname, is_package=False)
            return None

    _sys.meta_path = [_f for _f in _sys.meta_path if getattr(_f, "__name__", type(_f).__name__) != "_EmbeddedInklingFinder"]
    _sys.meta_path.insert(0, _EmbeddedInklingFinder())
    _os.environ["INKLING_EMBEDDED_PYTHON"] = "1"
`, cfgB64), nil
}
