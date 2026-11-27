//go:build windows

package pyhost

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

type pyDLL struct {
	handle        windows.Handle
	initializeEx  uintptr
	isInitialized uintptr
	runSimpleStr  uintptr
	saveThread    uintptr
	restoreThread uintptr
	finalizeEx    uintptr
}

type pyJob struct {
	code     string
	finalize bool
	errCh    chan error
}

var (
	workerMu      sync.Mutex
	workerStarted bool
	workerRuntime RuntimeInfo
	workerLoader  bool
	pyJobCh       chan pyJob
	serverMu      sync.Mutex
	activeSrv     *ServerHandle
)

// Available reports whether in-process CPython hosting is supported on this platform.
func Available() bool { return true }

func prependPathEnv(dirs ...string) {
	cur := os.Getenv("PATH")
	parts := filepath.SplitList(cur)
	seen := make(map[string]bool, len(parts))
	for _, p := range parts {
		seen[strings.ToLower(strings.TrimRight(p, `\/`))] = true
	}
	var prefix []string
	for _, d := range dirs {
		if d == "" {
			continue
		}
		if info, err := os.Stat(d); err != nil || !info.IsDir() {
			continue
		}
		key := strings.ToLower(strings.TrimRight(d, `\/`))
		if !seen[key] {
			seen[key] = true
			prefix = append(prefix, d)
		}
	}
	if len(prefix) == 0 {
		return
	}
	next := strings.Join(append(prefix, parts...), string(os.PathListSeparator))
	_ = windows.SetEnvironmentVariable(windows.StringToUTF16Ptr("PATH"), windows.StringToUTF16Ptr(next))
}

func initPythonOnCurrentThread(rt RuntimeInfo) (*pyDLL, error) {
	if rt.PythonDLL == "" {
		return nil, errors.New("python DLL path is empty")
	}
	// Configure Win32 environment BEFORE loading python3XX.dll so CPython initializes cleanly.
	if rt.BaseHome != "" {
		_ = windows.SetEnvironmentVariable(windows.StringToUTF16Ptr("PYTHONHOME"), windows.StringToUTF16Ptr(rt.BaseHome))
	}
	_ = windows.SetEnvironmentVariable(windows.StringToUTF16Ptr("PYTHONUTF8"), windows.StringToUTF16Ptr("1"))
	prependPathEnv(rt.ScriptsDir, rt.BaseHome, filepath.Join(rt.BaseHome, "DLLs"))

	h, err := windows.LoadLibraryEx(rt.PythonDLL, 0, windows.LOAD_WITH_ALTERED_SEARCH_PATH)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", rt.PythonDLL, err)
	}
	mustProc := func(name string) (uintptr, error) {
		p, perr := windows.GetProcAddress(h, name)
		if perr != nil || p == 0 {
			return 0, fmt.Errorf("resolve %s in %s: %w", name, filepath.Base(rt.PythonDLL), perr)
		}
		return p, nil
	}
	initEx, err := mustProc("Py_InitializeEx")
	if err != nil {
		return nil, err
	}
	isInit, err := mustProc("Py_IsInitialized")
	if err != nil {
		return nil, err
	}
	runStr, err := mustProc("PyRun_SimpleString")
	if err != nil {
		return nil, err
	}
	saveThr, _ := windows.GetProcAddress(h, "PyEval_SaveThread")
	restoreThr, _ := windows.GetProcAddress(h, "PyEval_RestoreThread")
	finEx, _ := windows.GetProcAddress(h, "Py_FinalizeEx")

	// Py_InitializeEx(0): keep Go in charge of SIGINT/SIGTERM signal handling.
	r, _, _ := syscall.SyscallN(isInit)
	if r == 0 {
		syscall.SyscallN(initEx, 0)
	}
	return &pyDLL{
		handle:        h,
		initializeEx:  initEx,
		isInitialized: isInit,
		runSimpleStr:  runStr,
		saveThread:    saveThr,
		restoreThread: restoreThr,
		finalizeEx:    finEx,
	}, nil
}

func (p *pyDLL) runString(code string) error {
	cstr, err := windows.BytePtrFromString(code)
	if err != nil {
		return err
	}
	rc, _, _ := syscall.SyscallN(p.runSimpleStr, uintptr(unsafe.Pointer(cstr)))
	if int32(rc) != 0 {
		return fmt.Errorf("PyRun_SimpleString failed (rc=%d)", int32(rc))
	}
	return nil
}

// ensurePythonWorker starts a single persistent OS-locked goroutine that owns
// the CPython interpreter for the entire lifetime of this process. Keeping all
// PyRun_SimpleString calls on this one OS thread prevents GIL/thread-state bugs
// and allows clean uvicorn restarts without calling Py_FinalizeEx (which would
// break PyTorch/CUDA C-extension static state).
func ensurePythonWorker(rt RuntimeInfo, installEmbedded bool, isolated bool) error {
	workerMu.Lock()
	if workerStarted {
		workerMu.Unlock()
		return nil
	}
	exePath, _ := os.Executable()
	loader, err := BuildLoaderScript(rt, exePath, installEmbedded, isolated)
	if err != nil {
		workerMu.Unlock()
		return err
	}
	jobs := make(chan pyJob, 4)
	initCh := make(chan error, 1)

	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		dll, lerr := initPythonOnCurrentThread(rt)
		if lerr != nil {
			initCh <- lerr
			return
		}
		if rerr := dll.runString(loader); rerr != nil {
			initCh <- rerr
			return
		}
		initCh <- nil
		for {
			// Release the GIL while waiting for the next Go job so other Python/C threads never deadlock.
			var saved uintptr
			if dll.saveThread != 0 && dll.restoreThread != 0 {
				saved, _, _ = syscall.SyscallN(dll.saveThread)
			}
			job, ok := <-jobs
			if saved != 0 {
				syscall.SyscallN(dll.restoreThread, saved)
			}
			if !ok {
				return
			}
			if job.finalize {
				if dll.finalizeEx != 0 {
					r, _, _ := syscall.SyscallN(dll.isInitialized)
					if r != 0 {
						syscall.SyscallN(dll.finalizeEx)
					}
				}
				job.errCh <- nil
				return
			}
			job.errCh <- dll.runString(job.code)
		}
	}()

	if err := <-initCh; err != nil {
		workerMu.Unlock()
		return err
	}
	pyJobCh = jobs
	workerRuntime = rt
	workerLoader = installEmbedded
	workerStarted = true
	workerMu.Unlock()
	return nil
}

// Shutdown finalizes the in-process CPython interpreter cleanly on its owning OS
// thread before process exit so PyTorch/CUDA/OpenMP C-extension atexit handlers
// tear down without hanging Windows DllMain(DLL_PROCESS_DETACH).
func Shutdown() {
	workerMu.Lock()
	if !workerStarted || pyJobCh == nil {
		workerMu.Unlock()
		return
	}
	jobs := pyJobCh
	workerStarted = false
	pyJobCh = nil
	workerMu.Unlock()

	errCh := make(chan error, 1)
	jobs <- pyJob{finalize: true, errCh: errCh}
	<-errCh
}

// RunSnippet initializes the embedded CPython host (once per process) and executes
// a Python snippet on the dedicated Python OS thread with embedded inkling_server loaded.
func RunSnippet(projectRoot, code string) error {
	rt, err := DiscoverRuntime(projectRoot)
	if err != nil {
		return err
	}
	useDisk := strings.TrimSpace(os.Getenv("INKLING_USE_DISK_PYTHON")) == "1"
	if err := ensurePythonWorker(rt, !useDisk, false); err != nil {
		return err
	}
	errCh := make(chan error, 1)
	pyJobCh <- pyJob{code: code, errCh: errCh}
	return <-errCh
}

// ServerHandle represents a running in-process uvicorn/FastAPI backend inside this Go exe.
type ServerHandle struct {
	Runtime RuntimeInfo
	stopEvt windows.Handle
	doneCh  chan error

	mu      sync.Mutex
	stopped bool
}

// Done receives once when the in-process uvicorn server exits, then closes.
func (h *ServerHandle) Done() <-chan error {
	return h.doneCh
}

// Stop signals the in-process uvicorn server to run graceful FastAPI lifespan shutdown.
func (h *ServerHandle) Stop(ctx context.Context) error {
	if h == nil {
		return nil
	}
	h.mu.Lock()
	already := h.stopped
	h.stopped = true
	evt := h.stopEvt
	h.mu.Unlock()
	if !already && evt != 0 {
		_ = windows.SetEvent(evt)
	}
	select {
	case err := <-h.doneCh:
		if evt != 0 {
			_ = windows.CloseHandle(evt)
		}
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// StartServer launches the embedded inkling_server FastAPI/uvicorn backend IN-PROCESS
// on the persistent OS-locked Python thread inside the current Go executable.
func StartServer(cfg ServerConfig) (*ServerHandle, error) {
	serverMu.Lock()
	defer serverMu.Unlock()

	rt, err := DiscoverRuntime(cfg.ProjectRoot)
	if err != nil {
		return nil, err
	}
	installEmbedded := !cfg.UseDiskCode && strings.TrimSpace(os.Getenv("INKLING_USE_DISK_PYTHON")) != "1"
	if err := ensurePythonWorker(rt, installEmbedded, false); err != nil {
		return nil, err
	}
	if cfg.LogPath != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.LogPath), 0o755); err != nil {
			return nil, fmt.Errorf("create log dir: %w", err)
		}
	}

	// Manual-reset Win32 event wakes Python's shutdown watcher thread with zero cross-thread GIL locking.
	stopEvt, err := windows.CreateEvent(nil, 1, 0, nil)
	if err != nil {
		return nil, fmt.Errorf("create stop event: %w", err)
	}

	runCfg, err := json.Marshal(map[string]any{
		"host":       cfg.Host,
		"port":       cfg.Port,
		"log_path":   cfg.LogPath,
		"stop_event": uint64(stopEvt),
		"root":       cfg.ProjectRoot,
	})
	if err != nil {
		_ = windows.CloseHandle(stopEvt)
		return nil, err
	}
	runCfgB64 := base64.StdEncoding.EncodeToString(runCfg)

	serveScript := fmt.Sprintf(`
import base64 as _b64, ctypes as _ctypes, json as _json, os as _os, sys as _sys, threading as _threading, traceback as _tb

_srv_cfg = _json.loads(_b64.b64decode(%q).decode("utf-8"))
if _srv_cfg["root"] and _os.path.isdir(_srv_cfg["root"]):
    try:
        _os.chdir(_srv_cfg["root"])
    except OSError:
        pass

_orig_out, _orig_err = _sys.stdout, _sys.stderr
_log_fh = None
if _srv_cfg["log_path"]:
    try:
        _log_fh = open(_srv_cfg["log_path"], "a", encoding="utf-8", buffering=1)
        _sys.stdout = _log_fh
        _sys.stderr = _log_fh
    except Exception:
        pass

try:
    import uvicorn as _uvicorn
    from inkling_server.app import app as _inkling_app
    from inkling_server.diagnostics import capture_application_logs as _cap_logs

    class _EmbeddedUvicornServer(_uvicorn.Server):
        def install_signal_handlers(self) -> None:
            pass

    _server = _EmbeddedUvicornServer(
        _uvicorn.Config(
            _inkling_app,
            host=_srv_cfg["host"],
            port=int(_srv_cfg["port"]),
            access_log=False,
            timeout_graceful_shutdown=8,
        )
    )
    _cap_logs()

    def _watch_stop(_handle_int, _srv):
        _ctypes.windll.kernel32.WaitForSingleObject(_ctypes.c_void_p(_handle_int), 0xFFFFFFFF)
        _srv.should_exit = True

    _t = _threading.Thread(target=_watch_stop, args=(int(_srv_cfg["stop_event"]), _server), daemon=True)
    _t.start()
    _server.run()
except Exception:
    _tb.print_exc()
    raise
finally:
    if _log_fh is not None:
        try:
            _log_fh.flush()
            _log_fh.close()
        except Exception:
            pass
        _sys.stdout, _sys.stderr = _orig_out, _orig_err
`, runCfgB64)

	handle := &ServerHandle{
		Runtime: rt,
		stopEvt: stopEvt,
		doneCh:  make(chan error, 1),
	}
	rawErrCh := make(chan error, 1)
	go func() {
		err := <-rawErrCh
		handle.doneCh <- err
		close(handle.doneCh)
	}()
	pyJobCh <- pyJob{code: serveScript, errCh: rawErrCh}
	activeSrv = handle
	return handle, nil
}

// MaybeRunSubcommand checks if this Go executable was invoked with Python CLI flags
// (-I, -u, -c, -m) by an internal worker (math_engine, applet_actions, tts_worker).
// If so, it runs the Python code/module in-process and returns (exitCode, true).
func MaybeRunSubcommand(args []string) (int, bool) {
	spec, ok := ParseSubcommand(args)
	if !ok {
		return 0, false
	}

	root := strings.TrimSpace(os.Getenv("INKLING_ROOT"))
	if root == "" {
		if cwd, err := os.Getwd(); err == nil {
			root = cwd
		}
	}
	rt, err := DiscoverRuntime(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "inkling embedded python discovery failed: %v\n", err)
		return 1, true
	}
	installEmbedded := !spec.Isolated && strings.TrimSpace(os.Getenv("INKLING_USE_DISK_PYTHON")) != "1"
	if err := ensurePythonWorker(rt, installEmbedded, spec.Isolated); err != nil {
		fmt.Fprintf(os.Stderr, "inkling embedded python init failed: %v\n", err)
		return 1, true
	}

	subCfg, _ := json.Marshal(map[string]any{
		"mode":       spec.Mode,
		"target":     spec.Target,
		"args":       spec.Args,
		"unbuffered": spec.Unbuffered,
	})
	subB64 := base64.StdEncoding.EncodeToString(subCfg)

	runner := fmt.Sprintf(`
import base64 as _b64, json as _json, os as _os, runpy as _runpy, sys as _sys, traceback as _tb

_sub = _json.loads(_b64.b64decode(%q).decode("utf-8"))
if _sub["unbuffered"]:
    for _stream in (_sys.stdout, _sys.stderr):
        if _stream is not None and hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(line_buffering=True)
            except Exception:
                pass

_exit_code = 0
try:
    if _sub["mode"] == "code":
        _sys.argv = ["-c"] + list(_sub["args"] or [])
        _ns = {"__name__": "__main__", "__builtins__": __builtins__}
        exec(compile(_sub["target"], "<string>", "exec"), _ns, _ns)
    elif _sub["mode"] == "module":
        _sys.argv = [_sub["target"]] + list(_sub["args"] or [])
        _runpy.run_module(_sub["target"], run_name="__main__", alter_sys=True)
except SystemExit as _se:
    _code = _se.code
    if _code is None:
        _exit_code = 0
    elif isinstance(_code, int):
        _exit_code = _code
    else:
        if _sys.stderr is not None:
            _sys.stderr.write(str(_code) + "\n")
        _exit_code = 1
except Exception:
    _tb.print_exc()
    _exit_code = 1
finally:
    for _s in (_sys.stdout, _sys.stderr):
        if _s is not None:
            try:
                _s.flush()
            except Exception:
                pass
    if _exit_code != 0:
        _os._exit(int(_exit_code))
`, subB64)

	errCh := make(chan error, 1)
	pyJobCh <- pyJob{code: runner, errCh: errCh}
	err = <-errCh
	Shutdown()
	if err != nil {
		return 1, true
	}
	return 0, true
}
