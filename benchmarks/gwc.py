"""Measure native GWC markup and browser edits and record the results in Studio diagnostics."""

import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

from inkling_server import diagnostics

ROOT = Path(__file__).resolve().parents[1]
RENDER = re.compile(
    r"^BenchmarkShellMarkup/([\w-]+?)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op\s+(\d+) B/op\s+(\d+) allocs/op$", re.M
)
# pprof -lines gives the inclusive CPU sample time and the Go source location.
HOTSPOT = re.compile(
    r"^\s*\S+\s+\S+%\s+\S+%\s+([\d.]+)ms\s+\S+%\s+"
    r"inkling-studio/frontend/view\.(\S+) (.+?\.go):(\d+)(?: \(inline\))?\s*$", re.M
)
EDIT = re.compile(r"GWC composer (studio|mobile) median=([\d.]+)ms thread_reads=(\d+)")


def run(*args):
    result = subprocess.run(args, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    return result.stdout


def report(event, message, elapsed_ms, source, function, line=None):
    diagnostics.record("INFO", "frontend", event, message, duration_ms=elapsed_ms,
                       source=ROOT / source, function=function, line=line)
    print(f"{event}  {elapsed_ms:.2f} ms  {message}")


def profile_markup(folder):
    profile = folder / "render.pprof"
    binary = folder / ("render.test.exe" if os.name == "nt" else "render.test")
    output = run("go", "test", "-count=1", "-run=^$", "-bench=^BenchmarkShellMarkup$", "-benchmem",
                 "-cpuprofile", str(profile), "-o", str(binary), "./frontend/view")
    renders = RENDER.findall(output)
    if not renders:
        raise RuntimeError(f"No GWC benchmark measurements found in output:\n{output}")
    for name, ns, size, allocs in renders:
        report("render.benchmark", f"{name}: {size} bytes and {allocs} allocations per render.",
               float(ns) / 1e6, "frontend/view/render_perf_test.go", "BenchmarkShellMarkup")

    output = run("go", "tool", "pprof", "-top", "-cum", "-lines", "-unit=ms", "-nodecount=0", "-nodefraction=0",
                 r"-show=inkling-studio/frontend/view\.", "-hide=_test.go", str(binary), str(profile))
    hotspots = HOTSPOT.findall(output)
    if not hotspots:
        raise RuntimeError(f"No GWC source locations found in CPU profile:\n{output}")
    # Keep the twelve hottest lines plus the hottest sampled line in every other view file.
    seen_files = set()
    for rank, (ms, function, filename, line) in enumerate(hotspots):
        if rank >= 12 and filename in seen_files:
            continue
        seen_files.add(filename)
        report("render.hotspot", f"{function} at {Path(filename).name}:{line}, inclusive CPU across the benchmark run.",
               float(ms), Path("frontend/view") / Path(filename).name, function, int(line))


def main():
    run_id = uuid.uuid4().hex
    diagnostics.request_id.set(run_id)
    print(f"GWC profiling run {run_id}", flush=True)
    with tempfile.TemporaryDirectory(prefix="inkling-gwc-") as directory:
        profile_markup(Path(directory))
    # The mobile target compiles both WASM apps used by the isolated browser tests.
    run("go", "run", "./tools/build", "-target", "mobile")
    output = run("go", "test", "-v", "-count=1", "-run=^TestComposerEditsReuseLoadedThreads$", "./internal/e2e")
    edits = EDIT.findall(output)
    if {name for name, _, _ in edits} != {"studio", "mobile"}:
        raise RuntimeError(f"Missing composer measurements in browser test output:\n{output}")
    for name, ms, reads in edits:
        report("render.composer", f"{name}: median input-to-commit for a 400-turn thread, {reads} history reads in 12 edits.",
               float(ms), "internal/e2e/render_perf_test.go", "TestComposerEditsReuseLoadedThreads")


if __name__ == "__main__":
    main()
