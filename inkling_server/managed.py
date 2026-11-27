"""Own the service lifecycle and replace only this supervisor's inference worker on recovery."""
import argparse
import contextlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time
import uuid
from urllib.request import ProxyHandler, build_opener

from .diagnostics import capture_application_logs, database, now_ms, record, recovery_id


def serve_worker(host, port, stop, channel, job, load_model):
    # An abruptly closed desktop/supervisor must not leave a GPU worker behind.
    parent = multiprocessing.parent_process()

    def watch_parent():
        parent.join()
        os._exit(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    recovery_id.set(job)
    try:
        import uvicorn
        from .app import app, service

        class Worker(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    if load_model:
                        try:
                            await service.load()
                        except Exception as exc:
                            record("ERROR", "recovery", "model.reload_failed", "The new worker could not load the configured model.",
                                   error=exc, hint="Check model settings and available GPU memory.")
                            channel.send("load_failed")
                            return
                    channel.send("ready")

        server = Worker(uvicorn.Config(app, host=host, port=port, access_log=False, timeout_graceful_shutdown=10))
        capture_application_logs()

        def watch_stop():
            stop.wait()
            server.should_exit = True

        threading.Thread(target=watch_stop, daemon=True).start()
        server.run()
    except (Exception, SystemExit) as exc:
        record("ERROR", "supervisor", "worker.start_failed", "Inference worker startup or execution failed.",
               error=exc, hint="Inspect the deepest source frame and the startup log.")
        raise
    finally:
        channel.close()


def stop_worker(process, signal):
    if process.is_alive():
        signal.set()
        process.join(15)
    if process.is_alive():
        record("WARNING", "supervisor", "worker.stop_timeout", "Worker missed its graceful shutdown deadline. Terminating the owned process.")
        process.kill()
    process.join()


def finish(db, job, success, detail, pid):
    with db:
        db.execute("UPDATE recoveries SET status=?, finished_ms=?, new_pid=?, detail=? WHERE id=?",
                   ("succeeded" if success else "failed", now_ms(), pid, detail, job))
    record("INFO" if success else "ERROR", "supervisor", "recovery.finished", detail)


@contextlib.contextmanager
def manager_lock(db, port):
    # Each worker needs a fresh listening socket: Windows associates an accepted
    # listener with one IO completion port for its entire lifetime.
    db_path = Path(db.execute("PRAGMA database_list").fetchone()["file"])
    with db_path.with_name(f"{db_path.name}.{port}.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("An Inkling supervisor already manages this port.") from exc
        yield


def queue_crash_recovery(db, instance, port, pid):
    job = uuid.uuid4().hex
    with db:
        cursor = db.execute(
            "INSERT OR IGNORE INTO recoveries(id,instance,port,action,status,requested_ms,old_pid,detail) "
            "VALUES(?,?,?,'restart','queued',?,?,?)",
            (job, instance, port, now_ms(), pid, "An unexpected worker exit triggered automatic recovery."))
    if cursor.rowcount:
        token = recovery_id.set(job)
        record("WARNING", "supervisor", "recovery.auto_requested", "Replacing a worker that exited unexpectedly.")
        recovery_id.reset(token)


def check_replacement(opener, health, outcome, load_model, expected_pid):
    if outcome == "load_failed":
        return False, "Worker restarted but model reload failed. Inspect model.reload_failed."
    try:
        with opener.open(health, timeout=5) as response:
            status = json.load(response)
        acceptable_states = {"loaded"} if load_model else {"unloaded", "loading", "loaded", "unloading"}
        if status.get("worker_pid") == expected_pid and status.get("state") in acceptable_states:
            return True, "Replacement worker passed the status check."
    except (OSError, ValueError, KeyError) as exc:
        record("ERROR", "supervisor", "health.failed", "Could not read the replacement worker's status.", error=exc)
    return False, "Worker restarted but the status check failed. Inspect request.finished and health.failed events."


def supervise(host, port, closing):
    ctx = multiprocessing.get_context("spawn")
    instance = uuid.uuid4().hex
    with contextlib.closing(database()) as db, manager_lock(db, port):
        probe_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        if ":" in probe_host:
            probe_host = f"[{probe_host}]"
        health = f"http://{probe_host}:{port}/api/status"
        opener = build_opener(ProxyHandler({}))
        with db:
            db.execute("UPDATE recoveries SET status='failed',finished_ms=?,detail='Manager stopped before completion.' "
                       "WHERE port=? AND status IN ('queued','running')", (now_ms(), port))
            db.execute("INSERT OR REPLACE INTO managers VALUES (?,?,?)", (port, instance, now_ms()))
        process = channel = job = None
        start = True
        load_model = False
        ready_once = False
        deadline = 0
        heartbeat = 0
        next_auto_retry = 0
        try:
            while not closing.is_set():
                if time.monotonic() >= heartbeat:
                    with db:
                        db.execute("UPDATE managers SET heartbeat_ms=? WHERE instance=?", (now_ms(), instance))
                    heartbeat = time.monotonic() + 2
                if start:
                    stop = ctx.Event()
                    channel, writer = ctx.Pipe(duplex=False)
                    process = ctx.Process(target=serve_worker, args=(host, port, stop, writer, job, load_model))
                    process.start()
                    writer.close()
                    deadline = time.monotonic() + (600 if load_model else 90)
                    start = False
                if channel and channel.poll():
                    try:
                        outcome = channel.recv()
                    except EOFError:
                        outcome = "exited"
                    channel.close()
                    channel = None
                    if outcome != "exited":
                        success, detail = check_replacement(opener, health, outcome, load_model, process.pid)
                        ready_once = ready_once or success
                        deadline = 0
                        if job:
                            finish(db, job, success, detail, process.pid)
                            job = None
                            recovery_id.set(None)
                if process and (not process.is_alive() or (deadline and time.monotonic() >= deadline)):
                    stop_worker(process, stop)
                    detail = f"Inference worker exited or missed its startup deadline (exit code {process.exitcode})."
                    record("ERROR", "supervisor", "worker.unavailable", detail, hint="Inspect worker.start_failed and request recovery after correcting the cause.")
                    if (not job and ready_once and process.exitcode != 0 and not closing.is_set()
                            and time.monotonic() >= next_auto_retry):
                        queue_crash_recovery(db, instance, port, process.pid)
                        next_auto_retry = time.monotonic() + 60
                    if job:
                        finish(db, job, False, detail, process.pid)
                        job = None
                        recovery_id.set(None)
                    process.close()
                    process = None
                    if channel:
                        channel.close()
                        channel = None
                    if not ready_once:
                        raise RuntimeError(detail)
                if job is None:
                    row = db.execute("SELECT id,action FROM recoveries WHERE instance=? AND status='queued'", (instance,)).fetchone()
                    if row:
                        job, action = row
                        recovery_id.set(job)
                        with db:
                            db.execute("UPDATE recoveries SET status='running',old_pid=COALESCE(old_pid,?),detail='Stopping the existing worker.' WHERE id=?",
                                       (process.pid if process else None, job))
                        if process:
                            stop_worker(process, stop)
                            process.close()
                            process = None
                        if channel:
                            channel.close()
                            channel = None
                        load_model = action == "restart_and_load"
                        start = True
                        continue
                closing.wait(0.4)
        finally:
            if process:
                stop_worker(process, stop)
                process.close()
            if channel:
                channel.close()
            with db:
                db.execute("DELETE FROM managers WHERE instance=?", (instance,))
                db.execute("UPDATE recoveries SET status='failed',finished_ms=?,detail='Manager stopped before completion.' "
                           "WHERE instance=? AND status IN ('queued','running')", (now_ms(), instance))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--watch-stdin", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    closing = threading.Event()
    if args.watch_stdin:
        # Give spawned workers an independent stdin. A pending read on an
        # inherited Windows pipe can block Python during interpreter startup.
        control = os.dup(sys.stdin.fileno())
        with open(os.devnull, "rb") as empty:
            os.dup2(empty.fileno(), sys.stdin.fileno())
        def watch_host():
            with os.fdopen(control, "rb") as pipe:
                pipe.read()
            closing.set()
        threading.Thread(target=watch_host, daemon=True).start()
    try:
        supervise(args.host, args.port, closing)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        record("ERROR", "supervisor", "manager.failed", "Backend manager could not run.", error=exc,
               hint="Check listener availability, database permissions, and worker startup events.")
        raise


if __name__ == "__main__":
    main()

