"""Content-free operational events shared by Studio processes and local maintenance tools."""
from __future__ import annotations

import asyncio
import atexit
import contextvars
import json
import logging
import os
import queue
import re
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "internal" / "diagnostics" / "schema.sql"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_level_rank = {level: rank for rank, level in enumerate(LEVELS)}
_minimum_level = _level_rank.get(os.environ.get("INKLING_LOG_LEVEL", "DEBUG").upper(), 0)
request_id = contextvars.ContextVar("request_id", default=None)
recovery_id = contextvars.ContextVar("recovery_id", default=None)
_pending = queue.Queue(maxsize=4096)
_lock = threading.Lock()
_writer = None


def now_ms():
    return time.time_ns() // 1_000_000


def database():
    path = Path(os.environ.get("INKLING_DIAGNOSTICS_DB") or ROOT / "logs" / "diagnostics.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=3)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        return conn
    except BaseException:
        conn.close()
        raise


def _fallback(message, rows=()):
    if sys.stderr is not None:
        print(json.dumps({"level": "WARNING", "component": "diagnostics", "message": message}), file=sys.stderr)
        for row in rows:
            if row is not None:
                print(json.dumps(row), file=sys.stderr)


def _write():
    conn = None
    while True:
        rows = [_pending.get()]
        while len(rows) < 128:
            try:
                rows.append(_pending.get_nowait())
            except queue.Empty:
                break
        stopping = rows[-1] is None
        try:
            if conn is None:
                conn = database()
            with conn:
                for row in rows:
                    if row is not None:
                        columns = ",".join(row)
                        values = ",".join("?" for _ in row)
                        conn.execute(f"INSERT INTO events ({columns}) VALUES ({values})", tuple(row.values()))
        except (OSError, sqlite3.Error) as exc:
            _fallback(f"Could not persist {len(rows)} diagnostic records ({type(exc).__name__}). Check disk space and log directory permissions.", rows)
            if conn is not None:
                conn.close()
                conn = None
        finally:
            for _ in rows:
                _pending.task_done()
        if stopping:
            if conn is not None:
                conn.close()
            return


def _shutdown():
    if _writer is not None and _writer.is_alive():
        _pending.put(None)
        _writer.join(timeout=4)


atexit.register(_shutdown)


def source_name(filename):
    path = Path(filename)
    if path.is_relative_to(ROOT):
        relative = path.relative_to(ROOT)
        if relative.parts and not relative.parts[0].startswith("."):
            return relative.as_posix()
    return path.name


def run_cli(component, operation):
    start = time.perf_counter()
    record("INFO", component, "command.started", "Command started.")
    try:
        result = operation()
    except Exception as exc:
        record("ERROR", component, "command.failed", "Command failed before completion.", error=exc)
        raise
    record("INFO" if not result else "ERROR", component, "command.finished", "Command finished.",
           status=result or 0, duration_ms=round((time.perf_counter() - start) * 1000, 2))
    return result


def record(level, component, event, message, *, error=None, hint=None, method=None,
           route=None, status=None, duration_ms=None, source=None, line=None, function=None):
    """Callers supply developer-written messages and route templates, never payloads."""
    global _writer
    if _level_rank[level] < _minimum_level:
        return
    if source is None:
        frame = sys._getframe(1)
        source, line, function = frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name
    row = dict(timestamp_ms=now_ms(), pid=os.getpid(), level=level, component=component,
               event=event, message=message, source=source_name(source), line=line, function=function)
    optional = dict(request_id=request_id.get(), recovery_id=recovery_id.get(), hint=hint,
                    method=method, route=route, status=status, duration_ms=duration_ms)
    if error is not None:
        cause = error.__cause__ or error
        optional["error_type"] = type(cause).__name__
        frames = list(traceback.walk_tb(cause.__traceback__))
        locations = [(source_name(f.f_code.co_filename), n, f.f_code.co_name) for f, n in frames]
        # Publish static, developer-authored reasons only. Dynamic exceptions may
        # contain prompt text, filesystem paths, arguments or remote responses.
        if frames:
            code = frames[-1][0].f_code
            reason = getattr(cause, "detail", None)
            if reason is None and len(cause.args) == 1:
                reason = cause.args[0]
            if (isinstance(reason, str) and 0 < len(reason) <= 240
                    and Path(code.co_filename).is_relative_to(ROOT / "inkling_server")
                    and reason in (value for value in code.co_consts if isinstance(value, str))
                    and reason not in row["message"]):
                row["message"] += " " + reason
        optional["frames"] = json.dumps(locations[-12:])
        if locations:
            row["source"], row["line"], row["function"] = locations[-1]
        if isinstance(cause, FileNotFoundError):
            optional["hint"] = "Check that the configured file exists and is readable by the service."
        elif isinstance(cause, PermissionError):
            optional["hint"] = "Check file ownership and access permissions for this operation."
        elif isinstance(cause, ModuleNotFoundError) and re.fullmatch(r"[a-zA-Z0-9_.]{1,80}", cause.name or ""):
            row["message"] += f" Missing Python module {cause.name}."
        elif isinstance(cause, sqlite3.Error):
            row["message"] += f" SQLite returned {getattr(cause, 'sqlite_errorname', 'an error')}."
        if isinstance(cause, OSError) and cause.errno is not None:
            row["message"] += f" (OS error {cause.errno}: {os.strerror(cause.errno)})"
    row.update({k: v for k, v in optional.items() if v is not None})
    with _lock:
        if _writer is None:
            _writer = threading.Thread(target=_write, daemon=True, name="diagnostics-writer")
            _writer.start()
    try:
        _pending.put_nowait(row)
    except queue.Full:
        _fallback("Diagnostic queue is full. Writing the event to stderr.", [row])


class StudioLogHandler(logging.Handler):
    def emit(self, entry):
        level = LEVELS[sum(entry.levelno >= threshold for threshold in (20, 30, 40))]
        # Format strings are authored in source. Arguments may contain prompts or keys.
        if entry.name.startswith("inkling_server") and entry.args:
            template = str(entry.msg).split("%", 1)[0].strip(" :;,")
        else:
            template = {"uvicorn.error": "ASGI server reported a runtime error.",
                        "asyncio": "Async task or transport failed."}.get(entry.name, "Application log event.")
        record(level, entry.name, "application.log", template or "Application log event",
               source=entry.pathname, line=entry.lineno, function=entry.funcName,
               error=entry.exc_info[1] if entry.exc_info else None)


def capture_application_logs():
    logger = logging.getLogger("inkling_server")
    if not any(isinstance(handler, StudioLogHandler) for handler in logger.handlers):
        logger.addHandler(StudioLogHandler())
        logger.setLevel(logging.DEBUG)
    for name in ("uvicorn.error", "asyncio"):
        runtime_logger = logging.getLogger(name)
        if not any(isinstance(handler, StudioLogHandler) for handler in runtime_logger.handlers):
            handler = StudioLogHandler(logging.WARNING)
            runtime_logger.addHandler(handler)


class RequestDiagnostics:
    def __init__(self, app, component="backend"):
        self.app = app
        self.component = component

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "lifespan":
            try:
                await self.app(scope, receive, send)
            except Exception as exc:
                record("ERROR", self.component, "lifespan.failed", "Service initialization or shutdown failed.", error=exc)
                raise
            return
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers", ())).get(b"x-request-id", b"")
        identifier = incoming.decode("ascii") if re.fullmatch(b"[0-9a-f]{32}", incoming) else uuid.uuid4().hex
        token = request_id.set(identifier)
        scope["diagnostic_id"] = identifier
        operation_token = recovery_id.set(None)
        start = time.perf_counter()
        status = None
        failure = None
        method = "WS" if kind == "websocket" else scope.get("method")
        if method not in {"GET","POST","PUT","DELETE","PATCH","HEAD","OPTIONS","WS"}:
            method = "OTHER"

        async def observe(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", ()), (b"x-request-id", identifier.encode())]}
            elif message["type"] == "websocket.close":
                status = message.get("code", 1000)
            await send(message)

        try:
            await self.app(scope, receive, observe)
        except asyncio.CancelledError:
            status = 499
            raise
        except Exception as exc:
            failure = exc
            raise
        finally:
            route = getattr(scope.get("route"), "path", None) or "<unmatched>"
            status = status or (500 if failure else None)
            detail = scope.get("diagnostic_error")
            if detail:
                failure = detail
            if kind == "websocket":
                level = "ERROR" if failure or status == 1011 else "WARNING" if status == 1008 else "INFO"
            else:
                if (status or 0) >= 500 or (failure and not detail):
                    level = "ERROR"
                elif (status or 0) >= 400:
                    level = "WARNING"
                else:
                    level = "DEBUG" if method == "GET" else "INFO"
            operation = f"{method} {route}"
            message = f"{operation} finished" + (f" with status {status}." if status else ".")
            if scope.get("diagnostic_reason"):
                message += " " + scope["diagnostic_reason"]
            hint = None
            if level in ("WARNING", "ERROR"):
                hint = {400: "Check the request parameters against the endpoint schema.",
                        403: "Check the request origin and host.",
                        404: "Check the route and resource identifier.",
                        409: "Check the current service and model state.",
                        422: "Check the required request fields and types.",
                        503: "Check the model or worker availability."}.get(status, "Inspect the source frames and preceding events with this request ID.")
            operation = scope.get("diagnostic_tool")
            event = "tool." + operation if operation else "request.finished"
            endpoint = getattr(scope.get("endpoint"), "__code__", None)
            location = {} if endpoint is None else {
                "source": endpoint.co_filename, "line": endpoint.co_firstlineno, "function": endpoint.co_name}
            record(level, self.component, event, message, method=method, route=route, **location,
                   status=status, duration_ms=round((time.perf_counter()-start)*1000, 2), error=failure, hint=hint)
            recovery_id.reset(operation_token)
            request_id.reset(token)

