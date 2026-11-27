"""Local diagnostics and recovery CLI / MCP stdio server (standard library only)."""
import argparse
from contextlib import closing
import json
import re
import sqlite3
import sys
import time
import uuid

from .diagnostics import LEVELS, database, now_ms

FILTERS = ("id", "level", "component", "event", "request_id", "recovery_id", "route", "method", "status", "error_type", "pid")
SORTS = ("timestamp_ms", "duration_ms", "status", "component", "level", "id")
ACTIONS = ("restart", "restart_and_load")
PORT = {"type": "integer", "minimum": 1, "maximum": 65535, "default": 8297}
JOB_ID = {"type": "string", "pattern": "^[0-9a-f]{32}$"}


def tool(name, description, properties, required=()):
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": properties, "required": list(required), "additionalProperties": False}}


TOOLS = [
    tool("inkling_log_query", "Search local diagnostics. Follow a request_id or recovery_id to correlate failures. Times are Unix milliseconds.", {
        **{k: {"type": "integer" if k in ("status", "pid", "id") else "string"} for k in FILTERS},
        "level": {"enum": LEVELS}, "since_ms": {"type": "integer"}, "until_ms": {"type": "integer"},
        "sort": {"enum": SORTS}, "order": {"enum": ["asc", "desc"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200}}),
    tool("inkling_recover", "Reset runtime state by replacing the managed inference worker. Active work stops. restart_and_load also retries loading the configured model. Poll inkling_recovery_status with the returned ID.", {
        "port": PORT, "action": {"enum": ACTIONS}, "id": {**JOB_ID, "description": "Optional idempotency key, 32 lowercase hex digits."}}, ("action",)),
    tool("inkling_recovery_status", "Read one recovery by ID, or recent recovery attempts and supervisor availability for a port.", {
        "port": PORT, "id": JOB_ID}),
]


def validated(name, args):
    schema = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
    if schema is None:
        raise ValueError("Unknown maintenance tool.")
    if not isinstance(args, dict) or set(args) - schema["properties"].keys() or set(schema["required"]) - args.keys():
        raise ValueError("Invalid arguments. Check the required and supported fields in tools/list.")
    for key, value in args.items():
        rule = schema["properties"][key]
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"{key} must be one of {', '.join(rule['enum'])}.")
        if rule.get("type") == "integer":
            if type(value) is not int or not rule.get("minimum", -(2**63)) <= value <= rule.get("maximum", 2**63-1):
                raise ValueError(f"{key} must be an integer in the supported range.")
        if rule.get("type") == "string":
            if not isinstance(value, str) or len(value) > 256 or ("pattern" in rule and not re.fullmatch(rule["pattern"], value)):
                raise ValueError(f"{key} must match the documented string format.")


def query(db, args):
    conditions, values = [], []
    for field in FILTERS:
        if field in args:
            conditions.append(f"{field}=?")
            values.append(args[field])
    for field, operator in (("since_ms", ">="), ("until_ms", "<=")):
        if field in args:
            conditions.append("timestamp_ms" + operator + "?")
            values.append(args[field])
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    sort, direction = args.get("sort", "timestamp_ms"), args.get("order", "desc")
    if sort == "level":
        sort = "CASE level WHEN 'DEBUG' THEN 0 WHEN 'INFO' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END"
    rows = db.execute(f"SELECT * FROM events{where} ORDER BY {sort} {direction},id {direction} LIMIT ?",
                      [*values, args.get("limit", 25)])
    events = [{k: row[k] for k in row.keys() if row[k] is not None} for row in rows]
    for event in events:
        if "frames" in event:
            event["frames"] = json.loads(event["frames"])
    return {"events": events}


def call(name, args):
    validated(name, args)
    with closing(database()) as db, db:
        if name == "inkling_log_query":
            return query(db, args)
        port = args.get("port", 8297)
        db.execute("BEGIN IMMEDIATE")
        manager = db.execute("SELECT instance FROM managers WHERE port=? AND heartbeat_ms>=?", (port, now_ms()-35_000)).fetchone()
        if name == "inkling_recovery_status":
            if "id" in args:
                row = db.execute("SELECT * FROM recoveries WHERE id=?", (args["id"],)).fetchone()
                if row is None:
                    raise ValueError("Unknown recovery ID. List recent attempts for the service port.")
                live = db.execute("SELECT 1 FROM managers WHERE instance=? AND heartbeat_ms>=?",
                                  (row["instance"], now_ms()-35_000)).fetchone()
                result = {"managed": bool(live), "recovery": dict(row)}
                if not live and row["status"] in ("queued", "running"):
                    result["warning"] = "The manager stopped responding before it confirmed the outcome."
                return result
            rows = db.execute("SELECT * FROM recoveries WHERE port=? ORDER BY requested_ms DESC LIMIT 20", (port,))
            return {"managed": bool(manager), "recoveries": [dict(row) for row in rows]}
        job = args.get("id", uuid.uuid4().hex)
        previous = db.execute("SELECT * FROM recoveries WHERE id=?", (job,)).fetchone()
        if previous:
            if previous["action"] != args["action"] or previous["port"] != port:
                raise ValueError("This recovery ID already belongs to another action or port.")
            return dict(previous)
        if not manager:
            raise ValueError("No active Inkling manager for this port. Start Studio with its launcher and check the port before retrying.")
        active = db.execute("SELECT * FROM recoveries WHERE instance=? AND status IN ('queued','running')", (manager[0],)).fetchone()
        if active:
            if active["action"] == args["action"] and "id" not in args:
                return dict(active)
            raise ValueError(f"Recovery {active['id']} is already active. Poll that ID before requesting another restart.")
        db.execute("INSERT INTO recoveries(id,instance,port,action,status,requested_ms,detail) VALUES(?,?,?,?,'queued',?,?)",
                   (job, manager[0], port, args["action"], now_ms(), "Waiting for the manager to replace the inference worker."))
        return dict(db.execute("SELECT * FROM recoveries WHERE id=?", (job,)).fetchone())


def rpc(message):
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid JSON-RPC request."}}
    if "id" not in message:
        return None
    reply = {"jsonrpc": "2.0", "id": message["id"]}
    method = message.get("method")
    params = message.get("params", {})
    if not isinstance(params, dict):
        return {**reply, "error": {"code": -32602, "message": "params must be an object."}}
    if method == "initialize":
        version = params.get("protocolVersion")
        result = {"protocolVersion": version if version in ("2024-11-05","2025-03-26","2025-06-18") else "2025-06-18",
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "inkling-maintenance", "version": "1.0.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "ping":
        result = {}
    elif method == "tools/call":
        try:
            output = call(params.get("name"), params.get("arguments", {}))
            result = {"content": [{"type": "text", "text": json.dumps(output)}], "isError": False}
        except (ValueError, OSError, sqlite3.Error) as exc:
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    else:
        return {**reply, "error": {"code": -32601, "message": "Unknown method."}}
    return {**reply, "result": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stdio")
    logs = commands.add_parser("logs")
    for key, rule in TOOLS[0]["inputSchema"]["properties"].items():
        logs.add_argument("--"+key.replace("_","-"), type=int if rule.get("type")=="integer" else str, default=argparse.SUPPRESS)
    recover = commands.add_parser("recover")
    recover.add_argument("--action", choices=ACTIONS, default="restart")
    recover.add_argument("--wait", action="store_true", dest="wait")
    status = commands.add_parser("status")
    for command in (recover, status):
        command.add_argument("--port", type=int, default=8297)
        command.add_argument("--id", default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "stdio":
        for line in sys.stdin:
            try:
                response = rpc(json.loads(line))
            except ValueError:
                response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON."}}
            if response is not None:
                print(json.dumps(response), flush=True)
        return 0
    wait = args.pop("wait", False)
    try:
        result = call({"logs":"inkling_log_query", "recover":"inkling_recover", "status":"inkling_recovery_status"}[command], args)
        while wait and result["status"] in ("queued", "running"):
            time.sleep(0.5)
            state = call("inkling_recovery_status", {"id":result["id"]})
            if not state["managed"] and state["recovery"]["status"] in ("queued", "running"):
                raise ValueError("The manager stopped responding during recovery. Check the supervisor logs.")
            result = state["recovery"]
        print(json.dumps(result, indent=2))
        return int(result.get("status") == "failed")
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

