"""Read-only local filesystem tools for Inkling Studio chat."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "target",
}

MAX_READ_SCAN_BYTES = 4 * 1024 * 1024
MAX_SEARCH_FILE_BYTES = 1 * 1024 * 1024
MAX_SEARCH_FILES_SCANNED = 2000

FS_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fs_list_dir",
            "description": "List files and subfolders in a local directory. Use this to inspect project structure or sibling files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path to list (for example C:\\Users\\name\\Desktop\\project or ~).",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "When true, walk subdirectories up to max_depth (skipping .git, node_modules, .venv, __pycache__). Default false.",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum recursion depth when recursive is true (1-5, default 2).",
                    },
                    "include_hidden": {
                        "type": "boolean",
                        "description": "Include hidden/dot entries (default false).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of entries to return (1-500, default 200).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_read_file",
            "description": "Read text contents of a local file. Supports optional 1-based start_line and end_line for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to read (for example C:\\Users\\name\\Desktop\\project\\README.md).",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based first line number to include.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based inclusive last line number to include.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (200-60000, default 24000).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_find_files",
            "description": "Find files in a local directory by filename glob pattern and/or search for text inside files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Root directory path to search.",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Case-insensitive filename glob pattern (e.g. '*.py', 'README*', '*warp*'). Default '*'.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive substring to search inside matching text files.",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum directory depth to search (1-8, default 4).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum matches to return (1-200, default 80).",
                    },
                },
                "required": ["path"],
            },
        },
    },
]

FS_TOOL_NAMES = {tool["function"]["name"] for tool in FS_TOOLS}


def _resolve_path(raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("A non-empty path string is required.")
    cleaned = raw_path.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ValueError("A non-empty path string is required.")
    return Path(os.path.expanduser(cleaned)).resolve()


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _is_binary_file(path: Path) -> bool:
    with path.open("rb") as handle:
        sample = handle.read(8192)
    return b"\x00" in sample


def fs_list_dir(
    path: str,
    recursive: bool = False,
    max_depth: int = 2,
    include_hidden: bool = False,
    limit: int = 200,
) -> dict[str, Any]:
    target = _resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: {target}")
    if target.is_file():
        raise ValueError(
            f"Path is a file, not a directory: {target}. Call fs_read_file on this path or fs_list_dir on '{target.parent}'."
        )
    if not target.is_dir():
        raise ValueError(f"Path is not a directory: {target}")

    recursive = bool(recursive)
    max_depth = _clamp_int(max_depth, 2, 1, 5)
    include_hidden = bool(include_hidden)
    limit = _clamp_int(limit, 200, 1, 500)

    entries: list[dict[str, Any]] = []
    truncated = False

    def walk(current: Path, depth: int) -> None:
        nonlocal truncated
        try:
            children = sorted(
                current.iterdir(),
                key=lambda item: (not item.is_dir(), item.name.lower()),
            )
        except PermissionError:
            return
        for child in children:
            name = child.name
            if not include_hidden and name.startswith("."):
                continue
            is_symlink = child.is_symlink()
            is_dir = child.is_dir()
            if recursive and depth > 1 and is_dir and name in SKIP_DIRS:
                continue
            if len(entries) >= limit:
                truncated = True
                return
            rel = str(child.relative_to(target))
            item: dict[str, Any] = {
                "name": rel,
                "path": str(child),
                "type": "dir" if is_dir else ("symlink" if is_symlink else "file"),
            }
            if not is_dir:
                try:
                    item["size_bytes"] = child.stat().st_size
                except OSError:
                    item["size_bytes"] = None
            entries.append(item)
            if recursive and is_dir and not is_symlink and depth < max_depth and name not in SKIP_DIRS:
                walk(child, depth + 1)
                if truncated:
                    return

    walk(target, 1)
    return {
        "path": str(target),
        "recursive": recursive,
        "entries": entries,
        "total_returned": len(entries),
        "truncated": truncated,
    }


def fs_read_file(
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    max_chars: int = 24000,
) -> dict[str, Any]:
    target = _resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"File does not exist: {target}")
    if target.is_dir():
        raise ValueError(f"Path is a directory, not a file: {target}. Call fs_list_dir on this path instead.")
    if not target.is_file():
        raise ValueError(f"Path is not a regular file: {target}")

    size_bytes = target.stat().st_size
    if _is_binary_file(target):
        return {
            "path": str(target),
            "size_bytes": size_bytes,
            "binary": True,
            "error": "File appears to be binary and cannot be read as plain text.",
        }

    max_chars = _clamp_int(max_chars, 24000, 200, 60000)
    start = _clamp_int(start_line, 1, 1, 10_000_000) if start_line is not None else 1
    end = _clamp_int(end_line, 10_000_000, start, 10_000_000) if end_line is not None else None

    collected: list[str] = []
    collected_chars = 0
    total_lines = 0
    last_included_line = start - 1
    truncated = False
    scanned_bytes = 0

    with target.open("rb") as raw_handle:
        for raw_line in raw_handle:
            scanned_bytes += len(raw_line)
            total_lines += 1
            if total_lines < start:
                if scanned_bytes >= MAX_READ_SCAN_BYTES:
                    truncated = True
                    break
                continue
            if end is not None and total_lines > end:
                continue
            line_text = raw_line.decode("utf-8", errors="replace").replace("\r\n", "\n")
            if collected_chars + len(line_text) > max_chars:
                remaining = max_chars - collected_chars
                if remaining > 0:
                    collected.append(line_text[:remaining])
                    collected_chars += remaining
                    last_included_line = total_lines
                truncated = True
                break
            collected.append(line_text)
            collected_chars += len(line_text)
            last_included_line = total_lines
            if scanned_bytes >= MAX_READ_SCAN_BYTES:
                truncated = True
                break

    if end is not None and total_lines > end:
        truncated = True

    return {
        "path": str(target),
        "size_bytes": size_bytes,
        "total_lines_seen": total_lines,
        "start_line": start,
        "end_line": max(start, last_included_line) if collected else start,
        "truncated": truncated,
        "content": "".join(collected),
    }


def fs_find_files(
    path: str,
    pattern: str = "*",
    query: str | None = None,
    max_depth: int = 4,
    limit: int = 80,
) -> dict[str, Any]:
    target = _resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: {target}")
    if target.is_file():
        raise ValueError(
            f"Path is a file, not a directory: {target}. Call fs_read_file on this path or fs_find_files on '{target.parent}'."
        )
    if not target.is_dir():
        raise ValueError(f"Path is not a directory: {target}")

    glob_pat = (pattern or "*").strip().lower() or "*"
    needle = query.strip().lower() if isinstance(query, str) and query.strip() else None
    max_depth = _clamp_int(max_depth, 4, 1, 8)
    limit = _clamp_int(limit, 80, 1, 200)

    matches: list[dict[str, Any]] = []
    files_scanned = 0
    truncated = False

    def walk(current: Path, depth: int) -> None:
        nonlocal files_scanned, truncated
        try:
            children = sorted(current.iterdir(), key=lambda item: item.name.lower())
        except PermissionError:
            return
        for child in children:
            name = child.name
            if name.startswith(".") and name != ".env.example":
                continue
            if child.is_dir():
                if child.is_symlink() or name in SKIP_DIRS or depth >= max_depth:
                    continue
                walk(child, depth + 1)
                if truncated:
                    return
                continue
            if not child.is_file():
                continue
            files_scanned += 1
            if files_scanned > MAX_SEARCH_FILES_SCANNED:
                truncated = True
                return
            rel = str(child.relative_to(target))
            if not (fnmatch.fnmatch(name.lower(), glob_pat) or fnmatch.fnmatch(rel.replace("\\", "/").lower(), glob_pat)):
                continue
            if needle is None:
                if len(matches) >= limit:
                    truncated = True
                    return
                try:
                    size = child.stat().st_size
                except OSError:
                    size = None
                matches.append({"name": rel, "path": str(child), "size_bytes": size})
                continue
            try:
                if child.stat().st_size > MAX_SEARCH_FILE_BYTES or _is_binary_file(child):
                    continue
                with child.open("r", encoding="utf-8", errors="replace") as handle:
                    for lineno, line in enumerate(handle, start=1):
                        if needle in line.lower():
                            if len(matches) >= limit:
                                truncated = True
                                return
                            matches.append({
                                "name": rel,
                                "path": str(child),
                                "line": lineno,
                                "snippet": line.strip()[:240],
                            })
            except OSError:
                continue

    walk(target, 1)
    return {
        "path": str(target),
        "pattern": pattern or "*",
        "query": query if needle else None,
        "matches": matches,
        "total_returned": len(matches),
        "truncated": truncated,
    }


def call_fs_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments if isinstance(arguments, dict) else {}
    if name == "fs_list_dir":
        return fs_list_dir(
            path=args.get("path", ""),
            recursive=args.get("recursive", False),
            max_depth=args.get("max_depth", 2),
            include_hidden=args.get("include_hidden", False),
            limit=args.get("limit", 200),
        )
    if name == "fs_read_file":
        return fs_read_file(
            path=args.get("path", ""),
            start_line=args.get("start_line"),
            end_line=args.get("end_line"),
            max_chars=args.get("max_chars", 24000),
        )
    if name == "fs_find_files":
        return fs_find_files(
            path=args.get("path", ""),
            pattern=args.get("pattern", "*"),
            query=args.get("query"),
            max_depth=args.get("max_depth", 4),
            limit=args.get("limit", 80),
        )
    raise ValueError(f"Unknown filesystem tool: {name}")
