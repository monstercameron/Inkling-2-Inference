"""Universal plug-and-play extension registry for Inkling Studio.

Provides one clean, declarative API to register and discover:
- ToolGroup / @registry.tool : OpenAI-compatible function tools (sync or async)
- SkillDefinition            : System/skill instructions injected automatically into chat turns
- ModelAdapter               : Pluggable inference engines exposed via /v1/models and /v1/chat/completions
- FeaturePlugin              : Self-contained feature bundles combining tools, skills, models,
                               FastAPI routes, lifecycle hooks, and status reporters

Drop-in plugins placed under `<repo>/plugins/*.py` (excluding names starting with `_`)
exporting `register(registry)` or `PLUGIN = FeaturePlugin(...)` are discovered and wired
automatically on startup—making them immediately available to KnowLine System-1 routing,
the GoWebComponents desktop/web/mobile clients, and OpenAI /v1 callers with zero core edits.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")


def _validate_id(value: str, label: str) -> str:
    clean = str(value or "").strip()
    if not _ID_RE.match(clean):
        raise ValueError(f"Invalid {label} '{value}'. Use 1-64 lowercase letters, digits, '_' or '-', starting with a letter.")
    return clean


@dataclass
class ToolGroup:
    """A named collection of OpenAI function tools backed by a sync or async handler."""

    id: str
    label: str
    tools: list[dict[str, Any]]
    handler: Callable[[str, dict[str, Any]], Any]
    description: str = ""
    parallel_safe: bool = True
    laptop_only: bool = False
    enabled: bool = True
    source: str = "plugin"

    def tool_names(self) -> list[str]:
        out: list[str] = []
        for t in self.tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                out.append(str(fn["name"]))
        return out

    def to_metadata(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "tool_count": len(self.tools),
            "tools": self.tool_names(),
            "parallel_safe": self.parallel_safe,
            "laptop_only": self.laptop_only,
            "enabled": self.enabled,
            "source": self.source,
        }


@dataclass
class SkillDefinition:
    """A pluggable skill or system instruction block injected into chat completions."""

    name: str
    instructions: str
    description: str = ""
    group: str | None = None
    system_prompt: str | None = None
    modes: tuple[str, ...] = ("all",)  # "all" | "dialog" | "standard"
    enabled: bool = True
    source: str = "plugin"

    def applies_to(self, *, dialog_mode: bool = False) -> bool:
        if not self.enabled:
            return False
        if "all" in self.modes or not self.modes:
            return True
        target = "dialog" if dialog_mode else "standard"
        return target in self.modes

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "instructions": self.instructions,
            "description": self.description,
            "group": self.group,
            "system_prompt": self.system_prompt,
            "modes": list(self.modes),
            "enabled": self.enabled,
            "source": self.source,
        }


@dataclass
class ModelAdapter:
    """A pluggable LLM inference backend registered with ModelService & /v1/models."""

    id: str
    label: str
    loader: Callable[[Any, threading.Event, Callable[[dict[str, Any]], None] | None], Any]
    owned_by: str = "local"
    description: str = ""
    capabilities: dict[str, Any] = field(default_factory=dict)
    default: bool = False
    source: str = "plugin"

    def to_openai_model(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "model",
            "created": 0,
            "owned_by": self.owned_by,
        }

    def to_metadata(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "owned_by": self.owned_by,
            "description": self.description,
            "capabilities": dict(self.capabilities),
            "default": self.default,
            "source": self.source,
        }


@dataclass
class FeaturePlugin:
    """Self-contained feature bundle combining tools, skills, models, routes, and lifecycle hooks."""

    id: str
    name: str
    version: str = "1.0.0"
    description: str = ""
    tool_groups: list[ToolGroup] = field(default_factory=list)
    skills: list[SkillDefinition] = field(default_factory=list)
    models: list[ModelAdapter] = field(default_factory=list)
    router: Any | None = None  # Optional FastAPI APIRouter mounted under /api/plugins/<id>
    on_startup: Callable[[], Any] | None = None
    on_shutdown: Callable[[], Any] | None = None
    status_fn: Callable[[], dict[str, Any]] | None = None
    enabled: bool = True
    source: str = "plugin"

    def to_metadata(self) -> dict[str, Any]:
        extra_status: dict[str, Any] | None = None
        if self.enabled and self.status_fn is not None:
            try:
                res = self.status_fn()
                if isinstance(res, dict):
                    extra_status = res
            except Exception as exc:
                extra_status = {"error": str(exc)}
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "enabled": self.enabled,
            "source": self.source,
            "tool_groups": [g.id for g in self.tool_groups],
            "skills": [s.name for s in self.skills],
            "models": [m.id for m in self.models],
            "has_router": self.router is not None,
            **({"status": extra_status} if extra_status is not None else {}),
        }


class ExtensionRegistry:
    """Thread-safe central registry for tools, skills, model adapters, and feature plugins."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tool_groups: dict[str, ToolGroup] = {}
        self._tool_to_group: dict[str, str] = {}
        self._skills: dict[str, SkillDefinition] = {}
        self._models: dict[str, ModelAdapter] = {}
        self._default_model_id: str | None = None
        self._features: dict[str, FeaturePlugin] = {}
        self._mounted_routers: set[str] = set()
        self._plugin_errors: dict[str, str] = {}

    # ------------------------------------------------------------------ Tools

    def register_tool_group(self, group: ToolGroup) -> ToolGroup:
        gid = _validate_id(group.id, "tool group id")
        normalized_tools: list[dict[str, Any]] = []
        names: list[str] = []
        for raw in group.tools:
            if not isinstance(raw, dict) or raw.get("type") != "function" or not isinstance(raw.get("function"), dict):
                raise ValueError(f"Tool group '{gid}' contains an invalid OpenAI function tool schema.")
            fn = dict(raw["function"])
            tname = str(fn.get("name") or "").strip()
            if not _TOOL_NAME_RE.match(tname):
                raise ValueError(f"Invalid tool function name '{tname}' in group '{gid}'.")
            fn.setdefault("parameters", {"type": "object", "properties": {}})
            normalized_tools.append({"type": "function", "function": fn})
            names.append(tname)

        with self._lock:
            # Validate conflicts before mutating so a failed replacement leaves existing bindings intact.
            seen_in_group: set[str] = set()
            for tname in names:
                if tname in seen_in_group:
                    raise ValueError(f"Duplicate tool name '{tname}' within group '{gid}'.")
                seen_in_group.add(tname)
                owner = self._tool_to_group.get(tname)
                if owner is not None and owner != gid:
                    raise ValueError(f"Tool '{tname}' is already registered by group '{owner}'.")
            # Remove stale tool bindings if replacing an existing group id.
            if gid in self._tool_groups:
                for old_name in self._tool_groups[gid].tool_names():
                    if self._tool_to_group.get(old_name) == gid:
                        del self._tool_to_group[old_name]
            group.id = gid
            group.tools = normalized_tools
            self._tool_groups[gid] = group
            for tname in names:
                self._tool_to_group[tname] = gid
        return group

    def unregister_tool_group(self, group_id: str) -> bool:
        with self._lock:
            grp = self._tool_groups.pop(group_id, None)
            if grp is None:
                return False
            for tname in grp.tool_names():
                if self._tool_to_group.get(tname) == group_id:
                    del self._tool_to_group[tname]
            return True

    def tool(
        self,
        *,
        group: str,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
        label: str | None = None,
        parallel_safe: bool = True,
        laptop_only: bool = False,
        source: str = "plugin",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator to register a single Python function as a plug-and-play OpenAI tool."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            schema = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters or {"type": "object", "properties": {}},
                },
            }
            with self._lock:
                existing = self._tool_groups.get(group)
                if existing is None:
                    handlers: dict[str, Callable[..., Any]] = {name: fn}

                    async def _dispatch(tname: str, args: dict[str, Any]) -> Any:
                        target = handlers.get(tname)
                        if target is None:
                            raise KeyError(f"Unknown tool '{tname}' in group '{group}'.")
                        res = target(**(args or {}))
                        if inspect.isawaitable(res):
                            return await res
                        return res

                    _dispatch._handlers = handlers  # type: ignore[attr-defined]
                    self.register_tool_group(
                        ToolGroup(
                            id=group,
                            label=label or group.replace("_", " ").title(),
                            tools=[schema],
                            handler=_dispatch,
                            parallel_safe=parallel_safe,
                            laptop_only=laptop_only,
                            source=source,
                        )
                    )
                else:
                    handlers = getattr(existing.handler, "_handlers", None)
                    if not isinstance(handlers, dict):
                        raise ValueError(f"Tool group '{group}' already uses a custom handler; use register_tool_group().")
                    handlers[name] = fn
                    next_tools = [t for t in existing.tools if t["function"]["name"] != name]
                    next_tools.append(schema)
                    existing.tools = next_tools
                    self.register_tool_group(existing)
            return fn

        return _decorator

    def get_tool_group(self, group_id: str) -> ToolGroup | None:
        with self._lock:
            return self._tool_groups.get(group_id)

    def list_tool_groups(self, *, include_builtin: bool = True, enabled_only: bool = True) -> list[ToolGroup]:
        with self._lock:
            out: list[ToolGroup] = []
            for grp in self._tool_groups.values():
                if not include_builtin and grp.source == "builtin":
                    continue
                if enabled_only and not grp.enabled:
                    continue
                out.append(grp)
            return out

    def list_tools(self, *, include_builtin: bool = False, include_laptop_only: bool = True) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas for all enabled groups matching the filter."""
        with self._lock:
            out: list[dict[str, Any]] = []
            for grp in self._tool_groups.values():
                if not grp.enabled:
                    continue
                if not include_builtin and grp.source == "builtin":
                    continue
                if not include_laptop_only and grp.laptop_only:
                    continue
                out.extend(grp.tools)
            return out

    def tool_owner(self, tool_name: str) -> ToolGroup | None:
        with self._lock:
            gid = self._tool_to_group.get(tool_name)
            return self._tool_groups.get(gid) if gid else None

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            grp = self._tool_groups.get(group_id) if group_id else self.tool_owner(name)
        if grp is None or not grp.enabled:
            raise KeyError(f"Unknown or disabled extension tool '{name}'.")
        if name not in grp.tool_names():
            raise KeyError(f"Tool '{name}' is not declared in group '{grp.id}'.")
        args = arguments if isinstance(arguments, dict) else {}
        if inspect.iscoroutinefunction(grp.handler):
            res = await grp.handler(name, args)
        else:
            res = await asyncio.to_thread(grp.handler, name, args)
            if inspect.isawaitable(res):
                res = await res
        if isinstance(res, dict):
            return res
        return {"ok": True, "result": res}

    # ----------------------------------------------------------------- Skills

    def register_skill(self, skill: SkillDefinition) -> SkillDefinition:
        name = str(skill.name or "").strip()
        if not _SKILL_NAME_RE.match(name):
            raise ValueError(f"Invalid skill name '{skill.name}'.")
        instructions = str(skill.instructions or "").strip()
        if not instructions:
            raise ValueError(f"Skill '{name}' requires non-empty instructions.")
        skill.name = name
        skill.instructions = instructions
        with self._lock:
            self._skills[name] = skill
        return skill

    def unregister_skill(self, name: str) -> bool:
        with self._lock:
            return self._skills.pop(name, None) is not None

    def list_skills(self, *, enabled_only: bool = True, dialog_mode: bool | None = None) -> list[SkillDefinition]:
        with self._lock:
            out: list[SkillDefinition] = []
            for sk in self._skills.values():
                if enabled_only and not sk.enabled:
                    continue
                if dialog_mode is not None and not sk.applies_to(dialog_mode=dialog_mode):
                    continue
                if sk.group and sk.group in self._tool_groups and not self._tool_groups[sk.group].enabled:
                    continue
                out.append(sk)
            return out

    # ----------------------------------------------------------------- Models

    def register_model(self, adapter: ModelAdapter) -> ModelAdapter:
        mid = str(adapter.id or "").strip()
        if not mid or len(mid) > 128:
            raise ValueError(f"Invalid model id '{adapter.id}'.")
        adapter.id = mid
        with self._lock:
            if adapter.default or self._default_model_id is None:
                for prev in self._models.values():
                    prev.default = False
                adapter.default = True
                self._default_model_id = mid
            self._models[mid] = adapter
        return adapter

    def unregister_model(self, model_id: str) -> bool:
        with self._lock:
            removed = self._models.pop(model_id, None)
            if removed is None:
                return False
            if self._default_model_id == model_id:
                self._default_model_id = next(iter(self._models), None)
                if self._default_model_id is not None:
                    self._models[self._default_model_id].default = True
            return True

    def get_model(self, model_id: str | None = None) -> ModelAdapter | None:
        with self._lock:
            key = model_id or self._default_model_id
            return self._models.get(key) if key else None

    def has_model(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._models

    def default_model_id(self) -> str:
        with self._lock:
            return self._default_model_id or "inkling-2-mini"

    def list_models(self) -> list[ModelAdapter]:
        with self._lock:
            return list(self._models.values())

    # --------------------------------------------------------------- Features

    def register_feature(self, plugin: FeaturePlugin) -> FeaturePlugin:
        pid = _validate_id(plugin.id, "feature plugin id")
        plugin.id = pid
        with self._lock:
            for grp in plugin.tool_groups:
                grp.source = grp.source or f"plugin:{pid}"
                if grp.source == "plugin":
                    grp.source = f"plugin:{pid}"
                self.register_tool_group(grp)
            for sk in plugin.skills:
                if sk.source == "plugin":
                    sk.source = f"plugin:{pid}"
                self.register_skill(sk)
            for mdl in plugin.models:
                if mdl.source == "plugin":
                    mdl.source = f"plugin:{pid}"
                self.register_model(mdl)
            self._features[pid] = plugin
        return plugin

    def mount_feature_routers(self, fastapi_app: Any) -> int:
        """Mount any unmounted FeaturePlugin FastAPI routers under /api/plugins/<id>."""
        mounted = 0
        with self._lock:
            items = list(self._features.values())
        for plugin in items:
            if not plugin.enabled or plugin.router is None or plugin.id in self._mounted_routers:
                continue
            fastapi_app.include_router(plugin.router, prefix=f"/api/plugins/{plugin.id}", tags=[f"plugin:{plugin.id}"])
            self._mounted_routers.add(plugin.id)
            mounted += 1
        return mounted

    async def startup_features(self) -> None:
        with self._lock:
            items = list(self._features.values())
        for plugin in items:
            if not plugin.enabled or plugin.on_startup is None:
                continue
            try:
                res = plugin.on_startup()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                self._plugin_errors[plugin.id] = f"startup: {exc}"
                logger.warning("Feature plugin '%s' startup hook failed: %s", plugin.id, exc, exc_info=True)

    async def shutdown_features(self) -> None:
        with self._lock:
            items = list(reversed(self._features.values()))
        for plugin in items:
            if plugin.on_shutdown is None:
                continue
            try:
                res = plugin.on_shutdown()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Feature plugin '%s' shutdown hook failed: %s", plugin.id, exc, exc_info=True)

    # ------------------------------------------------------- Plugin Discovery

    def discover_plugins(self, plugins_dir: Path, *, fastapi_app: Any | None = None) -> list[str]:
        """Auto-discover and register drop-in Python plugins from `<repo>/plugins/`.

        Loads every `*.py` file (or `<pkg>/__init__.py`) whose name does not start
        with `_`. A plugin module can expose either `register(registry)` or a
        module-level `PLUGIN = FeaturePlugin(...)` object.
        """
        loaded: list[str] = []
        root = Path(plugins_dir)
        if not root.is_dir():
            return loaded

        candidates: list[tuple[str, Path]] = []
        for entry in sorted(root.iterdir()):
            if entry.name.startswith("_") or entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix == ".py":
                candidates.append((entry.stem, entry))
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                candidates.append((entry.name, entry / "__init__.py"))

        for mod_name, file_path in candidates:
            full_name = f"inkling_plugin_{mod_name}"
            try:
                spec = importlib.util.spec_from_file_location(full_name, file_path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not create module spec for {file_path}")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                reg_fn = getattr(module, "register", None)
                plugin_obj = getattr(module, "PLUGIN", None)
                if callable(reg_fn):
                    res = reg_fn(self)
                    if isinstance(res, FeaturePlugin):
                        self.register_feature(res)
                elif isinstance(plugin_obj, FeaturePlugin):
                    self.register_feature(plugin_obj)
                else:
                    raise ValueError("Plugin module must define register(registry) or PLUGIN = FeaturePlugin(...).")
                self._plugin_errors.pop(mod_name, None)
                loaded.append(mod_name)
            except Exception as exc:
                self._plugin_errors[mod_name] = str(exc)
                logger.warning("Failed to load drop-in plugin '%s' from %s: %s", mod_name, file_path, exc, exc_info=True)

        if fastapi_app is not None:
            self.mount_feature_routers(fastapi_app)
        return loaded

    # --------------------------------------------------------- Introspection

    def status(self) -> dict[str, Any]:
        with self._lock:
            ext_groups = [g for g in self._tool_groups.values() if g.enabled and g.source != "builtin"]
            ext_tool_count = sum(len(g.tools) for g in ext_groups)
            return {
                "available": True,
                "tool_count": ext_tool_count,
                "total_tool_groups": len(self._tool_groups),
                "extension_tool_groups": len(ext_groups),
                "skill_count": sum(1 for s in self._skills.values() if s.enabled),
                "model_count": len(self._models),
                "default_model": self.default_model_id(),
                "feature_count": sum(1 for f in self._features.values() if f.enabled),
                "errors": dict(self._plugin_errors),
            }

    def catalog(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tool_groups": [g.to_metadata() for g in self._tool_groups.values()],
                "skills": [s.to_dict() for s in self._skills.values()],
                "models": [m.to_metadata() for m in self._models.values()],
                "features": [f.to_metadata() for f in self._features.values()],
                "errors": dict(self._plugin_errors),
            }


# Default process-wide extension registry used by inkling_server.app & plugins.
registry = ExtensionRegistry()
