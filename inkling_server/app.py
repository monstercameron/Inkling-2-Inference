import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .service import ModelService
from .settings import Settings
from .browser import BROWSER_TOOLS, BrowserSession
from .structured import validate_format


MODEL_ID = "inkling-2-mini"
service = ModelService()
browser = BrowserSession()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await service.unload()
    await browser.shutdown()


app = FastAPI(title="Inkling 2 Mini", lifespan=lifespan)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    if request.url.path.startswith("/v1/"):
        kind = "server_error" if exc.status_code >= 500 else "invalid_request_error"
        return JSONResponse(status_code=exc.status_code,
                            content={"error": {"message": str(exc.detail), "type": kind, "param": None, "code": None}})
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.url.path.startswith("/v1/"):
        return JSONResponse(status_code=400, content={"error": {"message": str(exc), "type": "invalid_request_error",
                                                                 "param": None, "code": None}})
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class FunctionTool(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["function"]
    function: FunctionDefinition


class SkillInstructions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    instructions: str = Field(min_length=1, max_length=20000)


class NamedFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)


class NamedToolChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["function"]
    function: NamedFunction


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = MODEL_ID
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1, le=131072)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=131072)
    reasoning_effort: str | None = Field(default=None, pattern="^(none|minimal|low|medium|high|xhigh|max)$")
    stream_options: dict[str, bool] | None = None
    stop: str | list[str] | None = None
    seed: int | None = Field(default=None, ge=-(2**63), le=2**64 - 1)
    n: int = Field(default=1, ge=1, le=1)
    tools: list[FunctionTool] | None = Field(default=None, max_length=128)
    tool_choice: Literal["auto", "none", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: bool | None = None
    skills: list[SkillInstructions] | None = Field(default=None, max_length=20)
    context_compaction: bool | None = None
    compaction_threshold: float | None = Field(default=None, ge=0.5, le=0.95)
    compaction_keep_turns: int | None = Field(default=None, ge=1, le=20)
    response_format: dict[str, Any] | None = None


class BrowserAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)


def api_error(error: Exception, status: int = 400):
    raise HTTPException(status_code=status, detail=str(error)) from error


@app.get("/api/status")
async def status():
    return service.status()


def check_browser_origin(request: Request):
    origin = request.headers.get("origin")
    if origin and origin not in ("http://127.0.0.1:8297", "http://localhost:8297"):
        raise HTTPException(status_code=403, detail="Browser actions must originate from Inkling Studio.")


@app.get("/api/browser/tools")
async def browser_tools():
    return {"tools": BROWSER_TOOLS}


@app.get("/api/browser/status")
async def browser_status():
    try:
        return await browser.call("status")
    except Exception as exc:
        api_error(exc)


@app.get("/api/browser/screenshot")
async def browser_screenshot():
    try:
        data = await browser.call("screenshot")
        if data is None:
            return Response(status_code=204)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        api_error(exc)


@app.post("/api/browser/action")
async def browser_action(action: BrowserAction, request: Request):
    check_browser_origin(request)
    try:
        result = await browser.call("action", action.name, action.arguments)
        # Browser JavaScript results can include values JSON cannot represent.
        return json.loads(json.dumps(result, ensure_ascii=False, default=str))
    except Exception as exc:
        api_error(exc)


@app.post("/api/browser/close")
async def browser_close(request: Request):
    check_browser_origin(request)
    try:
        return await browser.call("close")
    except Exception as exc:
        api_error(exc)


@app.put("/api/settings")
async def settings(settings: Settings):
    try:
        return await service.update_settings(settings)
    except Exception as exc:
        api_error(exc)


@app.post("/api/model/load")
async def load():
    try:
        return await service.load()
    except Exception as exc:
        api_error(exc)


@app.post("/api/model/unload")
async def unload():
    try:
        return await service.unload()
    except Exception as exc:
        api_error(exc)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}]}


@app.post("/v1/chat/completions")
async def chat(request: ChatRequest):
    if request.model != MODEL_ID:
        raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")
    if service.state != "loaded":
        raise HTTPException(status_code=409, detail="Load the model before generating a response.")
    options = service.settings.generation.model_dump()
    options.update(request.model_dump(exclude_none=True, include={"temperature", "top_p", "max_tokens", "reasoning_effort", "context_compaction", "compaction_threshold", "compaction_keep_turns"}))
    if request.max_completion_tokens is not None:
        options["max_tokens"] = request.max_completion_tokens
    response_format = request.response_format
    if response_format is None:
        mode = options.pop("response_format")
        schema_text = options.pop("json_schema")
        response_format = {"type": mode}
        if mode == "json_schema":
            response_format["json_schema"] = {"name": "response", "schema": json.loads(schema_text)}
    else:
        options.pop("json_schema", None)
    try:
        options["response_format"] = validate_format(response_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    tools = [tool.model_dump(exclude_none=True) for tool in (request.tools or [])]
    names = [tool["function"]["name"] for tool in tools]
    if len(names) != len(set(names)):
        raise HTTPException(status_code=400, detail="Tool function names must be unique.")
    required = request.tool_choice == "required" or isinstance(request.tool_choice, NamedToolChoice)
    if required and not tools:
        raise HTTPException(status_code=400, detail="A required tool choice needs at least one tool.")
    if isinstance(request.tool_choice, NamedToolChoice):
        name = request.tool_choice.function.name
        if name not in names:
            raise HTTPException(status_code=400, detail="The selected tool was not declared.")
        tools = [tool for tool in tools if tool["function"]["name"] == name]
    options["tools"] = [] if request.tool_choice == "none" else tools
    options["tool_required"] = required
    options["parallel_tool_calls"] = request.parallel_tool_calls is not False
    messages = request.messages
    instructions = []
    if required:
        instructions.append("You must respond by calling " + (f"the {name} function." if isinstance(request.tool_choice, NamedToolChoice) else "at least one of the available functions."))
    if request.parallel_tool_calls is False and options["tools"]:
        instructions.append("Call no more than one function in this response.")
    if request.skills:
        skill_text = "\n\n".join(f"Skill: {skill.name}\n{skill.instructions}" for skill in request.skills)
        instructions.append("Use these client-provided skill instructions when relevant:\n\n" + skill_text)
    if instructions:
        messages = [{"role": "system", "content": "\n\n".join(instructions)}, *messages]
    stops = [request.stop] if isinstance(request.stop, str) else (request.stop or [])
    if len(stops) > 4 or any(not item for item in stops):
        raise HTTPException(status_code=400, detail="Provide up to four non-empty stop strings.")
    options["stop"] = stops
    options["seed"] = request.seed
    completion_id = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())

    def chunk(delta, finish_reason=None):
        return {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

    if request.stream:
        async def generate_events():
            yield "data: " + json.dumps(chunk({"role": "assistant", "content": ""})) + "\n\n"
            try:
                async for event in service.stream(messages, options):
                    if event.kind == "token":
                        yield "data: " + json.dumps(chunk({"content": event.data}), ensure_ascii=False) + "\n\n"
                    elif event.kind == "error":
                        yield "data: " + json.dumps({"error": {"message": event.data, "type": "inference_error"}}) + "\n\n"
                    else:
                        calls = event.data.get("tool_calls", [])
                        if calls:
                            yield "data: " + json.dumps(chunk({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}), ensure_ascii=False) + "\n\n"
                        yield "data: " + json.dumps(chunk({}, event.data.get("finish_reason", "stop"))) + "\n\n"
                        if request.stream_options and request.stream_options.get("include_usage"):
                            usage = {"id": completion_id, "object": "chat.completion.chunk", "created": created,
                                     "model": MODEL_ID, "choices": [], "usage": event.data.get("usage", {})}
                            yield "data: " + json.dumps(usage) + "\n\n"
            except RuntimeError as exc:
                yield "data: " + json.dumps({"error": {"message": str(exc), "type": "inference_error"}}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate_events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    content = []
    result = {}
    try:
        async for event in service.stream(messages, options):
            if event.kind == "token":
                content.append(event.data)
            elif event.kind == "error":
                raise HTTPException(status_code=500, detail=event.data)
            else:
                result = event.data
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    calls = result.get("tool_calls", [])
    message = {"role": "assistant", "content": "".join(content) if content or not calls else None}
    if calls:
        message["tool_calls"] = calls
    return {"id": completion_id, "object": "chat.completion", "created": created, "model": MODEL_ID,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": result.get("finish_reason", "stop")}],
            "usage": result.get("usage", {})}


web_dir = Path(__file__).resolve().parent.parent / "web"
if web_dir.exists():
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
