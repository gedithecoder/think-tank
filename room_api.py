"""FastAPI router for Think Tank Room (presets, SSE events, cancel, and /room UI)."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config import BASE_DIR, load_api_keys, redact_secrets
from room import CallModel, Clock, run_room

PRESETS_PATH = BASE_DIR / "room_presets.json"
ROOM_STATIC_DIR = BASE_DIR / "static" / "room"
RETENTION_SECONDS = 1800.0  # 30 minutes
ALLOWED_GROQ_SLOTS = {f"groq:{i}" for i in range(1, 5)}
ALLOWED_OPENROUTER_SLOTS = {f"openrouter:{i}" for i in range(1, 4)}

router = APIRouter()


class StartRoomRequest(BaseModel):
    problem_id: str
    agent_set_id: str
    time_limit_seconds: Literal[60, 180, 300] = 300
    bidding: bool = False


@dataclass
class RoomSession:
    room_id: str
    problem_id: str
    agent_set_id: str
    time_limit_seconds: int
    bidding: bool
    agents: list[dict[str, object]]
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    events: list[dict[str, object]] = field(default_factory=list)
    subscribers: list[asyncio.Queue[dict[str, object] | None]] = field(default_factory=list)
    running: bool = True
    stopped_at: float | None = None
    task: asyncio.Task[None] | None = None


_ROOMS: dict[str, RoomSession] = {}


def load_presets(presets_path: Path = PRESETS_PATH) -> dict[str, object]:
    raw_text = presets_path.read_text(encoding="utf-8")
    if "qwen3:1.7b" in raw_text:
        raise ValueError("qwen3:1.7b is not allowed in room_presets.json.")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("room_presets.json must be a JSON object.")
    return data


def validate_agent_set(agent_set: dict[str, object]) -> None:
    """Validate an agent set preset according to Think Tank Room rules."""
    agents = agent_set.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError("Agent set must contain at least one agent.")

    chair_count = sum(1 for a in agents if isinstance(a, dict) and a.get("role") == "chair")
    if chair_count != 1:
        raise ValueError(f"Agent set must contain exactly one chair, found {chair_count}.")

    local_enabled = agent_set.get("local_enabled") is True
    for agent in agents:
        if not isinstance(agent, dict):
            raise ValueError("Each agent entry must be an object.")
        engine = str(agent.get("engine", "")).strip().lower()
        key_slot = str(agent.get("key_slot", "")).strip().lower()
        if engine == "local":
            if not local_enabled:
                raise ValueError("Preset uses engine 'local' without local_enabled: true.")
        elif engine == "groq":
            if key_slot not in ALLOWED_GROQ_SLOTS:
                raise ValueError(f"Invalid Groq key_slot '{key_slot}'.")
        elif engine == "openrouter":
            if key_slot not in ALLOWED_OPENROUTER_SLOTS:
                raise ValueError(f"Invalid OpenRouter key_slot '{key_slot}'.")
        else:
            raise ValueError(f"Unsupported engine '{engine}' in preset.")


def _prune_expired_rooms(now: float | None = None) -> None:
    current = now if now is not None else time.monotonic()
    expired = [
        rid
        for rid, session in _ROOMS.items()
        if not session.running
        and session.stopped_at is not None
        and (current - session.stopped_at) >= RETENTION_SECONDS
    ]
    for rid in expired:
        _ROOMS.pop(rid, None)


def _has_running_room() -> bool:
    return any(session.running for session in _ROOMS.values())


def _sanitize_event(event: dict[str, object], keys: dict[str, list[str]]) -> dict[str, object]:
    sanitized: dict[str, object] = {}
    for k, v in event.items():
        if isinstance(v, str):
            sanitized[k] = redact_secrets(v, keys)
        else:
            sanitized[k] = v
    return sanitized


def _publish_event(session: RoomSession, event: dict[str, object], keys: dict[str, list[str]]) -> None:
    safe_event = _sanitize_event(event, keys)
    session.events.append(safe_event)
    for queue in list(session.subscribers):
        queue.put_nowait(safe_event)


def _close_subscribers(session: RoomSession) -> None:
    for queue in list(session.subscribers):
        queue.put_nowait(None)


def _format_sse(event_type: str, payload: dict[str, object]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


async def start_room_session(
    request: StartRoomRequest,
    presets_path: Path = PRESETS_PATH,
    call_model: CallModel | None = None,
    clock: Clock = time.monotonic,
) -> RoomSession:
    """Validate presets, ensure single active room, and launch background room task."""
    _prune_expired_rooms(clock())
    if _has_running_room():
        raise HTTPException(status_code=409, detail="A room is already running.")

    presets = load_presets(presets_path)
    problems = presets.get("problems") or []
    agent_sets = presets.get("agent_sets") or []

    problem = next((p for p in problems if p.get("id") == request.problem_id), None)
    if problem is None:
        raise HTTPException(status_code=404, detail=f"Unknown problem_id '{request.problem_id}'.")

    agent_set = next((s for s in agent_sets if s.get("id") == request.agent_set_id), None)
    if agent_set is None:
        raise HTTPException(status_code=404, detail=f"Unknown agent_set_id '{request.agent_set_id}'.")

    try:
        validate_agent_set(agent_set)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    agents = [dict(a) for a in agent_set["agents"]]
    room_id = uuid.uuid4().hex[:12]
    session = RoomSession(
        room_id=room_id,
        problem_id=request.problem_id,
        agent_set_id=request.agent_set_id,
        time_limit_seconds=request.time_limit_seconds,
        bidding=request.bidding,
        agents=agents,
    )
    _ROOMS[room_id] = session

    keys = load_api_keys()
    agent_list_payload = {
        "type": "agent_list",
        "room_id": room_id,
        "time_limit_seconds": request.time_limit_seconds,
        "agents": [
            {
                "agent_index": idx,
                "name": str(a.get("name") or a.get("name_en") or f"agent-{idx + 1}"),
                "name_ja": str(a.get("name_ja") or a.get("name_en") or f"agent-{idx + 1}"),
                "name_en": str(a.get("name_en") or a.get("name") or f"agent-{idx + 1}"),
                "role": str(a.get("role", "")),
                "engine": str(a.get("engine", "")),
                "key_slot": str(a.get("key_slot", "")),
            }
            for idx, a in enumerate(agents)
        ],
    }
    _publish_event(session, agent_list_payload, keys)

    async def on_event(ev: dict[str, object]) -> None:
        _publish_event(session, ev, keys)

    async def runner() -> None:
        try:
            await run_room(
                question=str(problem["problem"]),
                agents=agents,
                time_budget_seconds=float(request.time_limit_seconds),
                bidding=request.bidding,
                cancel_event=session.cancel_event,
                on_event=on_event,
                call_model=call_model,
                clock=clock,
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc), keys) or exc.__class__.__name__
            _publish_event(
                session,
                {"type": "room_stopped", "reason": "error", "answer": None, "error": safe_err},
                keys,
            )
        finally:
            session.running = False
            session.stopped_at = clock()
            _close_subscribers(session)

    session.task = asyncio.create_task(runner())
    return session


@router.get("/api/room/presets")
async def get_room_presets() -> dict[str, object]:
    try:
        presets = load_presets()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "problems": presets.get("problems", []),
        "agent_sets": presets.get("agent_sets", []),
    }


@router.post("/api/room/start")
async def post_room_start(body: StartRoomRequest) -> dict[str, object]:
    session = await start_room_session(body)
    return {"room_id": session.room_id}


@router.get("/api/room/{room_id}/events")
async def get_room_events(room_id: str) -> StreamingResponse:
    _prune_expired_rooms()
    session = _ROOMS.get(room_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Room not found.")

    queue: asyncio.Queue[dict[str, object] | None] = asyncio.Queue()
    for past_event in list(session.events):
        queue.put_nowait(past_event)
    if not session.running:
        queue.put_nowait(None)
    else:
        session.subscribers.append(queue)

    async def event_stream() -> AsyncIterator[str]:
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_type = str(item.get("type", "message"))
                yield _format_sse(event_type, item)
        finally:
            if queue in session.subscribers:
                session.subscribers.remove(queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/room/{room_id}/cancel")
async def post_room_cancel(room_id: str) -> dict[str, object]:
    _prune_expired_rooms()
    session = _ROOMS.get(room_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Room not found.")
    session.cancel_event.set()
    return {"room_id": room_id, "status": "cancelling"}


@router.get("/room")
async def room_ui_index() -> FileResponse:
    index_file = ROOM_STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Room UI has not been built yet.")
    return FileResponse(index_file)


@router.get("/room/{asset_path:path}")
async def room_ui_asset(asset_path: str) -> FileResponse:
    if not asset_path:
        return await room_ui_index()
    target = (ROOM_STATIC_DIR / asset_path).resolve()
    root = ROOM_STATIC_DIR.resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    media_type, _ = mimetypes.guess_type(str(target))
    return FileResponse(target, media_type=media_type)
