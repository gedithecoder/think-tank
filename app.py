"""FastAPI web application with live SSE progress screen for Think Tank."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import (
    BASE_DIR,
    VALID_ENGINES,
    AppSettings,
    EngineType,
    load_api_keys,
    load_settings,
    redact_secrets,
    save_settings,
)
from llm_router import LLMRouterError, ProgressEvent, generate_response, split_thinking
from orchestrator import run_orchestrator
from room_api import router as room_router

STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Think Tank", version="0.1.0")
app.include_router(room_router)


class SettingsUpdateRequest(BaseModel):
    engine: EngineType
    ollama_model: str | None = None
    ollama_num_ctx: int | None = Field(default=None, gt=0)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=32000)


def _format_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/settings")
async def get_settings() -> dict[str, object]:
    settings = load_settings()
    keys = load_api_keys()
    return {
        "settings": settings.to_dict(),
        "key_counts": {service: len(vals) for service, vals in keys.items()},
        "valid_engines": list(VALID_ENGINES),
    }


@app.post("/api/settings")
async def update_settings(body: SettingsUpdateRequest) -> dict[str, object]:
    current = load_settings()
    updated = AppSettings(
        engine=body.engine,
        ollama_model=body.ollama_model.strip() if body.ollama_model else current.ollama_model,
        ollama_num_ctx=body.ollama_num_ctx if body.ollama_num_ctx else current.ollama_num_ctx,
        ollama_base_url=current.ollama_base_url,
        groq_model=current.groq_model,
        openrouter_model=current.openrouter_model,
        orchestrator=current.orchestrator,
    )
    save_settings(updated)
    keys = load_api_keys()
    return {
        "settings": updated.to_dict(),
        "key_counts": {service: len(vals) for service, vals in keys.items()},
    }


@app.post("/api/generate")
async def generate(body: GenerateRequest) -> StreamingResponse:
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    settings = load_settings()
    keys = load_api_keys()
    queue: asyncio.Queue[tuple[str, dict[str, object]] | None] = asyncio.Queue()

    async def on_progress(event: ProgressEvent) -> None:
        await queue.put(("progress", event.to_dict()))

    async def runner() -> None:
        try:
            start_time = time.perf_counter()
            if settings.orchestrator:
                result = await run_orchestrator(
                    prompt=prompt,
                    settings=settings,
                    keys_by_service=keys,
                    on_progress=on_progress,
                )
            else:
                result = await generate_response(
                    prompt=prompt,
                    settings=settings,
                    keys_by_service=keys,
                    on_progress=on_progress,
                )
            elapsed_seconds = time.perf_counter() - start_time
            thinking, answer = split_thinking(result.text)
            await queue.put(
                (
                    "result",
                    {
                        "text": answer,
                        "thinking": thinking,
                        "elapsed_seconds": elapsed_seconds,
                        "engine": result.engine,
                        "model": result.model,
                        "key_number": result.key_number,
                        "total_keys": result.total_keys,
                        "used_fallback": result.used_fallback,
                    },
                )
            )
        except LLMRouterError as exc:
            await queue.put(("error", {"message": redact_secrets(str(exc), keys)}))
        except Exception as exc:
            await queue.put(("error", {"message": redact_secrets(f"Unexpected error: {exc}", keys)}))
        finally:
            await queue.put(None)

    async def event_stream() -> AsyncIterator[str]:
        task = asyncio.create_task(runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, payload = item
                yield _format_sse(event_name, payload)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
