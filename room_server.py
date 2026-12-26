"""Standalone FastAPI server for Think Tank Room on 127.0.0.1:8001."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from config import BASE_DIR
from room_api import router

ROOM_STATIC_DIR = BASE_DIR / "static" / "room"

app = FastAPI(title="Think Tank Room")
app.include_router(router)

if ROOM_STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=ROOM_STATIC_DIR, html=True), name="room-ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("room_server:app", host="127.0.0.1", port=8001, reload=False)
