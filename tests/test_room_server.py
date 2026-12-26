"""Tests for the standalone room_server.py FastAPI application."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from config import BASE_DIR, load_api_keys
from room_server import app


def test_room_server_root_and_presets_never_leak_keys() -> None:
    client = TestClient(app)

    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "Think Tank Room" in res_root.text
    assert "/assets/" in res_root.text
    assert "/room/" not in res_root.text

    res_presets = client.get("/api/room/presets")
    assert res_presets.status_code == 200
    presets_json = json.dumps(res_presets.json())

    keys = load_api_keys(BASE_DIR / ".env")
    for key_list in keys.values():
        for key in key_list:
            assert key not in res_root.text
            assert key not in presets_json
