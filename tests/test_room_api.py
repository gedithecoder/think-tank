"""Mocked tests for room_api.py, presets, bidding, PASS, timeouts, and security."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import room_api
from room_server import app
from config import BASE_DIR
from room import run_room
from room_api import StartRoomRequest, _ROOMS, load_presets, start_room_session, validate_agent_set


def _make_agents(*roles: str, engine: str = "groq") -> list[dict[str, object]]:
    return [
        {
            "id": f"a{i}",
            "name": f"Agent-{i}",
            "name_ja": f"担当者{i}",
            "name_en": f"Agent-{i}",
            "role": role,
            "engine": engine,
            "key_slot": f"{engine}:{i}",
            "system_prompt": "You are a test agent.",
        }
        for i, role in enumerate(roles, start=1)
    ]


def test_round_robin_no_consecutive_speaker() -> None:
    agents = _make_agents("researcher", "checker", "chair")
    speakers: list[str] = []

    async def fake_model(prompt: str, agent: dict[str, object]) -> str:
        speakers.append(str(agent["name"]))
        if len(speakers) == 6:
            return "FINAL: 42"
        return f"note {len(speakers)}"

    transcript, reason, answer = asyncio.run(
        run_room("Problem", agents, call_model=fake_model, clock=lambda: 0.0)
    )

    assert reason == "chair"
    assert answer == "42"
    assert speakers == ["Agent-1", "Agent-2", "Agent-3", "Agent-1", "Agent-2", "Agent-3"]
    for a, b in zip(speakers, speakers[1:]):
        assert a != b
    assert len(transcript) == 6


def test_bidding_highest_and_tie_break_least_recently_spoken() -> None:
    agents = _make_agents("researcher", "checker", "chair")
    turn_speakers: list[str] = []

    async def fake_model(prompt: str, agent: dict[str, object]) -> str:
        name = str(agent["name"])
        if 'Reply ONLY with JSON: {"bid":' in prompt:
            # Turn 1: Agent-1 bids 0.5, Agent-2 bids 0.8, Agent-3 bids 0.8 -> tie goes to Agent-2 (least recently spoken)
            if len(turn_speakers) == 0:
                bids = {"Agent-1": 0.5, "Agent-2": 0.8, "Agent-3": 0.8}
                return json.dumps({"bid": bids[name], "reason": "test"})
            # Turn 2: Agent-2 just spoke (excluded); Agent-1 and Agent-3 tie at 0.9 -> Agent-1 and Agent-3 both never spoke, preset order Agent-1
            if len(turn_speakers) == 1:
                return json.dumps({"bid": 0.9, "reason": "test"})
            # Turn 3: Agent-3 bids highest (0.95) and concludes
            bids = {"Agent-1": 0.2, "Agent-2": 0.2, "Agent-3": 0.95}
            return json.dumps({"bid": bids[name], "reason": "final"})

        turn_speakers.append(name)
        if name == "Agent-3":
            return "FINAL: Done"
        return f"contribution from {name}"

    _, reason, answer = asyncio.run(
        run_room("Problem", agents, bidding=True, call_model=fake_model, clock=lambda: 0.0)
    )

    assert reason == "chair"
    assert answer == "Done"
    assert turn_speakers == ["Agent-2", "Agent-1", "Agent-3"]


def test_two_consecutive_passes_from_all_agents_stops_all_passed() -> None:
    agents = _make_agents("researcher", "checker", "chair")

    async def fake_model(prompt: str, agent: dict[str, object]) -> str:
        return "PASS"

    transcript, reason, answer = asyncio.run(
        run_room("Problem", agents, max_turns=12, call_model=fake_model, clock=lambda: 0.0)
    )

    assert reason == "all_passed"
    assert answer is None
    assert transcript == []


def test_timeout_skips_agent_and_continues() -> None:
    agents = _make_agents("researcher", "checker", "chair")
    events: list[dict[str, object]] = []

    async def fake_model(prompt: str, agent: dict[str, object]) -> str:
        if agent["name"] == "Agent-1":
            raise asyncio.TimeoutError("timed out")
        if agent["name"] == "Agent-3":
            return "FINAL: OK"
        return "checked"

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    transcript, reason, answer = asyncio.run(
        run_room(
            "Problem",
            agents,
            call_model=fake_model,
            clock=lambda: 0.0,
            on_event=on_event,
        )
    )

    assert reason == "chair"
    assert answer == "OK"
    assert any(ev["type"] == "turn_skipped" and ev["name"] == "Agent-1" for ev in events)
    assert any(ev["type"] == "turn_error" and ev["name"] == "Agent-1" for ev in events)
    assert len(transcript) == 3


def test_time_limit_under_10_seconds_stops_with_time() -> None:
    agents = _make_agents("researcher", "chair")
    ticks = iter([0.0, 291.0])

    async def fake_model(prompt: str, agent: dict[str, object]) -> str:
        raise AssertionError("Should not call model when < 10s remain")

    transcript, reason, answer = asyncio.run(
        run_room(
            "Problem",
            agents,
            time_budget_seconds=300.0,
            call_model=fake_model,
            clock=lambda: next(ticks),
        )
    )

    assert reason == "time"
    assert answer is None
    assert transcript == []


def test_preset_validation_rejects_no_chair_and_unenabled_local() -> None:
    no_chair = {
        "id": "bad1",
        "agents": _make_agents("researcher", "checker"),
    }
    with pytest.raises(ValueError, match="chair"):
        validate_agent_set(no_chair)

    local_disabled = {
        "id": "bad2",
        "agents": _make_agents("researcher", "chair", engine="local"),
    }
    with pytest.raises(ValueError, match="local_enabled"):
        validate_agent_set(local_disabled)


def test_qwen_1_7b_allowed_only_on_local_agents() -> None:
    presets = load_presets()
    assert len(presets["problems"]) >= 4
    assert any(s["id"] == "standard" for s in presets["agent_sets"])
    assert any(s["id"] == "local_standard" for s in presets["agent_sets"])

    for agent_set in presets["agent_sets"]:
        validate_agent_set(agent_set)
        for agent in agent_set["agents"]:
            if agent.get("ollama_model") == "qwen3:1.7b":
                assert agent["engine"] == "local"

    bad_groq = {
        "id": "bad-groq-17b",
        "agents": [
            {
                "name": "Chair",
                "role": "chair",
                "engine": "groq",
                "key_slot": "groq:1",
                "ollama_model": "qwen3:1.7b",
            }
        ],
    }
    with pytest.raises(ValueError, match="local"):
        validate_agent_set(bad_groq)

    bad_openrouter = {
        "id": "bad-or-17b",
        "agents": [
            {
                "name": "Chair",
                "role": "chair",
                "engine": "openrouter",
                "key_slot": "openrouter:1",
                "ollama_model": "qwen3:1.7b",
            }
        ],
    }
    with pytest.raises(ValueError, match="local"):
        validate_agent_set(bad_openrouter)


def test_local_standard_has_no_groq_or_openrouter() -> None:
    presets = load_presets()
    local_set = next(s for s in presets["agent_sets"] if s["id"] == "local_standard")
    assert local_set["local_enabled"] is True
    assert len(local_set["agents"]) == 4
    for agent in local_set["agents"]:
        assert agent["engine"] == "local"
        assert agent["ollama_model"] == "qwen3:1.7b"


def test_standard_agent_set_has_no_openrouter_unless_opted_in() -> None:
    presets = load_presets()
    standard = next(s for s in presets["agent_sets"] if s["id"] == "standard")
    for agent in standard["agents"]:
        if agent["engine"] == "openrouter":
            assert agent.get("allow_openrouter") is True
        else:
            assert agent["engine"] == "groq"


def test_no_key_value_in_any_event(monkeypatch) -> None:
    fake_secret = "gsk_FAKE_TEST_SECRET_KEY_999"
    monkeypatch.setattr(room_api, "load_api_keys", lambda: {"groq": [fake_secret], "openrouter": []})

    async def run_test() -> None:
        _ROOMS.clear()

        async def fake_model(prompt: str, agent: dict[str, object]) -> str:
            if agent["role"] == "researcher":
                raise RuntimeError(f"upstream failed with {fake_secret}")
            if agent["role"] == "chair":
                return "FINAL: Safe"
            return "ok"

        session = await start_room_session(
            StartRoomRequest(
                problem_id="river-crossing-lantern",
                agent_set_id="standard",
                time_limit_seconds=300,
                bidding=False,
            ),
            call_model=fake_model,
            clock=lambda: 0.0,
        )
        assert session.task is not None
        await session.task

        serialized = json.dumps(session.events)
        assert fake_secret not in serialized
        assert "[REDACTED]" in serialized

    asyncio.run(run_test())


def test_second_start_while_running_returns_409(monkeypatch) -> None:
    _ROOMS.clear()
    gate = asyncio.Event()

    async def slow_model(prompt: str, agent: dict[str, object]) -> str:
        await gate.wait()
        return "FINAL: Done"

    async def run_test() -> None:
        session = await start_room_session(
            StartRoomRequest(
                problem_id="river-crossing-lantern",
                agent_set_id="standard",
                time_limit_seconds=300,
            ),
            call_model=slow_model,
            clock=lambda: 0.0,
        )
        client = TestClient(app)
        resp = client.post(
            "/api/room/start",
            json={
                "problem_id": "river-crossing-lantern",
                "agent_set_id": "standard",
                "time_limit_seconds": 300,
            },
        )
        assert resp.status_code == 409
        gate.set()
        if session.task:
            await session.task

    asyncio.run(run_test())
