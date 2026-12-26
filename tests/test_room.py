from __future__ import annotations

import asyncio

from room import run_room


def _agents(*roles: str) -> list[dict[str, object]]:
    return [
        {
            "name": f"agent-{index}",
            "role": role,
            "engine": "local",
            "system_prompt": "You are a room agent.",
        }
        for index, role in enumerate(roles, start=1)
    ]


def test_chair_final_on_turn_three() -> None:
    responses = iter(["one", "two", "FINAL: The answer"])

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return next(responses)

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("worker", "worker", "chair"),
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "The answer"
    assert [entry["name"] for entry in transcript] == [
        "agent-1",
        "agent-2",
        "agent-3",
    ]


def test_clock_stops_at_time_budget() -> None:
    ticks = iter([0.0, 0.0, 300.0])

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return "response"

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("worker"),
            time_budget_seconds=300,
            call_model=call_model,
            clock=lambda: next(ticks),
        )
    )

    assert reason == "time"
    assert answer is None
    assert len(transcript) == 1


def test_max_turns_without_chair() -> None:
    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return "response"

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("worker", "worker"),
            max_turns=3,
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert reason == "max_turns"
    assert answer is None
    assert len(transcript) == 3


def test_agent_error_is_recorded_and_other_agents_continue() -> None:
    calls: list[str] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        name = str(agent["name"])
        calls.append(name)
        if name == "agent-1":
            raise RuntimeError("failed")
        return f"answer from {name}"

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("worker", "worker"),
            max_turns=3,
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert reason == "max_turns"
    assert answer is None
    assert calls == ["agent-1", "agent-2", "agent-2"]
    assert transcript[0]["error"] == "failed"
    assert "ERROR: failed" in str(transcript[0]["message"])


def test_cancel_event_stops_room() -> None:
    cancel_event = asyncio.Event()

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        cancel_event.set()
        return "first turn"

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("worker", "chair"),
            call_model=call_model,
            clock=lambda: 0.0,
            cancel_event=cancel_event,
        )
    )

    assert reason == "cancelled"
    assert answer is None
    assert len(transcript) == 1


def test_chair_final_preserves_multiline_answer() -> None:
    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return "FINAL: answer\nline two\nline three\nline four"

    _, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("chair"),
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "answer\nline two\nline three\nline four"


def test_per_agent_timeout_respects_remaining_time(monkeypatch) -> None:
    observed_timeouts: list[float] = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(aw, timeout=None):
        observed_timeouts.append(float(timeout))
        return await real_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)

    agents = [
        {
            "name": "math-checker",
            "role": "checker",
            "engine": "openrouter",
            "timeout_seconds": 120,
            "system_prompt": "Check math.",
        },
        {
            "name": "chair",
            "role": "chair",
            "engine": "groq",
            "timeout_seconds": 60,
            "system_prompt": "Conclude.",
        },
    ]

    # Turn 1: remaining = 200 (elapsed 100 on 300s budget) -> min(120, 195) = 120
    # Turn 2: remaining = 60 (elapsed 240 on 300s budget) -> min(60, 55) = 55
    ticks = iter([0.0, 100.0, 110.0, 240.0, 250.0])
    responses = iter(["checked", "FINAL: done"])

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return next(responses)

    _, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            time_budget_seconds=300.0,
            call_model=call_model,
            clock=lambda: next(ticks),
        )
    )

    assert reason == "chair"
    assert answer == "done"
    assert observed_timeouts == [120.0, 55.0]
