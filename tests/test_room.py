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
