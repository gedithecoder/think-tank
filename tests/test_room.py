from __future__ import annotations

import asyncio
import json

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


def test_502_retries_once_and_succeeds(monkeypatch) -> None:
    import room as room_mod

    monkeypatch.setattr(
        room_mod,
        "load_api_keys",
        lambda: {"groq": ["k1", "k2", "k3"], "openrouter": []},
    )

    seen_slots: list[str] = []
    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        slot = str(agent.get("key_slot", ""))
        seen_slots.append(slot)
        if len(seen_slots) == 1:
            raise RuntimeError("groq:1 failed (HTTP 502): Bad Gateway")
        return "FINAL: recovered"

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    agents = [
        {
            "name": "Chair",
            "role": "chair",
            "engine": "groq",
            "key_slot": "groq:1",
            "system_prompt": "Conclude.",
        }
    ]
    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            time_budget_seconds=300.0,
            call_model=call_model,
            clock=lambda: 0.0,
            on_event=on_event,
        )
    )

    assert seen_slots == ["groq:1", "groq:2"]
    assert reason == "chair"
    assert answer == "recovered"
    assert len(transcript) == 1
    msg_events = [ev for ev in events if ev["type"] == "turn_message"]
    assert msg_events[0]["key_slot_used"] == "groq:2"
    assert msg_events[0]["key_slot_retry"] is True


def test_401_is_not_retried(monkeypatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("groq:1 failed (HTTP 401): Unauthorized")

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("chair"),
            time_budget_seconds=300.0,
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert attempts == 1
    assert sleeps == []
    assert reason == "all_failed"
    assert answer is None
    assert "ERROR:" in str(transcript[0]["message"])


def test_502_on_both_calls_records_turn_error_and_skips(monkeypatch) -> None:
    import room as room_mod

    monkeypatch.setattr(
        room_mod,
        "load_api_keys",
        lambda: {"groq": ["k1", "k2"], "openrouter": []},
    )

    seen_slots: list[str] = []
    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        slot = str(agent.get("key_slot", ""))
        seen_slots.append(slot)
        raise RuntimeError(f"{slot} failed (HTTP 502): Bad Gateway")

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    agents = [
        {
            "name": "Chair",
            "role": "chair",
            "engine": "groq",
            "key_slot": "groq:1",
            "system_prompt": "Conclude.",
        }
    ]
    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            time_budget_seconds=300.0,
            call_model=call_model,
            clock=lambda: 0.0,
            on_event=on_event,
        )
    )

    assert seen_slots == ["groq:1", "groq:2"]
    assert reason == "all_failed"
    assert answer is None
    assert len(transcript) == 1
    assert any(ev["type"] == "turn_error" for ev in events)
    assert any(ev["type"] == "turn_skipped" for ev in events)


def test_prompt_contains_at_most_4_prior_messages() -> None:
    from room import _build_prompt

    transcript = [
        {"name": f"A{i}", "role": "worker", "message": f"msg-{i}"}
        for i in range(1, 7)
    ]
    prompt = _build_prompt("Q", {"system_prompt": "Sys"}, transcript)
    assert "msg-1" not in prompt
    assert "msg-2" not in prompt
    for i in range(3, 7):
        assert f"msg-{i}" in prompt


def test_max_tokens_and_reasoning_effort_sent_to_model(monkeypatch) -> None:
    import json as json_mod
    import httpx
    import room as room_mod
    from config import AppSettings
    from room_api import load_presets

    presets = load_presets()
    standard_agents = presets["agent_sets"][0]["agents"]
    researcher = next(a for a in standard_agents if a["role"] == "researcher")
    checker = next(a for a in standard_agents if a["role"] == "checker")

    assert researcher["max_tokens"] == 300
    assert researcher["reasoning_effort"] == "low"
    assert researcher["temperature"] == 0.2
    assert checker["max_tokens"] == 300

    sent_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json_mod.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(
        room_mod,
        "load_settings",
        lambda: AppSettings(
            engine="local",
            ollama_model="qwen3:4b-instruct-2507-q4_K_M",
            ollama_num_ctx=8192,
            ollama_base_url="http://127.0.0.1:11434",
            groq_model="openai/gpt-oss-120b",
            openrouter_model="qwen/qwen3-14b",
        ),
    )
    monkeypatch.setattr(
        room_mod,
        "load_api_keys",
        lambda: {"groq": ["g1", "g2", "g3", "g4"], "openrouter": ["o1"]},
    )

    async def run_calls() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await room_mod._default_call_model("Hi", researcher, client=client)
            await room_mod._default_call_model("Hi", checker, client=client)

    asyncio.run(run_calls())

    assert sent_payloads[0]["max_tokens"] == 300
    assert sent_payloads[0]["reasoning_effort"] == "low"
    assert sent_payloads[0]["temperature"] == 0.2
    assert sent_payloads[1]["max_tokens"] == 300
    assert sent_payloads[1]["temperature"] == 0.2
    assert sent_payloads[1]["reasoning_effort"] == "low"


def test_502_on_groq_4_wraps_around_to_groq_1(monkeypatch) -> None:
    import room as room_mod

    monkeypatch.setattr(
        room_mod,
        "load_api_keys",
        lambda: {"groq": ["k1", "k2", "k3", "k4"], "openrouter": []},
    )

    seen_slots: list[str] = []
    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        slot = str(agent.get("key_slot", ""))
        seen_slots.append(slot)
        if len(seen_slots) == 1:
            raise RuntimeError("groq:4 failed (HTTP 502): Bad Gateway")
        return "FINAL: wrapped"

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    agents = [
        {
            "name": "Math Checker",
            "role": "chair",
            "engine": "groq",
            "key_slot": "groq:4",
            "system_prompt": "Check math.",
        }
    ]
    _, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            time_budget_seconds=300.0,
            call_model=call_model,
            clock=lambda: 0.0,
            on_event=on_event,
        )
    )

    assert seen_slots == ["groq:4", "groq:1"]
    assert reason == "chair"
    assert answer == "wrapped"
    msg_events = [ev for ev in events if ev["type"] == "turn_message"]
    assert msg_events[0]["key_slot_used"] == "groq:1"
    assert msg_events[0]["key_slot_retry"] is True


def test_all_four_agents_error_stops_with_all_failed() -> None:
    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        raise RuntimeError("groq:1 failed (HTTP 401): Unauthorized")

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    agents = _agents("researcher", "checker", "skeptic", "chair")
    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            max_turns=12,
            call_model=call_model,
            clock=lambda: 0.0,
            on_event=on_event,
        )
    )

    assert reason == "all_failed"
    assert answer is None
    assert len(transcript) == 4
    stopped = [ev for ev in events if ev["type"] == "room_stopped"]
    assert stopped[-1]["reason"] == "all_failed"


def test_one_agent_still_working_does_not_stop_all_failed() -> None:
    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        if agent["role"] != "chair":
            raise RuntimeError("groq:1 failed (HTTP 401): Unauthorized")
        return "FINAL: solved by survivor"

    agents = _agents("researcher", "checker", "skeptic", "chair")
    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            max_turns=12,
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "solved by survivor"
    assert len(transcript) == 4


def test_local_agent_sends_think_false_num_predict_and_no_key(monkeypatch) -> None:
    import json as json_mod
    import httpx
    import room as room_mod
    from config import AppSettings

    captured: list[tuple[dict[str, str], dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (dict(request.headers), json_mod.loads(request.content.decode("utf-8")))
        )
        return httpx.Response(200, json={"message": {"content": "Local reply"}})

    monkeypatch.setattr(
        room_mod,
        "load_settings",
        lambda: AppSettings(
            engine="local",
            ollama_model="qwen3:4b-instruct-2507-q4_K_M",
            ollama_num_ctx=8192,
            ollama_base_url="http://127.0.0.1:11434",
            groq_model="openai/gpt-oss-120b",
            openrouter_model="qwen/qwen3-14b",
        ),
    )
    monkeypatch.setattr(
        room_mod,
        "load_api_keys",
        lambda: {"groq": ["secret-groq-key"], "openrouter": ["secret-or-key"]},
    )

    agent = {
        "name": "Local Researcher",
        "role": "researcher",
        "engine": "local",
        "ollama_model": "qwen3:1.7b",
        "max_tokens": 250,
        "temperature": 0.2,
        "timeout_seconds": 90,
        "system_prompt": "Facts only.",
    }

    async def run_call() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await room_mod._default_call_model("Hi", agent, client=client)

    reply = asyncio.run(run_call())
    assert reply == "Local reply"
    headers, payload = captured[0]
    assert "authorization" not in {k.lower() for k in headers}
    assert payload["model"] == "qwen3:1.7b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"] == {
        "num_predict": 250,
        "num_ctx": 4096,
        "temperature": 0.2,
    }


def test_local_agent_ollama_unreachable_triggers_all_failed() -> None:
    import httpx

    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        raise httpx.ConnectError("Connection refused")

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    agents = _agents("researcher", "checker", "skeptic", "chair")
    for a in agents:
        a["engine"] = "local"

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            max_turns=12,
            call_model=call_model,
            clock=lambda: 0.0,
            on_event=on_event,
        )
    )

    assert reason == "all_failed"
    assert answer is None
    assert len(transcript) == 4
    assert sum(1 for ev in events if ev["type"] == "turn_error") == 4
    assert events[-1]["type"] == "room_stopped"
    assert events[-1]["reason"] == "all_failed"


def test_chair_cannot_finalize_in_first_two_turns_before_math_checker() -> None:
    # Chair speaks on turn 1 with FINAL:, but Checker hasn't spoken yet -> ignored.
    # Checker speaks on turn 2. Chair speaks on turn 3 with FINAL: -> accepted.
    responses = iter(["FINAL: premature", "checked 6", "FINAL: verified 6"])
    agents = _agents("chair", "checker")

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            max_turns=6,
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "verified 6"
    assert len(transcript) == 3


def test_verify_positional_numbers_rejected_and_retried() -> None:
    prompts: list[str] = []
    responses = iter([
        "VERIFY: solve_state_space((8, 0, 0), (8, 5, 3), 4)",
        'VERIFY: {"start": [8, 0, 0], "capacities": [8, 5, 3], "target": 4}',
        "FINAL: 6",
    ])

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        prompts.append(prompt)
        return next(responses)

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=call_model,
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "6"
    assert len(prompts) == 3
    assert "Required format:" in prompts[1]
    assert any(e.get("role") == "system" and '"min_pours": 6' in str(e.get("message")) for e in transcript)


def test_bridge_problem_config_runs_bridge_check(monkeypatch) -> None:
    sequence = [
        {"crossers": [1, 2], "direction": "forward"},
        {"crossers": [1], "direction": "back"},
        {"crossers": [5, 10], "direction": "forward"},
        {"crossers": [2], "direction": "back"},
        {"crossers": [1, 2], "direction": "forward"},
    ]
    responses = iter([
        f'VERIFY: {json.dumps({"sequence": sequence})}',
        "FINAL: 17",
    ])
    bridge_check_calls: list[tuple[list[int], list[dict[str, object]]]] = []

    def fake_bridge_solve(times: list[int]) -> dict[str, object]:
        assert times == [1, 2, 5, 10]
        return {"min_time": 17, "sequence": sequence}

    def fake_bridge_check(
        times: list[int],
        proposed_sequence: list[dict[str, object]],
    ) -> dict[str, object]:
        bridge_check_calls.append((times, proposed_sequence))
        return {"valid": True, "total": 17, "error": None}

    monkeypatch.setattr("room.bridge_solve", fake_bridge_solve)
    monkeypatch.setattr("room.bridge_check", fake_bridge_check)

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "chair"
    assert answer == "17"
    assert bridge_check_calls == [([1, 2, 5, 10], sequence)]
    assert any('"optimal": true' in str(e.get("message")) for e in transcript)
    assert any('"min_time": 17' in str(e.get("message")) for e in transcript)
    assert any('"sequence"' in str(e.get("message")) for e in transcript)


def test_bridge_standalone_crossing_step_runs_bridge_check(monkeypatch) -> None:
    step = {"crossers": [1, 2], "direction": "forward"}
    responses = iter([
        json.dumps(step),
        "FINAL: 17",
    ])
    bridge_check_calls: list[tuple[list[int], list[dict[str, object]]]] = []

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": [step]},
    )

    def fake_bridge_check(
        times: list[int],
        proposed_sequence: list[dict[str, object]],
    ) -> dict[str, object]:
        bridge_check_calls.append((times, proposed_sequence))
        return {"valid": True, "total": 17, "error": None}

    monkeypatch.setattr("room.bridge_check", fake_bridge_check)

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "chair"
    assert answer == "17"
    assert bridge_check_calls == [([1, 2, 5, 10], [step])]
    assert any('"optimal": true' in str(e.get("message")) for e in transcript)


def test_solver_flow_bridge_valid_sequence_is_verified(monkeypatch) -> None:
    sequence = [{"crossers": [1, 2], "direction": "forward"}]
    responses = iter([json.dumps(sequence), "FINAL: 17"])
    prompts: list[str] = []
    ground_truth_seen = False
    bridge_check_calls: list[tuple[list[int], list[dict[str, object]]]] = []

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": sequence},
    )

    def fake_bridge_check(
        times: list[int],
        proposed_sequence: list[dict[str, object]],
    ) -> dict[str, object]:
        bridge_check_calls.append((times, proposed_sequence))
        return {"valid": True, "total": 17, "error": None}

    monkeypatch.setattr("room.bridge_check", fake_bridge_check)

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        nonlocal ground_truth_seen
        prompts.append(prompt)
        if agent["role"] == "solver":
            assert ground_truth_seen
        return next(responses)

    async def on_event(event: dict[str, object]) -> None:
        nonlocal ground_truth_seen
        if event.get("solver_ground_truth"):
            ground_truth_seen = True

    agents = _agents("solver", "chair")
    agents[0]["system_prompt"] = "SOLVER_SYSTEM"
    agents[1]["system_prompt"] = "CHAIR_ONLY_MARKER"

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            agents,
            call_model=call_model,
            clock=lambda: 0.0,
            on_event=on_event,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "chair"
    assert answer == "17"
    assert bridge_check_calls == [([1, 2, 5, 10], sequence)]
    assert "CHAIR_ONLY_MARKER" not in prompts[0]
    assert any(e.get("solver_ground_truth") for e in transcript)


def test_solver_flow_bridge_retry_validates_after_total_18(monkeypatch) -> None:
    first_sequence = [{"crossers": [1, 2], "direction": "forward", "running_total": 18}]
    valid_sequence = [{"crossers": [1, 2], "direction": "forward", "running_total": 17}]
    responses = iter([json.dumps(first_sequence), json.dumps(valid_sequence), "FINAL: 17"])
    bridge_check_totals: list[int] = []

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": valid_sequence},
    )

    def fake_bridge_check(
        times: list[int],
        proposed_sequence: list[dict[str, object]],
    ) -> dict[str, object]:
        total = int(proposed_sequence[0]["running_total"])
        bridge_check_totals.append(total)
        return {"valid": True, "total": total, "error": None}

    monkeypatch.setattr("room.bridge_check", fake_bridge_check)

    _, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("solver", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "chair"
    assert answer == "17"
    assert bridge_check_totals == [18, 17]


def test_solver_flow_bridge_two_invalid_attempts_stop_unverified(monkeypatch) -> None:
    sequence = [{"crossers": [1, 2], "direction": "forward", "running_total": 18}]
    responses = iter([json.dumps(sequence), json.dumps(sequence)])
    model_calls = 0

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": sequence},
    )
    monkeypatch.setattr(
        "room.bridge_check",
        lambda times, proposed_sequence: {"valid": True, "total": 18, "error": None},
    )

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        nonlocal model_calls
        model_calls += 1
        return next(responses)

    _, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("solver", "chair"),
            call_model=call_model,
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "unverified"
    assert answer is None
    assert model_calls == 2


def test_solver_flow_chair_mismatch_is_replaced(monkeypatch) -> None:
    sequence = [{"crossers": [1, 2], "direction": "forward"}]
    responses = iter([json.dumps(sequence), "FINAL: 999"])

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": sequence},
    )
    monkeypatch.setattr(
        "room.bridge_check",
        lambda times, proposed_sequence: {"valid": True, "total": 17, "error": None},
    )

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("solver", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "chair"
    assert answer == "17"
    assert any(e.get("solver_note") for e in transcript)


def test_bridge_nonoptimal_total_is_rejected(monkeypatch) -> None:
    sequence = [{"crossers": [1, 2], "direction": "forward"}]
    responses = iter([
        f'VERIFY: {json.dumps({"sequence": sequence})}',
        "UNVERIFIED: rejected",
        f'VERIFY: {json.dumps({"sequence": sequence})}',
        "FINAL: accepted",
    ])

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": sequence},
    )
    monkeypatch.setattr(
        "room.bridge_check",
        lambda times, proposed_sequence: {
            "valid": True,
            "total": 16,
            "error": None,
            "min_pours": 0,
            "optimal": True,
        },
    )

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "unverified"
    assert answer == "rejected"
    assert any('"min_time": 17' in str(e.get("message")) for e in transcript)
    assert any('"sequence"' in str(e.get("message")) for e in transcript)


def test_bridge_invalid_sequence_is_rejected(monkeypatch) -> None:
    sequence = [{"crossers": [1, 2], "direction": "forward"}]
    responses = iter([
        f'VERIFY: {json.dumps({"sequence": sequence})}',
        "UNVERIFIED: rejected",
        f'VERIFY: {json.dumps({"sequence": sequence})}',
        "FINAL: accepted",
    ])

    monkeypatch.setattr(
        "room.bridge_solve",
        lambda times: {"min_time": 17, "sequence": sequence},
    )
    monkeypatch.setattr(
        "room.bridge_check",
        lambda times, proposed_sequence: {
            "valid": False,
            "total": 17,
            "error": "invalid",
            "min_pours": 0,
            "optimal": True,
        },
    )

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={"solver": "bridge", "times": [1, 2, 5, 10]},
        )
    )

    assert reason == "unverified"
    assert answer == "rejected"
    assert any('"min_time": 17' in str(e.get("message")) for e in transcript)
    assert any('"sequence"' in str(e.get("message")) for e in transcript)


def test_jugs_solver_min_pours_6_is_verified(monkeypatch) -> None:
    responses = iter([
        'VERIFY: {"start": [8, 0, 0], "capacities": [8, 5, 3], "target": 4}',
        "FINAL: 6",
    ])
    monkeypatch.setattr("room.solve_state_space", lambda **kwargs: {"min_pours": 6})

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={
                "solver": "jugs",
                "start": [8, 0, 0],
                "capacities": [8, 5, 3],
                "target": 4,
            },
        )
    )

    assert reason == "chair"
    assert answer == "6"
    assert any('"min_pours": 6' in str(e.get("message")) for e in transcript)


def test_jugs_solver_min_pours_none_is_rejected(monkeypatch) -> None:
    responses = iter([
        'VERIFY: {"start": [8, 0, 0], "capacities": [8, 5, 3], "target": 4}',
        "UNVERIFIED: rejected",
    ])
    monkeypatch.setattr("room.solve_state_space", lambda **kwargs: {"min_pours": None})

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
            problem_config={
                "solver": "jugs",
                "start": [8, 0, 0],
                "capacities": [8, 5, 3],
                "target": 4,
            },
        )
    )

    assert reason == "unverified"
    assert answer == "rejected"
    assert any('"min_pours": null' in str(e.get("message")) for e in transcript)


def test_final_from_math_checker_removed_from_transcript() -> None:
    responses = iter([
        "Step 1: 8 -> 3\nFINAL: 6",
        "FINAL: 6",
    ])

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "6"
    assert "FINAL:" not in str(transcript[0]["message"])


def test_failed_verify_stops_with_unverified_not_chair() -> None:
    responses = iter([
        "VERIFY: 8 5 3 4",
        "VERIFY: still bad",
        "UNVERIFIED: draft 6",
    ])

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
        )
    )

    assert reason == "unverified"
    assert answer == "draft 6"
    assert len(transcript) == 2


def test_succeeded_verify_lets_chair_finalize() -> None:
    responses = iter([
        'VERIFY: {"start": [8, 0, 0], "capacities": [8, 5, 3], "target": 4}',
        "FINAL: 6 pours",
    ])

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=lambda prompt, agent: next(responses),
            clock=lambda: 0.0,
        )
    )

    assert reason == "chair"
    assert answer == "6 pours"
    assert len(transcript) == 3


def test_turn_message_records_exact_elapsed_seconds() -> None:
    # start=0.0, before turn 1=0.0, after turn 1=1.44 -> 1.4
    ticks = iter([0.0, 0.0, 1.44])
    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return "FINAL: ok"

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    transcript, reason, _ = asyncio.run(
        run_room(
            "Question",
            _agents("chair"),
            call_model=call_model,
            clock=lambda: next(ticks),
            on_event=on_event,
        )
    )

    assert reason == "chair"
    assert transcript[0]["elapsed_seconds"] == 1.4
    msg_events = [ev for ev in events if ev["type"] == "turn_message"]
    assert len(msg_events) == 1
    assert msg_events[0]["elapsed_seconds"] == 1.4


def test_turn_error_records_exact_elapsed_seconds() -> None:
    # start=0.0, before turn 1=0.0, retry check=2.34, after error=2.34 -> 2.3
    ticks = iter([0.0, 0.0, 2.34, 2.34])
    events: list[dict[str, object]] = []

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        raise RuntimeError("groq:1 failed (HTTP 401): Unauthorized")

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    transcript, reason, _ = asyncio.run(
        run_room(
            "Question",
            _agents("chair"),
            call_model=call_model,
            clock=lambda: next(ticks),
            on_event=on_event,
        )
    )

    assert reason == "all_failed"
    assert transcript[0]["elapsed_seconds"] == 2.3
    err_events = [ev for ev in events if ev["type"] == "turn_error"]
    assert len(err_events) == 1
    assert err_events[0]["elapsed_seconds"] == 2.3


def test_verify_step_includes_exact_elapsed_seconds() -> None:
    # start=0.0, before turn 1=0.0, after turn 1=1.2, verify_start=1.2, verify_end=1.4, before turn 2=1.4, after turn 2=2.0 -> verify=0.2
    ticks = iter([0.0, 0.0, 1.2, 1.2, 1.4, 1.4, 2.0])
    events: list[dict[str, object]] = []
    responses = iter([
        'VERIFY: {"start": [8, 0, 0], "capacities": [8, 5, 3], "target": 4}',
        "FINAL: 6",
    ])

    async def call_model(prompt: str, agent: dict[str, object]) -> str:
        return next(responses)

    async def on_event(ev: dict[str, object]) -> None:
        events.append(ev)

    transcript, reason, answer = asyncio.run(
        run_room(
            "Question",
            _agents("checker", "chair"),
            call_model=call_model,
            clock=lambda: next(ticks),
            on_event=on_event,
        )
    )

    assert reason == "chair"
    assert answer == "6"
    assert len(transcript) == 3
    assert transcript[1]["role"] == "system"
    assert transcript[1]["elapsed_seconds"] == 0.2
    sys_events = [
        ev for ev in events if ev["type"] == "turn_message" and ev.get("role") == "system"
    ]
    assert len(sys_events) == 1
    assert sys_events[0]["elapsed_seconds"] == 0.2
    assert sys_events[0]["verify"] is True
