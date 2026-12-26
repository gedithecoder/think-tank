"""A small, deterministic multi-agent conversation room."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import re
import time
from typing import Awaitable, Callable

import httpx

from config import load_api_keys, load_settings, redact_secrets
from llm_router import split_thinking, wrap_thinking
from room_tools import bridge_check, bridge_solve, solve_state_space

CallModel = Callable[[str, dict[str, object]], Awaitable[str] | str]
Clock = Callable[[], float]
EventCallback = Callable[[dict[str, object]], Awaitable[None] | None]

TURN_INSTRUCTION = (
    "Reply with your contribution. If you have nothing new to add, reply exactly PASS. "
    "If you are the Chair and the problem is solved, include a line starting with "
    "FINAL: followed by the answer."
)


def _parse_key_slot(key_slot: str) -> tuple[str, int]:
    parts = key_slot.strip().split(":", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError(f"Invalid key_slot '{key_slot}'. Expected '<service>:<number>'.")
    service = parts[0].strip().lower()
    slot = int(parts[1])
    if slot < 1:
        raise ValueError(f"Invalid key_slot '{key_slot}'. Slot number must be >= 1.")
    return service, slot


def _supports_reasoning_effort(model: str) -> bool:
    lowered = model.lower()
    return any(tag in lowered for tag in ("gpt-oss", "o1", "o3", "o4"))


def _next_key_slot(key_slot: str, keys_by_service: dict[str, list[str]]) -> str | None:
    """Return the next key slot for the same engine, wrapping around."""
    if not key_slot:
        return None
    try:
        service, slot = _parse_key_slot(key_slot)
    except ValueError:
        return None
    service_keys = keys_by_service.get(service, [])
    total = len(service_keys)
    if total <= 1:
        return None
    next_slot = (slot % total) + 1
    return f"{service}:{next_slot}"


async def _default_call_model(
    prompt: str,
    agent: dict[str, object],
    client: httpx.AsyncClient | None = None,
) -> str:
    """Call the agent's own configured engine and single key slot (no cross-engine fallback)."""
    settings = load_settings()
    keys_by_service = load_api_keys()
    engine = str(agent.get("engine", "")).strip().lower()

    async def _run_with_client(http_client: httpx.AsyncClient) -> str:
        if engine == "local":
            ollama_model = str(agent.get("ollama_model") or settings.ollama_model).strip()
            url = f"{settings.ollama_base_url}/api/chat"
            payload: dict[str, object] = {
                "model": ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "options": {
                    "num_predict": int(agent.get("max_tokens", 250)),
                    "num_ctx": 4096,
                    "temperature": float(agent.get("temperature", 0.2)),
                },
            }
            timeout_s = float(agent.get("timeout_seconds", 90.0))
            response = await http_client.post(url, json=payload, timeout=timeout_s)
            if response.status_code >= 400:
                raise RuntimeError(f"Ollama returned HTTP {response.status_code}")
            data = response.json()
            msg = data.get("message") or {}
            content = msg.get("content") or data.get("response") or ""
            if not content:
                raise RuntimeError("Ollama returned an empty response.")
            return str(content)

        key_slot = str(agent.get("key_slot", "")).strip()
        service, slot = _parse_key_slot(key_slot)
        if service != engine:
            raise RuntimeError(f"Agent engine '{engine}' does not match key_slot '{key_slot}'.")

        service_keys = keys_by_service.get(service, [])
        if slot > len(service_keys):
            raise RuntimeError(f"Key slot '{key_slot}' is not available in .env.")
        api_key = service_keys[slot - 1]

        if service == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            model = settings.groq_model
            extra_headers: dict[str, str] = {}
        elif service == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            model = settings.openrouter_model
            extra_headers = {"X-Title": "Think Tank"}
        else:
            raise RuntimeError(f"Unsupported engine '{engine}'.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **extra_headers,
        }
        payload: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(agent.get("temperature", 0.2)),
        }
        if agent.get("max_tokens") is not None:
            payload["max_tokens"] = int(agent["max_tokens"])  # type: ignore[arg-type]
        if agent.get("reasoning_effort") and _supports_reasoning_effort(model):
            payload["reasoning_effort"] = str(agent["reasoning_effort"])

        timeout_s = float(agent.get("timeout_seconds", 60.0))
        response = await http_client.post(url, headers=headers, json=payload, timeout=timeout_s)
        if response.status_code >= 400:
            detail = redact_secrets(response.text[:300], keys_by_service)
            raise RuntimeError(f"{key_slot} failed (HTTP {response.status_code}): {detail}")

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"{key_slot} failed: No choices returned by provider.")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if not content:
            raise RuntimeError(f"{key_slot} failed: Provider returned an empty message.")
        thinking = message.get("reasoning") or ""
        raw_text = wrap_thinking(str(thinking), str(content))
        _, answer = split_thinking(raw_text)
        return answer

    if client is not None:
        return await _run_with_client(client)
    async with httpx.AsyncClient() as owned_client:
        return await _run_with_client(owned_client)


def _is_transient_provider_error(exc: Exception) -> bool:
    """Return True only for HTTP 5xx, HTTP 429, or 'Provider returned an empty message'."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return False
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (500 <= status_code <= 599 or status_code == 429):
        return True
    msg = str(exc)
    if "Provider returned an empty message" in msg:
        return True
    return bool(re.search(r"\bHTTP (?:5\d\d|429)\b", msg))


VERIFY_FORMAT_MSG = (
    'Required format: VERIFY: {"start": [...], "capacities": [...], "target": N}'
)


def _has_line_prefix(message: str, prefix: str) -> bool:
    return any(line.strip().startswith(prefix) for line in message.splitlines())


def _strip_lines_with_prefix(message: str, prefix: str) -> tuple[str, bool]:
    kept: list[str] = []
    removed = False
    for line in message.splitlines():
        if line.strip().startswith(prefix):
            removed = True
            continue
        kept.append(line)
    return "\n".join(kept).strip(), removed


def _extract_verify_call(
    message: str,
    solver: str = "jugs",
) -> tuple[dict[str, object] | None, str | None]:
    """Parse strict JSON VERIFY: {"start": [...], "capacities": [...], "target": N}.

    Returns (args_dict, error_message). Returns (None, None) if no VERIFY: line exists.
    """
    bridge_steps: list[dict[str, object]] = []
    for line in message.splitlines():
        stripped = line.strip()
        if not stripped.startswith("VERIFY:"):
            if solver == "bridge":
                try:
                    step = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(step, dict) and set(step) == {"crossers", "direction"}:
                    bridge_steps.append(step)
            continue
        spec = stripped[len("VERIFY:"):].strip()
        if not spec or not spec.startswith("{"):
            return None, VERIFY_FORMAT_MSG
        try:
            data = json.loads(spec)
        except json.JSONDecodeError:
            return None, VERIFY_FORMAT_MSG
        if not isinstance(data, dict):
            return None, VERIFY_FORMAT_MSG
        required_keys = {"sequence"} if solver == "bridge" else {"start", "capacities", "target"}
        if set(data.keys()) != required_keys:
            return None, VERIFY_FORMAT_MSG
        if solver == "bridge":
            sequence_val = data["sequence"]
            if not isinstance(sequence_val, list):
                return None, VERIFY_FORMAT_MSG
            return data, None
        start_val = data["start"]
        cap_val = data["capacities"]
        target_val = data["target"]
        if (
            not isinstance(start_val, list)
            or not isinstance(cap_val, list)
            or isinstance(target_val, bool)
            or not isinstance(target_val, int)
        ):
            return None, VERIFY_FORMAT_MSG
        return data, None
    if bridge_steps:
        return {"sequence": bridge_steps}, None
    return None, None


def _solve_verify_call(
    problem_config: dict[str, object] | None,
    verify_args: dict[str, object],
) -> dict[str, object]:
    solver = str((problem_config or {}).get("solver") or "jugs").strip().lower()
    if solver == "bridge":
        times = (problem_config or {}).get("times")
        if not isinstance(times, list):
            raise ValueError("bridge problem_config must contain a times list.")
        sequence = verify_args.get("sequence")
        if not isinstance(sequence, list):
            raise ValueError("bridge VERIFY must contain a sequence list.")
        solved = bridge_solve(times)
        checked = bridge_check(times, sequence)
        optimal = checked.get("optimal")
        if optimal is None:
            optimal = checked["valid"] and checked["total"] == solved["min_time"]
        return {
            **checked,
            "min_time": solved["min_time"],
            "sequence": solved["sequence"],
            "optimal": optimal,
        }
    if solver != "jugs":
        raise ValueError(f"Unsupported problem solver '{solver}'.")

    config = problem_config or {}
    start = config.get("start", verify_args["start"])
    capacities = config.get("capacities", verify_args["capacities"])
    target = config.get("target", verify_args["target"])
    return solve_state_space(
        start=tuple(start),  # type: ignore[arg-type]
        capacities=tuple(capacities),  # type: ignore[arg-type]
        target=int(target),  # type: ignore[arg-type]
    )


def _build_prompt(
    question: str,
    agent: dict[str, object],
    transcript: list[dict[str, object]],
) -> str:
    recent = transcript[-4:]
    conversation = "\n".join(
        f"{entry['name']} ({entry['role']}): {entry['message']}"
        for entry in recent
    )
    if not conversation:
        conversation = "(none)"

    return (
        f"{agent['system_prompt']}\n\n"
        f"Question:\n{question}\n\n"
        f"Conversation so far:\n{conversation}\n\n"
        f"Instructions:\n{TURN_INSTRUCTION}"
    )


def _build_bid_prompt(
    question: str,
    agent: dict[str, object],
    transcript: list[dict[str, object]],
) -> str:
    recent = transcript[-4:]
    conversation = "\n".join(
        f"{entry['name']} ({entry['role']}): {entry['message']}"
        for entry in recent
    )
    if not conversation:
        conversation = "(none)"

    return (
        f"{agent['system_prompt']}\n\n"
        f"Question:\n{question}\n\n"
        f"Conversation so far:\n{conversation}\n\n"
        'Rate how useful it is for you to speak next. Reply ONLY with JSON: '
        '{"bid": 0.0-1.0, "reason": "short"}.'
    )


def _parse_bid(raw: str) -> float:
    text = raw.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return 0.0
    try:
        data = json.loads(match.group(0))
        bid = float(data.get("bid", 0.0))
    except (ValueError, TypeError, json.JSONDecodeError):
        return 0.0
    return max(0.0, min(1.0, bid))


def _extract_prefixed_answer(message: str, prefix: str = "FINAL:") -> str | None:
    lines = message.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith(prefix):
            continue
        after_prefix = stripped[len(prefix):].lstrip()
        tail_lines = lines[index + 1:]
        combined = "\n".join([after_prefix, *tail_lines]).strip()
        return combined or message.strip()
    return None


def _extract_final_answer(message: str) -> str | None:
    return _extract_prefixed_answer(message, "FINAL:")


async def _emit_event(callback: EventCallback | None, payload: dict[str, object]) -> None:
    if callback is None:
        return
    res = callback(payload)
    if inspect.isawaitable(res):
        await res


def _agent_meta(index: int, agent: dict[str, object]) -> dict[str, object]:
    name = str(agent.get("name") or agent.get("name_en") or f"agent-{index + 1}")
    return {
        "agent_index": index,
        "name": name,
        "name_ja": str(agent.get("name_ja") or name),
        "name_en": str(agent.get("name_en") or name),
        "role": str(agent.get("role", "")),
        "engine": str(agent.get("engine", "")),
        "key_slot": str(agent.get("key_slot", "")),
    }


def _solver_ground_truth(problem_config: dict[str, object]) -> dict[str, object]:
    solver = str(problem_config.get("solver") or "").strip().lower()
    if solver == "bridge":
        times = problem_config.get("times")
        if not isinstance(times, list):
            raise ValueError("bridge problem_config must contain a times list.")
        result = bridge_solve(times)
        return {
            "solver": "bridge",
            "min_time": result["min_time"],
            "sequence": result["sequence"],
        }
    if solver == "jugs":
        start = problem_config.get("start")
        capacities = problem_config.get("capacities")
        target = problem_config.get("target")
        if not isinstance(start, list) or not isinstance(capacities, list):
            raise ValueError("jugs problem_config must contain start and capacities lists.")
        if isinstance(target, bool) or not isinstance(target, int):
            raise ValueError("jugs problem_config must contain an integer target.")
        result = solve_state_space(
            start=tuple(start),  # type: ignore[arg-type]
            capacities=tuple(capacities),  # type: ignore[arg-type]
            target=target,
        )
        return {
            "solver": "jugs",
            "min_pours": result["min_pours"],
            "sequence": result["path"],
        }
    raise ValueError(f"Unsupported problem solver '{solver}'.")


def _build_solver_prompt(
    question: str,
    agent: dict[str, object],
    ground_truth: dict[str, object],
) -> str:
    solver = str(ground_truth["solver"])
    if solver == "bridge":
        format_help = (
            'Output JSON only as a list of steps: '
            '[{"crossers":[1,2],"direction":"forward","running_total":3}, ...].'
        )
    else:
        format_help = (
            'Output JSON only as a list of pours: '
            '[{"from":0,"to":1,"amount":5,"running_total":1}, ...].'
        )
    return (
        f"{agent.get('system_prompt', '')}\n\n"
        f"Problem:\n{question}\n\n"
        f"Solver ground truth:\n{json.dumps(ground_truth)}\n\n"
        f"{format_help} Include a running_total on every step."
    )


def _parse_solver_solution(raw: str, solver: str) -> tuple[list[dict[str, object]] | None, str | None]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc.msg}"
    if not isinstance(data, list):
        return None, "Solver output must be a JSON list."
    if not data:
        return None, "Solver output list must not be empty."
    for index, step in enumerate(data, start=1):
        if not isinstance(step, dict):
            return None, f"Step {index} must be an object."
        if solver == "bridge":
            if set(step) - {"crossers", "direction", "running_total"}:
                return None, f"Step {index} has unexpected fields."
            if "crossers" not in step or "direction" not in step:
                return None, f"Step {index} must contain crossers and direction."
        elif set(step) - {"from", "to", "amount", "running_total"}:
            return None, f"Step {index} has unexpected fields."
        elif not {"from", "to", "amount", "running_total"} <= set(step):
            return None, f"Step {index} must contain from, to, amount, and running_total."
    return data, None


def _verify_jug_solution(
    problem_config: dict[str, object],
    steps: list[dict[str, object]],
    ground_truth: dict[str, object],
) -> tuple[dict[str, object], str | None]:
    start = problem_config.get("start")
    capacities = problem_config.get("capacities")
    target = problem_config.get("target")
    if not isinstance(start, list) or not isinstance(capacities, list):
        return {"valid": False, "error": "Invalid jug configuration."}, "Invalid jug configuration."
    if isinstance(target, bool) or not isinstance(target, int):
        return {"valid": False, "error": "Invalid jug target."}, "Invalid jug target."

    state = list(start)
    for index, step in enumerate(steps, start=1):
        source = step["from"]
        destination = step["to"]
        amount = step["amount"]
        running_total = step["running_total"]
        if (
            isinstance(source, bool)
            or not isinstance(source, int)
            or isinstance(destination, bool)
            or not isinstance(destination, int)
            or isinstance(amount, bool)
            or not isinstance(amount, int)
            or isinstance(running_total, bool)
            or not isinstance(running_total, int)
        ):
            return {"valid": False, "error": f"Step {index} has invalid values."}, (
                f"Step {index} has invalid values."
            )
        if running_total != index:
            return {"valid": False, "error": f"Step {index} running_total is not {index}."}, (
                f"Step {index} running_total is not {index}."
            )
        if (
            source < 0
            or destination < 0
            or source >= len(state)
            or destination >= len(state)
            or source == destination
        ):
            return {"valid": False, "error": f"Step {index} has invalid jug indexes."}, (
                f"Step {index} has invalid jug indexes."
            )
        expected = min(state[source], capacities[destination] - state[destination])
        if amount != expected or amount <= 0:
            return {"valid": False, "error": f"Step {index} has an invalid pour."}, (
                f"Step {index} has an invalid pour."
            )
        state[source] -= amount
        state[destination] += amount

    min_pours = ground_truth.get("min_pours")
    valid = target in state and len(steps) == min_pours
    result = {
        "valid": valid,
        "min_pours": len(steps),
        "target_state": state,
        "sequence": steps,
        "error": None if valid else "The proposed sequence does not match the solver result.",
    }
    return result, None if valid else str(result["error"])


async def _run_solver_flow(
    *,
    question: str,
    agents: list[dict[str, object]],
    problem_config: dict[str, object],
    time_budget_seconds: float,
    clock: Clock,
    start: float,
    on_event: EventCallback | None,
    invoke_with_timeout: Callable[[str, dict[str, object], float], Awaitable[str]],
) -> tuple[list[dict[str, object]], str, str | None]:
    transcript: list[dict[str, object]] = []
    solver_agent = next((a for a in agents if str(a.get("role", "")) == "solver"), None)
    chair_agent = next((a for a in agents if str(a.get("role", "")) == "chair"), None)
    if solver_agent is None or chair_agent is None:
        return transcript, "unverified", None

    ground_truth = _solver_ground_truth(problem_config)
    ground_truth_text = json.dumps(ground_truth)
    ground_truth_entry = {
        "turn": 0,
        "name": "Solver Ground Truth",
        "agent": "Solver Ground Truth",
        "role": "system",
        "message": ground_truth_text,
        "solver_ground_truth": True,
    }
    transcript.append(ground_truth_entry)
    await _emit_event(
        on_event,
        {
            "type": "turn_message",
            "turn": 0,
            "agent_index": -1,
            "name": "Solver Ground Truth",
            "name_ja": "Solver Ground Truth",
            "name_en": "Solver Ground Truth",
            "role": "system",
            "engine": "local",
            "key_slot": "",
            "message": ground_truth_text,
            "solver_ground_truth": True,
        },
    )

    solver = str(ground_truth["solver"])
    base_prompt = _build_solver_prompt(question, solver_agent, ground_truth)
    prompt = base_prompt
    verification_result: dict[str, object] | None = None
    verification_error: str | None = None
    for attempt in range(2):
        remaining = time_budget_seconds - (clock() - start)
        if remaining < 10.0:
            await _emit_event(
                on_event,
                {"type": "room_stopped", "reason": "time", "answer": None},
            )
            return transcript, "time", None
        try:
            raw = await invoke_with_timeout(prompt, solver_agent, remaining)
            steps, parse_error = _parse_solver_solution(raw, solver)
            if parse_error is not None:
                verification_error = parse_error
                verification_result = {"valid": False, "error": parse_error}
            elif solver == "bridge":
                times = problem_config.get("times")
                assert isinstance(times, list)
                assert steps is not None
                checked = bridge_check(times, steps)
                valid = checked.get("valid") is True
                total = checked.get("total")
                min_time = ground_truth["min_time"]
                verification_result = {
                    **checked,
                    "min_time": min_time,
                    "sequence": steps,
                    "optimal": valid and total == min_time,
                }
                verification_error = None if valid and total == min_time else (
                    str(checked.get("error"))
                    or f"total {total} does not equal solver min_time {min_time}"
                )
            else:
                assert steps is not None
                verification_result, verification_error = _verify_jug_solution(
                    problem_config,
                    steps,
                    ground_truth,
                )
        except Exception as exc:
            verification_error = str(exc)
            verification_result = {"valid": False, "error": verification_error}

        verify_text = json.dumps(verification_result)
        verify_entry = {
            "turn": attempt + 1,
            "name": "Verifier",
            "agent": "Verifier",
            "role": "system",
            "message": verify_text,
            "verify": True,
        }
        transcript.append(verify_entry)
        await _emit_event(
            on_event,
            {
                "type": "turn_message",
                "turn": attempt + 1,
                "agent_index": -1,
                "name": "Verifier",
                "name_ja": "Verifier",
                "name_en": "Verifier",
                "role": "system",
                "engine": "local",
                "key_slot": "",
                "message": verify_text,
                "verify": True,
            },
        )
        if verification_error is None:
            break
        if attempt == 0:
            prompt = f"{base_prompt}\n\nPrevious attempt failed: {verification_error}"

    if verification_error is not None:
        await _emit_event(
            on_event,
            {"type": "room_stopped", "reason": "unverified", "answer": None},
        )
        return transcript, "unverified", None

    assert verification_result is not None
    verified_answer = str(
        ground_truth["min_time"] if solver == "bridge" else ground_truth["min_pours"]
    )
    chair_prompt = (
        f"{chair_agent.get('system_prompt', '')}\n\n"
        f"Verified solver result: {verified_answer}\n"
        f"Verified sequence: {json.dumps(verification_result.get('sequence'))}\n\n"
        f"Relay the verified result only. Output FINAL: followed by the exact result."
    )
    remaining = time_budget_seconds - (clock() - start)
    if remaining < 10.0:
        await _emit_event(
            on_event,
            {"type": "room_stopped", "reason": "time", "answer": None},
        )
        return transcript, "time", None
    try:
        chair_raw = await invoke_with_timeout(chair_prompt, chair_agent, remaining)
    except Exception:
        await _emit_event(
            on_event,
            {"type": "room_stopped", "reason": "unverified", "answer": None},
        )
        return transcript, "unverified", None

    chair_answer = _extract_final_answer(chair_raw)
    if chair_answer != verified_answer:
        note = "[Replaced Chair answer with verified solver result]"
        note_entry = {
            "turn": 3,
            "name": "Solver",
            "agent": "Solver",
            "role": "system",
            "message": note,
            "solver_note": True,
        }
        transcript.append(note_entry)
        await _emit_event(
            on_event,
            {
                "type": "turn_message",
                "turn": 3,
                "agent_index": -1,
                "name": "Solver",
                "name_ja": "Solver",
                "name_en": "Solver",
                "role": "system",
                "engine": "local",
                "key_slot": "",
                "message": note,
                "solver_note": True,
            },
        )

    await _emit_event(
        on_event,
        {"type": "room_stopped", "reason": "chair", "answer": verified_answer},
    )
    return transcript, "chair", verified_answer


async def run_room(
    question: str,
    agents: list[dict[str, object]],
    time_budget_seconds: float = 300,
    max_turns: int = 12,
    clock: Clock = time.monotonic,
    call_model: CallModel | None = None,
    bidding: bool = False,
    cancel_event: asyncio.Event | None = None,
    on_event: EventCallback | None = None,
    problem_config: dict[str, object] | None = None,
) -> tuple[list[dict[str, object]], str, str | None]:
    """Run agents sequentially under a time budget and return (transcript, reason, answer)."""
    model_call = call_model or _default_call_model
    keys_by_service = load_api_keys()
    transcript: list[dict[str, object]] = []
    skipped: set[int] = set()
    consecutive_passes: dict[int, int] = {i: 0 for i in range(len(agents))}
    last_spoke_turn: dict[int, int] = {i: -(len(agents) - i) for i in range(len(agents))}
    last_speaker: int | None = None
    round_robin_cursor = 0
    verify_state: dict[str, bool] = {"succeeded": False, "failed": False}
    start = clock()
    turn_number = 0
    shared_client = httpx.AsyncClient() if call_model is None else None

    async def _invoke_with_timeout(prompt: str, target_agent: dict[str, object], remaining: float) -> str:
        agent_timeout = float(target_agent.get("timeout_seconds", 60.0))
        timeout = min(agent_timeout, max(0.05, remaining - 5.0))
        if shared_client is not None:
            coro_or_val: object = _default_call_model(prompt, target_agent, client=shared_client)
        else:
            assert call_model is not None
            coro_or_val = call_model(prompt, target_agent)
        if inspect.isawaitable(coro_or_val):
            raw = await asyncio.wait_for(coro_or_val, timeout=timeout)
        else:
            raw = coro_or_val
        return raw.text if hasattr(raw, "text") else str(raw)

    try:
        if (
            problem_config is not None
            and "solver" in problem_config
            and any(str(a.get("role", "")) == "solver" for a in agents)
            and any(str(a.get("role", "")) == "chair" for a in agents)
        ):
            return await _run_solver_flow(
                question=question,
                agents=agents,
                problem_config=problem_config,
                time_budget_seconds=time_budget_seconds,
                clock=clock,
                start=start,
                on_event=on_event,
                invoke_with_timeout=_invoke_with_timeout,
            )
        return await _run_room_loop(
            question=question,
            agents=agents,
            time_budget_seconds=time_budget_seconds,
            max_turns=max_turns,
            clock=clock,
            bidding=bidding,
            cancel_event=cancel_event,
            on_event=on_event,
            keys_by_service=keys_by_service,
            transcript=transcript,
            skipped=skipped,
            consecutive_passes=consecutive_passes,
            last_spoke_turn=last_spoke_turn,
            last_speaker=last_speaker,
            round_robin_cursor=round_robin_cursor,
            start=start,
            turn_number=turn_number,
            verify_state=verify_state,
            invoke_with_timeout=_invoke_with_timeout,
            problem_config=problem_config,
        )
    finally:
        if shared_client is not None:
            await shared_client.aclose()


async def _run_room_loop(
    *,
    question: str,
    agents: list[dict[str, object]],
    time_budget_seconds: float,
    max_turns: int,
    clock: Clock,
    bidding: bool,
    cancel_event: asyncio.Event | None,
    on_event: EventCallback | None,
    keys_by_service: dict[str, list[str]],
    transcript: list[dict[str, object]],
    skipped: set[int],
    consecutive_passes: dict[int, int],
    last_spoke_turn: dict[int, int],
    last_speaker: int | None,
    round_robin_cursor: int,
    start: float,
    turn_number: int,
    verify_state: dict[str, bool],
    invoke_with_timeout: Callable[[str, dict[str, object], float], Awaitable[str]],
    problem_config: dict[str, object] | None,
) -> tuple[list[dict[str, object]], str, str | None]:

    while turn_number < max_turns:
        if len(skipped) >= len(agents):
            await _emit_event(
                on_event,
                {"type": "room_stopped", "reason": "all_failed", "answer": None},
            )
            return transcript, "all_failed", None

        if cancel_event is not None and cancel_event.is_set():
            await _emit_event(on_event, {"type": "room_stopped", "reason": "cancelled", "answer": None})
            return transcript, "cancelled", None

        elapsed = clock() - start
        remaining = time_budget_seconds - elapsed
        if remaining < 10.0:
            await _emit_event(on_event, {"type": "room_stopped", "reason": "time", "answer": None})
            return transcript, "time", None

        active = [i for i in range(len(agents)) if i not in skipped]
        eligible = [i for i in active if i != last_speaker]
        if not eligible:
            # If only one active agent remains, allow it to continue rather than stalling.
            eligible = active

        chosen_index: int | None = None
        if bidding and len(eligible) > 1:
            best_bid = 0.0
            best_candidates: list[int] = []
            for idx in eligible:
                if cancel_event is not None and cancel_event.is_set():
                    await _emit_event(on_event, {"type": "room_stopped", "reason": "cancelled", "answer": None})
                    return transcript, "cancelled", None
                rem_now = time_budget_seconds - (clock() - start)
                if rem_now < 10.0:
                    await _emit_event(on_event, {"type": "room_stopped", "reason": "time", "answer": None})
                    return transcript, "time", None
                bid_prompt = _build_bid_prompt(question, agents[idx], transcript)
                try:
                    bid_raw = await invoke_with_timeout(bid_prompt, agents[idx], rem_now)
                    bid_val = _parse_bid(bid_raw)
                except Exception:
                    bid_val = 0.0
                if bid_val > best_bid:
                    best_bid = bid_val
                    best_candidates = [idx]
                elif bid_val > 0.0 and bid_val == best_bid:
                    best_candidates.append(idx)

            if best_bid > 0.0 and best_candidates:
                chosen_index = min(best_candidates, key=lambda idx: last_spoke_turn[idx])

        if chosen_index is None:
            for offset in range(len(agents)):
                candidate = (round_robin_cursor + offset) % len(agents)
                if candidate in eligible:
                    chosen_index = candidate
                    round_robin_cursor = (candidate + 1) % len(agents)
                    break

        assert chosen_index is not None
        agent = agents[chosen_index]
        meta = _agent_meta(chosen_index, agent)
        name = str(meta["name"])
        role = str(meta["role"])

        turn_number += 1
        await _emit_event(on_event, {"type": "turn_started", "turn": turn_number, **meta})

        prompt = _build_prompt(question, agent, transcript)
        if bidding and len(eligible) > 1:
            call_start_elapsed = clock() - start
            remaining_now = time_budget_seconds - call_start_elapsed
        else:
            call_start_elapsed = elapsed
            remaining_now = remaining
        if remaining_now < 10.0:
            await _emit_event(on_event, {"type": "room_stopped", "reason": "time", "answer": None})
            return transcript, "time", None

        key_slot_used = str(meta.get("key_slot") or "")
        key_slot_retry = False
        try:
            try:
                message = await invoke_with_timeout(prompt, agent, remaining_now)
            except Exception as first_exc:
                rem_for_retry = time_budget_seconds - (clock() - start)
                if _is_transient_provider_error(first_exc) and rem_for_retry > 15.0:
                    next_slot = _next_key_slot(key_slot_used, keys_by_service)
                    retry_agent = dict(agent)
                    if next_slot is not None:
                        retry_agent["key_slot"] = next_slot
                        key_slot_used = next_slot
                        key_slot_retry = True
                    message = await invoke_with_timeout(prompt, retry_agent, rem_for_retry)
                else:
                    raise
        except Exception as exc:
            skipped.add(chosen_index)
            safe_err = redact_secrets(str(exc), keys_by_service) or exc.__class__.__name__
            elapsed = clock() - start
            call_elapsed = round(max(0.0, elapsed - call_start_elapsed), 1)
            entry: dict[str, object] = {
                "turn": turn_number,
                "name": name,
                "agent": name,
                "role": role,
                "message": f"ERROR: {safe_err}",
                "error": safe_err,
                "elapsed_seconds": call_elapsed,
            }
            transcript.append(entry)
            print(f"Turn {turn_number}: {name} ({role}) - {elapsed:.3f} seconds")
            await _emit_event(
                on_event,
                {
                    "type": "turn_error",
                    "turn": turn_number,
                    "error": safe_err,
                    "elapsed_seconds": call_elapsed,
                    **meta,
                },
            )
            await _emit_event(
                on_event,
                {"type": "turn_skipped", "turn": turn_number, "reason": "error", **meta},
            )
            if len(skipped) >= len(agents):
                await _emit_event(
                    on_event,
                    {"type": "room_stopped", "reason": "all_failed", "answer": None},
                )
                return transcript, "all_failed", None
            continue

        last_speaker = chosen_index
        last_spoke_turn[chosen_index] = turn_number
        elapsed = clock() - start
        call_elapsed = round(max(0.0, elapsed - call_start_elapsed), 1)
        print(f"Turn {turn_number}: {name} ({role}) - {elapsed:.3f} seconds")

        if message.strip() == "PASS":
            consecutive_passes[chosen_index] = consecutive_passes.get(chosen_index, 0) + 1
            await _emit_event(
                on_event,
                {"type": "turn_passed", "turn": turn_number, **meta},
            )
        else:
            consecutive_passes[chosen_index] = 0

            # Role limits: only Chair may emit FINAL:; only Math Checker may emit VERIFY:
            if role != "chair" and _has_line_prefix(message, "FINAL:"):
                cleaned, removed = _strip_lines_with_prefix(message, "FINAL:")
                if removed:
                    note = "[Removed unauthorized final-answer line from non-chair agent]"
                    message = f"{cleaned}\n{note}".strip() if cleaned else note

            if role != "checker" and _has_line_prefix(message, "VERIFY:"):
                cleaned, _ = _strip_lines_with_prefix(message, "VERIFY:")
                message = cleaned or "(removed unauthorized VERIFY)"

            entry = {
                "turn": turn_number,
                "name": name,
                "agent": name,
                "role": role,
                "message": message,
                "elapsed_seconds": call_elapsed,
                "key_slot_used": key_slot_used,
            }
            transcript.append(entry)
            await _emit_event(
                on_event,
                {
                    "type": "turn_message",
                    "turn": turn_number,
                    "message": message,
                    "elapsed_seconds": call_elapsed,
                    "key_slot_used": key_slot_used,
                    "key_slot_retry": key_slot_retry,
                    **meta,
                },
            )

            if role == "checker":
                solver = str((problem_config or {}).get("solver") or "jugs").strip().lower()
                verify_args, verify_err = _extract_verify_call(message, solver)
                if verify_err is not None:
                    # One retry for malformed VERIFY: line
                    rem_retry = time_budget_seconds - (clock() - start)
                    if rem_retry > 10.0:
                        retry_prompt = f"{prompt}\n\nYour VERIFY line was invalid. {verify_err}"
                        try:
                            retry_msg = await invoke_with_timeout(retry_prompt, agent, rem_retry)
                            verify_args, verify_err = _extract_verify_call(retry_msg, solver)
                        except Exception as retry_exc:
                            verify_args = None
                            verify_err = str(retry_exc)

                if verify_err is not None:
                    verify_state["failed"] = True
                    verify_state["succeeded"] = False
                elif verify_args is not None:
                    verify_start = clock()
                    try:
                        verify_result = _solve_verify_call(problem_config, verify_args)
                        if solver == "bridge":
                            verified = (
                                verify_result.get("valid") is True
                                and verify_result.get("total") == verify_result.get("min_time")
                                and verify_result.get("optimal") is True
                            )
                        else:
                            verified = verify_result.get("min_pours") is not None
                        if not verified:
                            verify_state["failed"] = True
                            verify_state["succeeded"] = False
                        else:
                            verify_state["succeeded"] = True
                            verify_state["failed"] = False
                        verify_text = f"VERIFY result: {json.dumps(verify_result)}"
                    except Exception as verify_exc:
                        verify_state["failed"] = True
                        verify_state["succeeded"] = False
                        verify_text = f"VERIFY error: {verify_exc}"
                    verify_elapsed = round(max(0.0, clock() - verify_start), 1)
                    verify_entry: dict[str, object] = {
                        "turn": turn_number,
                        "name": "Verifier",
                        "agent": "Verifier",
                        "role": "system",
                        "message": verify_text,
                        "elapsed_seconds": verify_elapsed,
                        "verify": True,
                    }
                    transcript.append(verify_entry)
                    await _emit_event(
                        on_event,
                        {
                            "type": "turn_message",
                            "turn": turn_number,
                            "agent_index": -1,
                            "name": "Verifier",
                            "name_ja": "Verifier",
                            "name_en": "Verifier",
                            "role": "system",
                            "engine": "local",
                            "key_slot": "",
                            "message": verify_text,
                            "elapsed_seconds": verify_elapsed,
                            "verify": True,
                        },
                    )

            if role == "chair":
                if verify_state["failed"]:
                    unverified_answer = (
                        _extract_prefixed_answer(message, "UNVERIFIED:")
                        or _extract_final_answer(message)
                    )
                    if unverified_answer is not None:
                        await _emit_event(
                            on_event,
                            {
                                "type": "room_stopped",
                                "reason": "unverified",
                                "answer": unverified_answer,
                            },
                        )
                        return transcript, "unverified", unverified_answer
                else:
                    has_checker = any(a.get("role") == "checker" for a in agents)
                    checker_spoke = any(
                        e.get("role") == "checker" and not e.get("error")
                        for e in transcript[:-1]
                    )
                    if not (turn_number <= 2 and has_checker and not checker_spoke):
                        answer = _extract_final_answer(message)
                        if answer is not None:
                            await _emit_event(
                                on_event,
                                {"type": "room_stopped", "reason": "chair", "answer": answer},
                            )
                            return transcript, "chair", answer

        active_after = [i for i in range(len(agents)) if i not in skipped]
        if active_after and all(consecutive_passes.get(i, 0) >= 2 for i in active_after):
            await _emit_event(
                on_event,
                {"type": "room_stopped", "reason": "all_passed", "answer": None},
            )
            return transcript, "all_passed", None

        if time_budget_seconds - elapsed < 10.0:
            await _emit_event(
                on_event,
                {"type": "room_stopped", "reason": "time", "answer": None},
            )
            return transcript, "time", None

        if cancel_event is not None and cancel_event.is_set():
            await _emit_event(
                on_event,
                {"type": "room_stopped", "reason": "cancelled", "answer": None},
            )
            return transcript, "cancelled", None

    await _emit_event(
        on_event,
        {"type": "room_stopped", "reason": "max_turns", "answer": None},
    )
    return transcript, "max_turns", None
