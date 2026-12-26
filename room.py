"""A small, deterministic multi-agent conversation room."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from typing import Awaitable, Callable

import httpx

from config import load_api_keys, load_settings, redact_secrets
from llm_router import _call_ollama, _call_openai_compatible, split_thinking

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


async def _default_call_model(prompt: str, agent: dict[str, object]) -> str:
    """Call the agent's own configured engine and single key slot (no fallback)."""
    settings = load_settings()
    keys_by_service = load_api_keys()
    engine = str(agent.get("engine", "")).strip().lower()

    async with httpx.AsyncClient() as client:
        if engine == "local":
            raw = await _call_ollama(client, prompt, settings, keys_by_service)
            _, answer = split_thinking(raw)
            return answer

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
            extra_headers = None
        elif service == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            model = settings.openrouter_model
            extra_headers = {"X-Title": "Think Tank"}
        else:
            raise RuntimeError(f"Unsupported engine '{engine}'.")

        status_code, body = await _call_openai_compatible(
            client,
            url=url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            keys_by_service=keys_by_service,
            extra_headers=extra_headers,
        )
        if status_code >= 400:
            safe_err = redact_secrets(body, keys_by_service)
            raise RuntimeError(f"{key_slot} failed (HTTP {status_code}): {safe_err}")

        _, answer = split_thinking(body)
        return answer


def _build_prompt(
    question: str,
    agent: dict[str, object],
    transcript: list[dict[str, object]],
) -> str:
    conversation = "\n".join(
        f"{entry['name']} ({entry['role']}): {entry['message']}"
        for entry in transcript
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
    conversation = "\n".join(
        f"{entry['name']} ({entry['role']}): {entry['message']}"
        for entry in transcript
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


def _extract_final_answer(message: str) -> str | None:
    lines = message.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("FINAL:"):
            continue
        after_prefix = stripped[len("FINAL:"):].lstrip()
        tail_lines = lines[index + 1:]
        combined = "\n".join([after_prefix, *tail_lines]).strip()
        return combined or message.strip()
    return None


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
    start = clock()
    turn_number = 0

    async def _invoke_with_timeout(prompt: str, agent: dict[str, object], remaining: float) -> str:
        agent_timeout = float(agent.get("timeout_seconds", 60.0))
        timeout = min(agent_timeout, max(0.05, remaining - 5.0))
        coro_or_val = model_call(prompt, agent)
        if inspect.isawaitable(coro_or_val):
            raw = await asyncio.wait_for(coro_or_val, timeout=timeout)
        else:
            raw = coro_or_val
        return raw.text if hasattr(raw, "text") else str(raw)

    while turn_number < max_turns and len(skipped) < len(agents):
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
                    bid_raw = await _invoke_with_timeout(bid_prompt, agents[idx], rem_now)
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
        remaining_now = (
            time_budget_seconds - (clock() - start)
            if (bidding and len(eligible) > 1)
            else remaining
        )
        if remaining_now < 10.0:
            await _emit_event(on_event, {"type": "room_stopped", "reason": "time", "answer": None})
            return transcript, "time", None

        try:
            message = await _invoke_with_timeout(prompt, agent, remaining_now)
        except Exception as exc:
            skipped.add(chosen_index)
            safe_err = redact_secrets(str(exc), keys_by_service) or exc.__class__.__name__
            entry: dict[str, object] = {
                "turn": turn_number,
                "name": name,
                "agent": name,
                "role": role,
                "message": f"ERROR: {safe_err}",
                "error": safe_err,
            }
            transcript.append(entry)
            elapsed = clock() - start
            print(f"Turn {turn_number}: {name} ({role}) - {elapsed:.3f} seconds")
            await _emit_event(
                on_event,
                {"type": "turn_error", "turn": turn_number, "error": safe_err, **meta},
            )
            await _emit_event(
                on_event,
                {"type": "turn_skipped", "turn": turn_number, "reason": "error", **meta},
            )
            continue

        last_speaker = chosen_index
        last_spoke_turn[chosen_index] = turn_number
        elapsed = clock() - start
        print(f"Turn {turn_number}: {name} ({role}) - {elapsed:.3f} seconds")

        if message.strip() == "PASS":
            consecutive_passes[chosen_index] = consecutive_passes.get(chosen_index, 0) + 1
            await _emit_event(
                on_event,
                {"type": "turn_passed", "turn": turn_number, **meta},
            )
        else:
            consecutive_passes[chosen_index] = 0
            entry = {
                "turn": turn_number,
                "name": name,
                "agent": name,
                "role": role,
                "message": message,
            }
            transcript.append(entry)
            await _emit_event(
                on_event,
                {"type": "turn_message", "turn": turn_number, "message": message, **meta},
            )

            if role == "chair":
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
