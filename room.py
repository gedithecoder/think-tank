"""A small, deterministic multi-agent conversation room."""

from __future__ import annotations

import inspect
import time
from dataclasses import replace
from typing import Awaitable, Callable

from config import load_api_keys, load_settings
from llm_router import generate_response

CallModel = Callable[[str, dict[str, object]], Awaitable[str] | str]
Clock = Callable[[], float]


async def _default_call_model(prompt: str, agent: dict[str, object]) -> str:
    settings = replace(load_settings(), engine=agent["engine"])  # type: ignore[arg-type]
    result = await generate_response(
        prompt=prompt,
        settings=settings,
        keys_by_service=load_api_keys(),
    )
    return result.text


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
        f"Conversation so far:\n{conversation}"
    )


def _extract_final_answer(message: str) -> str | None:
    lines = message.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("FINAL:"):
            continue
        answer = stripped[len("FINAL:"):].strip()
        if answer:
            return answer
        remainder = "\n".join(lines[index + 1:]).strip()
        return remainder or message
    return None


async def run_room(
    question: str,
    agents: list[dict[str, object]],
    time_budget_seconds: float = 300,
    max_turns: int = 12,
    clock: Clock = time.monotonic,
    call_model: CallModel | None = None,
) -> tuple[list[dict[str, object]], str, str | None]:
    """Run agents in round-robin order and return (transcript, reason, answer)."""
    model_call = call_model or _default_call_model
    transcript: list[dict[str, object]] = []
    skipped: set[int] = set()
    start = clock()
    turn_number = 0
    agent_index = 0

    while turn_number < max_turns and len(skipped) < len(agents):
        elapsed = clock() - start
        if elapsed >= time_budget_seconds:
            return transcript, "time", None

        while agent_index in skipped:
            agent_index = (agent_index + 1) % len(agents)

        current_index = agent_index
        agent = agents[agent_index]
        agent_index = (agent_index + 1) % len(agents)

        turn_number += 1
        name = str(agent["name"])
        role = str(agent["role"])
        prompt = _build_prompt(question, agent, transcript)

        try:
            response = model_call(prompt, agent)
            if inspect.isawaitable(response):
                response = await response
            message = response.text if hasattr(response, "text") else str(response)
        except Exception as exc:
            skipped.add(current_index)
            message = f"ERROR: {exc}"
            entry: dict[str, object] = {
                "turn": turn_number,
                "name": name,
                "agent": name,
                "role": role,
                "message": message,
                "error": str(exc),
            }
            transcript.append(entry)
            print(
                f"Turn {turn_number}: {name} ({role}) - "
                f"{clock() - start:.3f} seconds"
            )
            continue

        entry = {
            "turn": turn_number,
            "name": name,
            "agent": name,
            "role": role,
            "message": message,
        }
        transcript.append(entry)
        elapsed = clock() - start
        print(f"Turn {turn_number}: {name} ({role}) - {elapsed:.3f} seconds")

        if role == "chair":
            answer = _extract_final_answer(message)
            if answer is not None:
                return transcript, "chair", answer

        if elapsed >= time_budget_seconds:
            return transcript, "time", None

    return transcript, "max_turns", None
