"""Small orchestrator-worker flow for Think Tank."""

from __future__ import annotations

import json
from typing import Awaitable, Callable

from config import AppSettings
from llm_router import (
    GenerationResult,
    LLMRouterError,
    ProgressEvent,
    generate_response,
    split_thinking,
)

MAX_SUBTASKS = 3
ProgressCallback = Callable[[ProgressEvent], Awaitable[None]]


def parse_subtasks(text: str) -> list[dict[str, str]]:
    """Parse and validate a planner response, limiting it to three subtasks."""
    data = json.loads(text)
    if not isinstance(data, list) or not data:
        raise ValueError("Planner response must be a non-empty JSON list.")

    subtasks: list[dict[str, str]] = []
    for item in data[:MAX_SUBTASKS]:
        if not isinstance(item, dict):
            raise ValueError("Each subtask must be a JSON object.")
        objective = item.get("objective")
        output_format = item.get("output_format")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("Each subtask must have a non-empty objective.")
        if not isinstance(output_format, str) or not output_format.strip():
            raise ValueError("Each subtask must have a non-empty output_format.")
        subtasks.append(
            {
                "objective": objective.strip(),
                "output_format": output_format.strip(),
            }
        )
    return subtasks


async def _call_model(
    prompt: str,
    settings: AppSettings,
    keys_by_service: dict[str, list[str]],
    step_name: str,
    on_progress: ProgressCallback | None,
) -> GenerationResult:
    try:
        return await generate_response(
            prompt=prompt,
            settings=settings,
            keys_by_service=keys_by_service,
            on_progress=on_progress,
        )
    except LLMRouterError as exc:
        print(f"{step_name} failed")
        raise LLMRouterError(
            f"Orchestrator {step_name} timed out or failed: {exc}"
        ) from exc


async def run_orchestrator(
    prompt: str,
    settings: AppSettings,
    keys_by_service: dict[str, list[str]],
    on_progress: ProgressCallback | None = None,
) -> GenerationResult:
    """Plan, run up to three workers sequentially, and synthesize one answer."""
    planner_prompt = (
        "Split the following question into 2 or 3 subtasks. "
        "For a simple question, return a single subtask.\n"
        "Return ONLY JSON as a list of objects with "
        '"objective" and "output_format" fields.\n\n'
        f"Question:\n{prompt}"
    )
    planner_result = await _call_model(
        planner_prompt,
        settings,
        keys_by_service,
        "Planner",
        on_progress,
    )

    try:
        _, planner_answer = split_thinking(planner_result.text)
        planner_json = "\n".join(
            line
            for line in planner_answer.splitlines()
            if line.strip().lower() not in {"```", "```json"}
        )
        subtasks = parse_subtasks(planner_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        print("Planner returned invalid JSON; using normal single-answer path")
        return await _call_model(
            prompt,
            settings,
            keys_by_service,
            "Normal single-answer path",
            on_progress,
        )

    print("Planner done")
    worker_answers: list[str] = []
    for index, subtask in enumerate(subtasks, start=1):
        worker_prompt = (
            f"Original question:\n{prompt}\n\n"
            f"Objective:\n{subtask['objective']}\n\n"
            f"Required output format:\n{subtask['output_format']}"
        )
        worker_result = await _call_model(
            worker_prompt,
            settings,
            keys_by_service,
            f"Worker {index}",
            on_progress,
        )
        worker_answers.append(worker_result.text)
        print(f"Worker {index} of {len(subtasks)} done")
        if len(subtasks) == 1:
            return worker_result

    answers_text = "\n\n".join(
        f"Worker {index} answer:\n{answer}"
        for index, answer in enumerate(worker_answers, start=1)
    )
    synthesis_prompt = (
        "Combine the worker answers into one final answer to the original question.\n"
        "Keep the answer concise and preserve the original question's requested format.\n\n"
        f"Original question:\n{prompt}\n\n"
        f"Worker answers:\n{answers_text}"
    )
    synthesis_result = await _call_model(
        synthesis_prompt,
        settings,
        keys_by_service,
        "Synthesis",
        on_progress,
    )
    print("Synthesis done")
    return synthesis_result
