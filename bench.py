"""Run a local Ollama benchmark against tests/bench_questions.json."""

from __future__ import annotations

import asyncio
import json
import re
import statistics
import sys
import time
from dataclasses import replace
from config import BASE_DIR, load_settings
from llm_router import generate_response

QUESTIONS_PATH = BASE_DIR / "tests" / "bench_questions.json"
EMPTY_KEYS = {"groq": [], "openrouter": []}
NUMBER_PATTERN = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)")


def build_prompt(question: str) -> str:
    return (
        "Solve the question carefully. Use your normal reasoning, then write "
        "the final answer as a single number on the last line, starting with "
        f'"Answer:"\n\nQuestion: {question}'
    )


def extract_number(reply: str) -> float | None:
    answer_matches = re.findall(r"Answer:\s*(-?(?:\d+(?:\.\d*)?|\.\d+))", reply)
    if answer_matches:
        return float(answer_matches[-1])

    number_matches = NUMBER_PATTERN.findall(reply)
    if number_matches:
        return float(number_matches[-1])
    return None


async def run_benchmark(model_name: str) -> list[dict[str, object]]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    settings = replace(
        load_settings(),
        engine="local",
        ollama_model=model_name,
    )
    results: list[dict[str, object]] = []

    for index, item in enumerate(questions, start=1):
        start = time.perf_counter()
        try:
            response = await generate_response(
                prompt=build_prompt(item["question"]),
                settings=settings,
                keys_by_service=EMPTY_KEYS,
                on_progress=None,
            )
            reply = response.text
            model_number = extract_number(reply)
            error = None
        except Exception:
            reply = ""
            model_number = None
            error = "request failed"
        elapsed = time.perf_counter() - start

        correct = (
            model_number is not None
            and abs(model_number - float(item["answer"])) <= 0.01
        )
        print(
            f"{index}: {'correct' if correct else 'wrong'} "
            f"{elapsed:.2f}s model={model_number if model_number is not None else 'N/A'}"
        )
        results.append(
            {
                "number": index,
                "question": item["question"],
                "expected": item["answer"],
                "model_number": model_number,
                "correct": correct,
                "seconds": elapsed,
                "reply": reply,
                "error": error,
            }
        )

    correct_count = sum(1 for result in results if result["correct"])
    median_time = statistics.median(
        float(result["seconds"]) for result in results
    )
    print(f"Total correct: {correct_count} out of 10")
    print(f"Median time: {median_time:.2f}s")
    return results


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        print("Usage: python bench.py <ollama-model-name>")
        return

    model_name = sys.argv[1].strip()
    results = asyncio.run(run_benchmark(model_name))
    output_path = BASE_DIR / f"bench_results_{model_name.replace(':', '_')}.json"
    output_path.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
