"""Run a local Ollama benchmark against tests/bench_questions.json."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time

import httpx

from config import BASE_DIR, load_settings
from llm_router import wrap_thinking

QUESTIONS_PATH = BASE_DIR / "tests" / "bench_questions.json"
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


def score_reply(reply: str, expected: float) -> tuple[float | None, bool]:
    model_number = extract_number(reply)
    correct = (
        model_number is not None
        and abs(model_number - float(expected)) <= 0.01
    )
    return model_number, correct


async def _query_ollama_direct(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    num_ctx: int,
    prompt: str,
    timeout_seconds: float,
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_ctx": num_ctx},
    }
    response = await client.post(url, json=payload, timeout=timeout_seconds)
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama returned HTTP {response.status_code}")
    data = response.json()
    message = data.get("message") or {}
    content = message.get("content") or data.get("response") or ""
    if not content:
        raise RuntimeError("Ollama returned an empty response")
    thinking = message.get("thinking") or ""
    return wrap_thinking(str(thinking), str(content))


async def run_benchmark(
    model_name: str,
    timeout_seconds: float = 300.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, object]]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    settings = load_settings()
    results: list[dict[str, object]] = []

    async with httpx.AsyncClient(transport=transport) as client:
        for index, item in enumerate(questions, start=1):
            start = time.perf_counter()
            try:
                reply = await _query_ollama_direct(
                    client=client,
                    base_url=settings.ollama_base_url,
                    model_name=model_name,
                    num_ctx=settings.ollama_num_ctx,
                    prompt=build_prompt(item["question"]),
                    timeout_seconds=timeout_seconds,
                )
                model_number, correct = score_reply(reply, float(item["answer"]))
                error = None
            except Exception:
                reply = ""
                model_number = None
                correct = False
                error = "request failed"
            elapsed = time.perf_counter() - start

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
                    "timeout_seconds": timeout_seconds,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local Ollama benchmark.")
    parser.add_argument("model", help="Ollama model name (e.g. qwen3:1.7b)")
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        dest="timeout_seconds",
        help="Per-question HTTP timeout in seconds (default: 300)",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    model_name = args.model.strip()
    if not model_name:
        raise SystemExit("Model name cannot be empty.")
    if args.timeout_seconds <= 0:
        raise SystemExit("--timeout must be greater than 0.")

    results = asyncio.run(
        run_benchmark(model_name, timeout_seconds=args.timeout_seconds)
    )
    output_path = BASE_DIR / f"bench_results_{model_name.replace(':', '_')}.json"
    output_path.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
