"""Mocked tests for bench.py timeout handling and scoring."""

from __future__ import annotations

import asyncio
import json

import httpx

from bench import parse_args, run_benchmark, score_reply


def test_timeout_argument_parsed_and_used(monkeypatch) -> None:
    default_args = parse_args(["qwen3:1.7b"])
    assert default_args.model == "qwen3:1.7b"
    assert default_args.timeout_seconds == 300.0

    custom_args = parse_args(["qwen3:1.7b", "--timeout", "420"])
    assert custom_args.timeout_seconds == 420.0

    seen_timeouts: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "qwen3:1.7b"
        seen_timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(200, json={"message": {"content": "Answer: 8"}})

    results = asyncio.run(
        run_benchmark(
            "qwen3:1.7b",
            timeout_seconds=420.0,
            transport=httpx.MockTransport(handler),
        )
    )

    assert len(results) == 10
    assert all(r["timeout_seconds"] == 420.0 for r in results)
    assert len(seen_timeouts) == 10
    assert all(
        isinstance(t, dict) and t.get("read") == 420.0
        for t in seen_timeouts
    )


def test_scorer_handles_int_float_and_unparseable() -> None:
    num_int, ok_int = score_reply("Answer: 8", 8)
    assert num_int == 8.0
    assert ok_int is True

    num_float, ok_float = score_reply("Therefore\nAnswer: 8.0", 8)
    assert num_float == 8.0
    assert ok_float is True

    num_bad, ok_bad = score_reply("I cannot determine the answer.", 8)
    assert num_bad is None
    assert ok_bad is False
