"""Automated tests for Think Tank settings, key rotation, fallback, and web API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import app
from config import (
    BASE_DIR,
    AppSettings,
    load_api_keys,
    load_settings,
    redact_secrets,
)
import orchestrator
from llm_router import GenerationResult, ProgressEvent, generate_response
from orchestrator import run_orchestrator


def _test_settings() -> AppSettings:
    return AppSettings(
        engine="local",
        ollama_model="qwen3:4b-instruct-2507-q4_K_M",
        ollama_num_ctx=8192,
        ollama_base_url="http://127.0.0.1:11434",
        groq_model="llama-3.3-70b-versatile",
        openrouter_model="qwen/qwen3-4b:free",
    )


def _result(text: str) -> GenerationResult:
    return GenerationResult(text=text, engine="local", model="test-model")


def test_default_settings_and_gitignore() -> None:
    settings = load_settings(BASE_DIR / "settings.json")
    assert settings.engine == "local"
    assert settings.orchestrator is False
    assert settings.ollama_model == "qwen3:4b-instruct-2507-q4_K_M"
    assert settings.ollama_num_ctx == 8192

    gitignore = (BASE_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()


def test_load_api_keys_numeric_order(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY_10=gsk_ten\n"
        "GROQ_API_KEY_2=gsk_two\n"
        "GROQ_API_KEY_1=gsk_one\n"
        "OPENROUTER_API_KEY_1=sk-or-one\n"
        "OPENROUTER_API_KEY_2=\n",
        encoding="utf-8",
    )
    keys = load_api_keys(env_file)
    assert keys["groq"] == ["gsk_one", "gsk_two", "gsk_ten"]
    assert keys["openrouter"] == ["sk-or-one"]


def test_local_ollama_uses_model_and_num_ctx() -> None:
    captured_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        return httpx.Response(200, json={"message": {"content": "Hello from Ollama"}})

    settings = AppSettings(
        engine="local",
        ollama_model="qwen3:4b-instruct-2507-q4_K_M",
        ollama_num_ctx=8192,
        ollama_base_url="http://127.0.0.1:11434",
        groq_model="llama-3.3-70b-versatile",
        openrouter_model="qwen/qwen3-4b:free",
    )
    events: list[ProgressEvent] = []

    async def on_progress(ev: ProgressEvent) -> None:
        events.append(ev)

    result = asyncio.run(
        generate_response(
            prompt="Hi",
            settings=settings,
            keys_by_service={"groq": [], "openrouter": []},
            on_progress=on_progress,
            transport=httpx.MockTransport(handler),
        )
    )

    assert result.text == "Hello from Ollama"
    assert result.engine == "local"
    assert result.key_number is None
    assert result.used_fallback is False
    assert captured_payloads[0]["model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert captured_payloads[0]["options"] == {"num_ctx": 8192}
    assert events[-1].status == "completed"


def test_groq_key_rotation_and_secret_redaction() -> None:
    keys = {"groq": ["gsk_secret_one", "gsk_secret_two", "gsk_secret_three"], "openrouter": []}
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        attempts.append(auth)
        if "gsk_secret_one" in auth:
            return httpx.Response(429, text="Rate limit for Bearer gsk_secret_one")
        if "gsk_secret_two" in auth:
            return httpx.Response(503, text="Service unavailable")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Success from Groq key 3"}}]},
        )

    settings = AppSettings(
        engine="groq",
        ollama_model="qwen3:4b-instruct-2507-q4_K_M",
        ollama_num_ctx=8192,
        ollama_base_url="http://127.0.0.1:11434",
        groq_model="llama-3.3-70b-versatile",
        openrouter_model="qwen/qwen3-4b:free",
    )
    events: list[ProgressEvent] = []

    async def on_progress(ev: ProgressEvent) -> None:
        events.append(ev)

    result = asyncio.run(
        generate_response(
            prompt="Test rotation",
            settings=settings,
            keys_by_service=keys,
            on_progress=on_progress,
            transport=httpx.MockTransport(handler),
        )
    )

    assert len(attempts) == 3
    assert result.text == "Success from Groq key 3"
    assert result.engine == "groq"
    assert result.key_number == 3
    assert result.used_fallback is False

    # Verify key numbers are reported and actual keys never appear in progress events
    key_numbers = [ev.key_number for ev in events if ev.key_number is not None]
    assert 1 in key_numbers and 2 in key_numbers and 3 in key_numbers
    serialized_events = json.dumps([ev.to_dict() for ev in events])
    for secret in keys["groq"]:
        assert secret not in serialized_events


def test_openrouter_all_keys_fail_falls_back_to_ollama() -> None:
    keys = {"groq": [], "openrouter": ["sk-or-secret-1", "sk-or-secret-2"]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, text="Rate limited")
        if request.url.host == "127.0.0.1":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["model"] == "qwen3:4b-instruct-2507-q4_K_M"
            assert payload["options"] == {"num_ctx": 8192}
            return httpx.Response(200, json={"message": {"content": "Fallback Ollama answer"}})
        raise AssertionError(f"Unexpected host: {request.url.host}")

    settings = AppSettings(
        engine="openrouter",
        ollama_model="qwen3:4b-instruct-2507-q4_K_M",
        ollama_num_ctx=8192,
        ollama_base_url="http://127.0.0.1:11434",
        groq_model="llama-3.3-70b-versatile",
        openrouter_model="qwen/qwen3-4b:free",
    )
    events: list[ProgressEvent] = []

    async def on_progress(ev: ProgressEvent) -> None:
        events.append(ev)

    result = asyncio.run(
        generate_response(
            prompt="Test fallback",
            settings=settings,
            keys_by_service=keys,
            on_progress=on_progress,
            transport=httpx.MockTransport(handler),
        )
    )

    assert result.text == "Fallback Ollama answer"
    assert result.engine == "local"
    assert result.used_fallback is True
    assert any(ev.status == "fallback" and ev.fallback is True for ev in events)
    serialized = json.dumps([ev.to_dict() for ev in events])
    for secret in keys["openrouter"]:
        assert secret not in serialized


def test_redact_secrets_masks_tokens() -> None:
    msg = "Authorization: Bearer gsk_abc123456789 failed"
    redacted = redact_secrets(msg, {"groq": ["gsk_abc123456789"]})
    assert "gsk_abc123456789" not in redacted
    assert "[REDACTED]" in redacted


def test_orchestrator_bad_json_falls_back_to_normal_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    async def fake_generate_response(
        prompt: str,
        settings: AppSettings,
        keys_by_service: dict[str, list[str]],
        on_progress: object = None,
    ) -> GenerationResult:
        prompts.append(prompt)
        text = "not JSON" if len(prompts) == 1 else "Normal answer"
        return _result(text)

    monkeypatch.setattr(orchestrator, "generate_response", fake_generate_response)
    settings = _test_settings()
    result = asyncio.run(
        run_orchestrator(
            prompt="Question",
            settings=settings,
            keys_by_service={"groq": [], "openrouter": []},
        )
    )

    assert result.text == "Normal answer"
    assert len(prompts) == 2
    assert "Question" in prompts[0]
    assert prompts[1] == "Question"


def test_orchestrator_limits_plan_to_three_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    plan = json.dumps(
        [
            {"objective": f"Objective {index}", "output_format": f"Format {index}"}
            for index in range(1, 6)
        ]
    )

    async def fake_generate_response(
        prompt: str,
        settings: AppSettings,
        keys_by_service: dict[str, list[str]],
        on_progress: object = None,
    ) -> GenerationResult:
        prompts.append(prompt)
        if len(prompts) == 1:
            return _result(plan)
        if len(prompts) <= 4:
            return _result(f"Worker answer {len(prompts) - 1}")
        return _result("Final answer")

    monkeypatch.setattr(orchestrator, "generate_response", fake_generate_response)
    settings = _test_settings()
    result = asyncio.run(
        run_orchestrator(
            prompt="Question",
            settings=settings,
            keys_by_service={"groq": [], "openrouter": []},
        )
    )

    assert result.text == "Final answer"
    assert len(prompts) == 5
    assert "Objective 1" in prompts[1]
    assert "Objective 2" in prompts[2]
    assert "Objective 3" in prompts[3]
    assert "Objective 4" not in "\n".join(prompts)


def test_orchestrator_parses_thinking_and_json_fence(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    planner_text = (
        "<think>Planner reasoning</think>"
        "```json\n"
        '[{"objective": "Explain the answer", "output_format": "A short paragraph"}]\n'
        "```"
    )

    async def fake_generate_response(
        prompt: str,
        settings: AppSettings,
        keys_by_service: dict[str, list[str]],
        on_progress: object = None,
    ) -> GenerationResult:
        prompts.append(prompt)
        if len(prompts) == 1:
            return _result(planner_text)
        return _result("Direct worker answer")

    monkeypatch.setattr(orchestrator, "generate_response", fake_generate_response)
    result = asyncio.run(
        run_orchestrator(
            prompt="Original question",
            settings=_test_settings(),
            keys_by_service={"groq": [], "openrouter": []},
        )
    )

    assert result.text == "Direct worker answer"
    assert len(prompts) == 2
    assert "Original question:\nOriginal question" in prompts[1]
    assert "Objective:\nExplain the answer" in prompts[1]


def test_fastapi_settings_endpoint_never_leaks_keys() -> None:
    client = TestClient(app)
    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "Progress Screen" in res_index.text

    res_settings = client.get("/api/settings")
    assert res_settings.status_code == 200
    body = res_settings.json()
    assert body["settings"]["ENGINE"] in ("local", "groq", "openrouter")
    assert body["settings"]["OLLAMA_MODEL"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert body["settings"]["OLLAMA_NUM_CTX"] == 8192

    # Ensure no actual key values from .env appear in /api/settings response
    keys = load_api_keys(BASE_DIR / ".env")
    raw_json = json.dumps(body)
    for key_list in keys.values():
        for key in key_list:
            assert key not in raw_json
