"""LLM routing with key rotation for Groq/OpenRouter and Ollama fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Awaitable, Callable

import httpx

from config import AppSettings, EngineType, redact_secrets

ProgressCallback = Callable[["ProgressEvent"], Awaitable[None]]


@dataclass(frozen=True)
class ProgressEvent:
    """Progress update emitted during an LLM request (never contains API keys)."""

    engine: EngineType
    status: str
    message: str
    key_number: int | None = None
    total_keys: int | None = None
    fallback: bool = False
    model: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    """Final result from an LLM request."""

    text: str
    engine: EngineType
    model: str
    key_number: int | None = None
    total_keys: int | None = None
    used_fallback: bool = False


class LLMRouterError(RuntimeError):
    """Raised when the configured engine (and any fallback) cannot complete the request."""


def wrap_thinking(thinking: str, answer: str) -> str:
    """Wrap non-empty model reasoning in tags so it remains part of the response text."""
    if not thinking:
        return answer
    return f"<think>{thinking}</think>{answer}"


def split_thinking(text: str) -> tuple[str, str]:
    """Split tagged model reasoning from the answer text."""
    start = text.find("<think>")
    if start == -1:
        return "", text

    end = text.find("</think>", start + len("<think>"))
    if end == -1:
        return "", text

    thinking = text[start + len("<think>"):end]
    answer = text[:start] + text[end + len("</think>"):]
    return thinking, answer


async def _emit(callback: ProgressCallback | None, event: ProgressEvent) -> None:
    if callback is not None:
        await callback(event)


async def _call_ollama(
    client: httpx.AsyncClient,
    prompt: str,
    settings: AppSettings,
    keys_by_service: dict[str, list[str]],
) -> str:
    """Call local Ollama /api/chat with configured model and num_ctx. Never pulls models."""
    url = f"{settings.ollama_base_url}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_ctx": settings.ollama_num_ctx},
    }
    response = await client.post(url, json=payload, timeout=120.0)
    if response.status_code >= 400:
        detail = redact_secrets(response.text[:300], keys_by_service)
        raise LLMRouterError(f"Ollama returned HTTP {response.status_code}: {detail}")

    data = response.json()
    message = data.get("message") or {}
    content = message.get("content") or data.get("response") or ""
    if not content:
        raise LLMRouterError("Ollama returned an empty response.")
    thinking = message.get("thinking") or ""
    return wrap_thinking(str(thinking), str(content))


async def _call_openai_compatible(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    keys_by_service: dict[str, list[str]],
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Call an OpenAI-compatible chat completions endpoint. Returns (status_code, text_or_error)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    response = await client.post(url, headers=headers, json=payload, timeout=60.0)
    if response.status_code >= 400:
        detail = redact_secrets(response.text[:300], keys_by_service)
        return response.status_code, detail

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        return 502, "No choices returned by provider."
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if not content:
        return 502, "Provider returned an empty message."
    thinking = message.get("reasoning") or ""
    return response.status_code, wrap_thinking(str(thinking), str(content))


async def generate_response(
    prompt: str,
    settings: AppSettings,
    keys_by_service: dict[str, list[str]],
    on_progress: ProgressCallback | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GenerationResult:
    """Route a prompt using ENGINE, rotating keys on failure and falling back to Ollama."""
    engine = settings.engine

    async with httpx.AsyncClient(transport=transport) as client:
        if engine == "local":
            await _emit(
                on_progress,
                ProgressEvent(
                    engine="local",
                    status="trying",
                    message=f"Using local Ollama ({settings.ollama_model}, num_ctx={settings.ollama_num_ctx})...",
                    key_number=None,
                    total_keys=None,
                    fallback=False,
                    model=settings.ollama_model,
                ),
            )
            try:
                text = await _call_ollama(client, prompt, settings, keys_by_service)
            except Exception as exc:
                safe_err = redact_secrets(str(exc), keys_by_service)
                await _emit(
                    on_progress,
                    ProgressEvent(
                        engine="local",
                        status="error",
                        message=f"Local Ollama failed: {safe_err}",
                        model=settings.ollama_model,
                    ),
                )
                raise LLMRouterError(f"Local Ollama failed: {safe_err}") from exc

            await _emit(
                on_progress,
                ProgressEvent(
                    engine="local",
                    status="completed",
                    message=f"Completed with local Ollama ({settings.ollama_model}).",
                    model=settings.ollama_model,
                ),
            )
            return GenerationResult(
                text=text,
                engine="local",
                model=settings.ollama_model,
                key_number=None,
                total_keys=None,
                used_fallback=False,
            )

        # Remote engines: groq or openrouter
        service_keys = keys_by_service.get(engine, [])
        total_keys = len(service_keys)

        if engine == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            model = settings.groq_model
            extra_headers = None
        else:
            url = "https://openrouter.ai/api/v1/chat/completions"
            model = settings.openrouter_model
            extra_headers = {"X-Title": "Think Tank"}

        if total_keys == 0:
            await _emit(
                on_progress,
                ProgressEvent(
                    engine=engine,
                    status="fallback",
                    message=f"No {engine} keys found in .env. Falling back to local Ollama...",
                    key_number=None,
                    total_keys=0,
                    fallback=True,
                    model=settings.ollama_model,
                ),
            )
        else:
            for idx, api_key in enumerate(service_keys, start=1):
                await _emit(
                    on_progress,
                    ProgressEvent(
                        engine=engine,
                        status="trying",
                        message=f"Trying {engine} with Key #{idx} of {total_keys}...",
                        key_number=idx,
                        total_keys=total_keys,
                        fallback=False,
                        model=model,
                    ),
                )
                try:
                    status_code, body = await _call_openai_compatible(
                        client,
                        url=url,
                        api_key=api_key,
                        model=model,
                        prompt=prompt,
                        keys_by_service=keys_by_service,
                        extra_headers=extra_headers,
                    )
                except Exception as exc:
                    safe_err = redact_secrets(str(exc), keys_by_service)
                    await _emit(
                        on_progress,
                        ProgressEvent(
                            engine=engine,
                            status="failed",
                            message=f"{engine} Key #{idx} of {total_keys} failed ({safe_err}). Switching to next key...",
                            key_number=idx,
                            total_keys=total_keys,
                            fallback=False,
                            model=model,
                        ),
                    )
                    continue

                if status_code < 400:
                    await _emit(
                        on_progress,
                        ProgressEvent(
                            engine=engine,
                            status="completed",
                            message=f"Completed with {engine} Key #{idx} of {total_keys}.",
                            key_number=idx,
                            total_keys=total_keys,
                            fallback=False,
                            model=model,
                        ),
                    )
                    return GenerationResult(
                        text=body,
                        engine=engine,
                        model=model,
                        key_number=idx,
                        total_keys=total_keys,
                        used_fallback=False,
                    )

                is_rate_limit = status_code == 429
                event_status = "rate_limited" if is_rate_limit else "failed"
                reason = "hit rate limit (HTTP 429)" if is_rate_limit else f"failed (HTTP {status_code})"
                await _emit(
                    on_progress,
                    ProgressEvent(
                        engine=engine,
                        status=event_status,
                        message=f"{engine} Key #{idx} of {total_keys} {reason}. Switching to next key...",
                        key_number=idx,
                        total_keys=total_keys,
                        fallback=False,
                        model=model,
                    ),
                )

            await _emit(
                on_progress,
                ProgressEvent(
                    engine="local",
                    status="fallback",
                    message=f"All {total_keys} {engine} keys failed. Falling back to local Ollama ({settings.ollama_model})...",
                    key_number=None,
                    total_keys=total_keys,
                    fallback=True,
                    model=settings.ollama_model,
                ),
            )

        # Fallback to Ollama
        try:
            text = await _call_ollama(client, prompt, settings, keys_by_service)
        except Exception as exc:
            safe_err = redact_secrets(str(exc), keys_by_service)
            await _emit(
                on_progress,
                ProgressEvent(
                    engine="local",
                    status="error",
                    message=f"Ollama fallback failed: {safe_err}",
                    key_number=None,
                    total_keys=total_keys,
                    fallback=True,
                    model=settings.ollama_model,
                ),
            )
            raise LLMRouterError(
                f"All {engine} keys failed and Ollama fallback also failed: {safe_err}"
            ) from exc

        await _emit(
            on_progress,
            ProgressEvent(
                engine="local",
                status="completed",
                message=f"Completed via local Ollama fallback ({settings.ollama_model}).",
                key_number=None,
                total_keys=total_keys,
                fallback=True,
                model=settings.ollama_model,
            ),
        )
        return GenerationResult(
            text=text,
            engine="local",
            model=settings.ollama_model,
            key_number=None,
            total_keys=total_keys,
            used_fallback=True,
        )
