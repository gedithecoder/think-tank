"""Test Groq and OpenRouter keys without printing their values."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from config import load_api_keys, load_settings
from llm_router import generate_response

TEST_PROMPT = "Reply with OK"


async def check_key(service: str, key_number: int, value: str) -> None:
    settings = replace(load_settings(), engine=service)
    keys_by_service = {
        "groq": [value] if service == "groq" else [],
        "openrouter": [value] if service == "openrouter" else [],
    }

    try:
        result = await generate_response(
            prompt=TEST_PROMPT,
            settings=settings,
            keys_by_service=keys_by_service,
            on_progress=None,
        )
    except Exception:
        print(f"{service} key {key_number}: FAIL: request error")
        return

    if result.engine == service:
        print(f"{service} key {key_number}: OK")
    else:
        print(f"{service} key {key_number}: FAIL: fallback used")


async def main() -> None:
    keys_by_service = load_api_keys()
    for service in ("groq", "openrouter"):
        keys = keys_by_service.get(service, [])
        if not keys:
            print(f"{service}: zero keys")
            continue
        for key_number, value in enumerate(keys, start=1):
            await check_key(service, key_number, value)


if __name__ == "__main__":
    asyncio.run(main())
