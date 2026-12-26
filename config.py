"""Configuration, settings persistence, and secret-safe .env key loading."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values

EngineType = Literal["local", "groq", "openrouter"]
VALID_ENGINES: tuple[EngineType, ...] = ("local", "groq", "openrouter")

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = BASE_DIR / "settings.json"
ENV_PATH = BASE_DIR / ".env"

DEFAULT_SETTINGS: dict[str, object] = {
    "ENGINE": "local",
    "ORCHESTRATOR": False,
    "OLLAMA_MODEL": "qwen3:4b-instruct-2507-q4_K_M",
    "OLLAMA_NUM_CTX": 8192,
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
    "GROQ_MODEL": "llama-3.3-70b-versatile",
    "OPENROUTER_MODEL": "qwen/qwen3-4b:free",
}


@dataclass(frozen=True)
class AppSettings:
    """Application settings loaded from settings.json."""

    engine: EngineType
    ollama_model: str
    ollama_num_ctx: int
    ollama_base_url: str
    groq_model: str
    openrouter_model: str
    orchestrator: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "ENGINE": self.engine,
            "ORCHESTRATOR": self.orchestrator,
            "OLLAMA_MODEL": self.ollama_model,
            "OLLAMA_NUM_CTX": self.ollama_num_ctx,
            "OLLAMA_BASE_URL": self.ollama_base_url,
            "GROQ_MODEL": self.groq_model,
            "OPENROUTER_MODEL": self.openrouter_model,
        }


def load_settings(settings_path: Path = SETTINGS_PATH) -> AppSettings:
    """Load settings from settings.json, falling back to safe defaults."""
    raw: dict[str, object] = dict(DEFAULT_SETTINGS)
    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            raw.update(data)

    engine_raw = str(raw.get("ENGINE", "local")).strip().lower()
    if engine_raw not in VALID_ENGINES:
        raise ValueError(
            f"Invalid ENGINE '{engine_raw}' in {settings_path.name}. "
            f"Expected one of: {', '.join(VALID_ENGINES)}."
        )

    num_ctx = int(raw.get("OLLAMA_NUM_CTX", 8192))
    if num_ctx <= 0:
        raise ValueError("OLLAMA_NUM_CTX must be a positive integer.")

    orchestrator_raw = raw.get("ORCHESTRATOR", False)
    if isinstance(orchestrator_raw, bool):
        orchestrator = orchestrator_raw
    else:
        orchestrator_text = str(orchestrator_raw).strip().lower()
        if orchestrator_text not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError(
                f"Invalid ORCHESTRATOR '{orchestrator_text}' in {settings_path.name}. "
                "Expected true or false."
            )
        orchestrator = orchestrator_text in {"true", "1", "yes", "on"}

    return AppSettings(
        engine=engine_raw,  # type: ignore[arg-type]
        ollama_model=str(raw.get("OLLAMA_MODEL", DEFAULT_SETTINGS["OLLAMA_MODEL"])).strip(),
        ollama_num_ctx=num_ctx,
        ollama_base_url=str(raw.get("OLLAMA_BASE_URL", DEFAULT_SETTINGS["OLLAMA_BASE_URL"])).rstrip("/"),
        groq_model=str(raw.get("GROQ_MODEL", DEFAULT_SETTINGS["GROQ_MODEL"])).strip(),
        openrouter_model=str(raw.get("OPENROUTER_MODEL", DEFAULT_SETTINGS["OPENROUTER_MODEL"])).strip(),
        orchestrator=orchestrator,
    )


def save_settings(settings: AppSettings, settings_path: Path = SETTINGS_PATH) -> None:
    """Persist settings to settings.json without touching any secrets."""
    settings_path.write_text(
        json.dumps(settings.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )


def _extract_numbered_keys(env_map: dict[str, str | None], prefix: str) -> list[str]:
    """Return non-empty API keys matching PREFIX or PREFIX_<N> in numeric order."""
    numbered: list[tuple[int, str]] = []
    pattern = re.compile(rf"^{re.escape(prefix)}(?:_(\d+))?$")

    for name, value in env_map.items():
        if not value or not value.strip():
            continue
        match = pattern.match(name.strip())
        if not match:
            continue
        index = int(match.group(1)) if match.group(1) is not None else 0
        numbered.append((index, value.strip()))

    numbered.sort(key=lambda item: item[0])
    return [val for _, val in numbered]


def load_api_keys(env_path: Path = ENV_PATH) -> dict[str, list[str]]:
    """Read Groq and OpenRouter API keys from .env without logging or exposing them."""
    if not env_path.exists():
        return {"groq": [], "openrouter": []}

    env_map = dotenv_values(env_path)
    return {
        "groq": _extract_numbered_keys(env_map, "GROQ_API_KEY"),
        "openrouter": _extract_numbered_keys(env_map, "OPENROUTER_API_KEY"),
    }


def redact_secrets(text: str, keys_by_service: dict[str, list[str]] | None = None) -> str:
    """Mask any known API keys or bearer tokens from text before logging or display."""
    if not text:
        return text

    sanitized = text
    if keys_by_service:
        for key_list in keys_by_service.values():
            for key in key_list:
                if key:
                    sanitized = sanitized.replace(key, "[REDACTED]")

    # Defense-in-depth: mask common key/token formats if echoed by upstream errors.
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer [REDACTED]", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\b(gsk_[A-Za-z0-9_\-]{8,}|sk-or-[A-Za-z0-9_\-]{8,})\b", "[REDACTED]", sanitized)
    return sanitized
