"""Runtime configuration from environment variables (12-factor; no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class Settings:
    max_body_bytes: int = _int("MAX_BODY_BYTES", 5 * 1024 * 1024)
    rate_limit_per_minute: int = _int("RATE_LIMIT_PER_MINUTE", 30)
    trust_proxy_headers: bool = _bool("TRUST_PROXY_HEADERS", True)  # Cloud Run sits behind Google's front end
    enable_docs: bool = _bool("ENABLE_DOCS", False)
    log_level: str = os.environ.get("LOG_LEVEL", "INFO").upper()


settings = Settings()
