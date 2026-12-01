"""Optional Gemini-written situation report.

Only aggregated, non-personal statistics are sent. The API key is read from
the ``GEMINI_API_KEY`` environment variable (inject it from Secret Manager on
Cloud Run); it is never logged or returned. Any failure falls back to the
deterministic template, so the system works fully offline.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TIMEOUT_S = 8
MAX_CHARS = 2_000

PROMPT = (
    "You are the planning officer of a District Emergency Operations Centre. Using ONLY the JSON facts "
    "below, write a concise situation report (max 120 words) for the incident commander: situation, "
    "top priorities with reasons, resource gaps. Do not invent numbers. Plain text, no markdown.\n\nFACTS:\n"
)


def generate_sitrep(facts: dict[str, Any]) -> str | None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    if not model.replace("-", "").replace(".", "").isalnum():
        logger.warning("Ignoring invalid GEMINI_MODEL value")
        return None
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": PROMPT + json.dumps(facts, default=str)[:6000]}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400},
        }
    ).encode()
    req = urllib.request.Request(  # noqa: S310 - constant https:// endpoint, model name validated above
        API_URL.format(model=model),
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:  # noqa: S310 - fixed https URL
            data = json.loads(resp.read(200_000))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
        logger.warning("Gemini sitrep unavailable: %s", type(exc).__name__)
        return None
    return str(text).strip()[:MAX_CHARS] or None
