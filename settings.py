"""Defaults for ``auxiliary.advisor`` and the plugin's per-conversation caps."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DIRECTSDK = "claude-subscription-directsdk-experimental"

# Registered as the aux task's defaults (route fields plus the plugin-owned cap keys; Hermes keeps
# unknown keys verbatim). User config under auxiliary.advisor overrides any of these.
DEFAULTS: dict[str, Any] = {
    "provider": DIRECTSDK,
    "model": "claude-fable-5-2",
    "reasoning_effort": "",
    "timeout": 300,
    "fallback_chain": [{"provider": DIRECTSDK, "model": "claude-opus-5-5"}],
    "enabled": True,
    "max_transcript_tokens": 150000,
    "max_consults_per_session": 12,
    "max_session_input_tokens": 1500000,
    "max_output_tokens": 8000,
}


@dataclass(frozen=True)
class Limits:
    max_transcript_tokens: int
    max_consults_per_session: int
    max_session_input_tokens: int
    max_output_tokens: int


def advisor_block(cfg: dict) -> dict:
    """``cfg["auxiliary"]["advisor"]`` or ``{}``, tolerating missing or malformed sections."""
    aux = (cfg or {}).get("auxiliary") if isinstance(cfg, dict) else None
    block = aux.get("advisor") if isinstance(aux, dict) else None
    return block if isinstance(block, dict) else {}


def _int(block: dict, key: str) -> int:
    value = block.get(key, DEFAULTS[key])
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(DEFAULTS[key])


def load_limits(cfg: dict) -> Limits:
    block = advisor_block(cfg)
    return Limits(*(_int(block, k) for k in (
        "max_transcript_tokens", "max_consults_per_session", "max_session_input_tokens", "max_output_tokens")))
