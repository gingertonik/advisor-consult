"""Which model advises: argument parsing, per-conversation state, effective choice."""
from __future__ import annotations

import logging
import shlex
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .settings import DEFAULTS, DIRECTSDK, advisor_block

logger = logging.getLogger(__name__)

ALIASES = {
    "opus": "claude-opus-5-5",
    "fable": "claude-fable-5-2",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
}
# The TUI picker's session-scope flag (apps/shared/src/slash-input.ts TUI_SESSION_MODEL_FLAG).
TUI_SESSION_FLAG = "--tui-session"
USAGE = "Usage: /advisor <opus|fable|sonnet|haiku|model> [--provider <slug>] [--reasoning <level>] [--global]"


@dataclass(frozen=True)
class AdvisorChoice:
    provider: str
    model: str
    reasoning: str = ""


def parse_set_args(raw: str) -> tuple[AdvisorChoice, bool]:
    """Parse a set form (also the exact string the TUI picker emits). Returns (choice, persist_global)."""
    try:
        tokens = shlex.split(raw or "")
    except ValueError as exc:
        raise ValueError(f"{USAGE} ({exc})") from exc
    if not tokens:
        raise ValueError(USAGE)
    model, provider, reasoning, persist = "", "", "", False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--provider", "--reasoning"):
            if i + 1 >= len(tokens):
                raise ValueError(f"{USAGE} ({tok} needs a value)")
            if tok == "--provider":
                provider = tokens[i + 1]
            else:
                reasoning = tokens[i + 1]
            i += 2
            continue
        if tok == "--global":
            persist = True
        elif tok in ("--session", TUI_SESSION_FLAG):
            persist = False
        elif tok.startswith("-"):
            raise ValueError(f"{USAGE} (unknown option {tok})")
        elif model:
            raise ValueError(f"{USAGE} (unexpected {tok})")
        else:
            model = tok
        i += 1
    if not model:
        raise ValueError(USAGE)
    model = ALIASES.get(model.lower(), model)
    if not provider:
        if model.startswith("claude-"):
            provider = DIRECTSDK
        else:
            raise ValueError(f"{USAGE} (give --provider for {model})")
    return AdvisorChoice(provider, model, reasoning), persist


class SessionState:
    """Per-conversation advisor state over a ``ctx.state``-like store (get/set of JSON values)."""

    def __init__(self, store: Any) -> None:
        self._store = store

    @staticmethod
    def _key(conv_id: str) -> str:
        safe = "".join(c if c.isalnum() or c in "_-.:" else "_" for c in str(conv_id))[:120]
        return f"conv:{safe}".replace("..", "._")

    def get(self, conv_id: str) -> dict:
        value = self._store.get(self._key(conv_id), None)
        return dict(value) if isinstance(value, dict) else {}

    def _update(self, conv_id: str, **changes: Any) -> dict:
        data = self.get(conv_id)
        for key, value in changes.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        self._store.set(self._key(conv_id), data)
        return data

    def set_choice(self, conv_id: str, choice: Optional[AdvisorChoice]) -> None:
        self._update(conv_id, choice=asdict(choice) if choice is not None else None)

    def set_enabled(self, conv_id: str, enabled: bool) -> None:
        self._update(conv_id, enabled=bool(enabled))

    def add_usage(self, conv_id: str, input_tokens: int) -> None:
        data = self.get(conv_id)
        self._update(conv_id, consults=int(data.get("consults", 0)) + 1,
                     input_tokens=int(data.get("input_tokens", 0)) + int(input_tokens))

    def set_last(self, conv_id: str, last: dict) -> None:
        self._update(conv_id, last=dict(last))

    def set_field(self, conv_id: str, key: str, value: Any) -> None:
        self._update(conv_id, **{key: value})


def effective_choice(cfg: dict, session: dict) -> AdvisorChoice:
    """The session's own choice if set, else ``auxiliary.advisor`` provider/model/reasoning_effort."""
    chosen = session.get("choice") if isinstance(session, dict) else None
    if isinstance(chosen, dict) and chosen.get("model") and chosen.get("provider"):
        return AdvisorChoice(str(chosen["provider"]), str(chosen["model"]), str(chosen.get("reasoning") or ""))
    block = advisor_block(cfg)
    return AdvisorChoice(str(block.get("provider") or DEFAULTS["provider"]),
                         str(block.get("model") or DEFAULTS["model"]),
                         str(block.get("reasoning_effort") or ""))


def conversation_key(session_id: str) -> str:
    """Compression-lineage root of ``session_id`` (stable across compression rotation), else the id itself.

    Same walk as ``agent.prompt_cache_scope.conversation_id`` (lineage root, then the ``tool``-rotation root), so it
    matches the ``conversation_id`` the tool dispatcher passes. Reads through an owned read-only handle on the
    profile's store that is closed on return and never creates the store; any failure yields ``session_id``.
    """
    sid = str(session_id or "")
    if not sid:
        return sid
    try:
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_persistence_reader
        with open_persistence_reader(get_hermes_home()) as store:
            lineage = store.lineage.lineage(sid)
            root = str(lineage[0]) if lineage and lineage[0] else sid
            if root == sid:
                root = str(store.lineage.tool_rotation_root(sid) or sid)
        return root or sid
    except Exception:
        logger.debug("advisor-consult: lineage lookup failed for %s", sid, exc_info=True)
        return sid
