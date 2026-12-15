"""Transcript capture (``pre_api_request`` hook cache, session-store fallback) and serialization for the advisor.

The hook keeps the latest request per physical ``session_id``. When the cache has nothing for a session (first
consult after ``--resume`` or a gateway restart), ``load_from_store`` reads the session's messages and stored system
prompt from the session store. ``serialize`` turns either into labeled plain text within a token budget.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import warnings
from collections import OrderedDict
from typing import Any, Optional

from .settings import Limits  # noqa: F401  (budget comes from Limits.max_transcript_tokens at the call site)

logger = logging.getLogger(__name__)

MAX_CACHED_SESSIONS = 64
SYSTEM_PROMPT_MAX_CHARS = 20000
CLIPPED_TOOL_RESULT_CHARS = 2000
_SEP = "\n\n"
_REASONING_PART_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning"})


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


# -- cache --------------------------------------------------------------------------------------------------------

class TranscriptCache:
    """Latest ``(system_prompt, messages)`` per session id, LRU-bounded to ``MAX_CACHED_SESSIONS``."""

    def __init__(self, max_sessions: int = MAX_CACHED_SESSIONS) -> None:
        self._max = max_sessions
        self._data: "OrderedDict[str, tuple[str, list[dict]]]" = OrderedDict()
        self._lock = threading.Lock()

    def record(self, session_id: str, system_prompt: str, messages: list[dict]) -> None:
        entry = (system_prompt if isinstance(system_prompt, str) else "", list(messages))
        with self._lock:
            self._data[session_id] = entry
            self._data.move_to_end(session_id)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def append(self, session_id: str, message: dict) -> bool:
        """Add ``message`` to the session's cached list; False (nothing stored) when the session has no entry."""
        with self._lock:
            entry = self._data.get(session_id)
            if entry is None:
                return False
            self._data[session_id] = (entry[0], entry[1] + [message])
            self._data.move_to_end(session_id)
            return True

    def get(self, session_id: str) -> Optional[tuple[str, list[dict]]]:
        with self._lock:
            entry = self._data.get(session_id)
            if entry is not None:
                self._data.move_to_end(session_id)
            return entry

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


CACHE = TranscriptCache()


def on_pre_api_request(**kw: Any) -> None:
    try:
        session_id = kw.get("session_id")
        history = kw.get("conversation_history")
        if not session_id or not isinstance(session_id, str) or not isinstance(history, list):
            return None
        system_prompt = kw.get("system_prompt")
        CACHE.record(session_id, system_prompt if isinstance(system_prompt, str) else "", history)
    except Exception:  # a hook must never disturb the turn
        logger.debug("advisor transcript hook failed", exc_info=True)
    return None


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _tool_call_dict(call: Any) -> Optional[dict]:
    fn = _field(call, "function")
    name, args = _field(fn, "name"), _field(fn, "arguments")
    if not name:
        return None
    return {"id": str(_field(call, "id") or ""), "type": "function",
            "function": {"name": str(name), "arguments": args if isinstance(args, str) else json.dumps(args or {})}}


def _assistant_dict(message: Any) -> Optional[dict]:
    """Plain ``{"role", "content", "tool_calls"}`` form of a response's assistant message; reasoning dropped."""
    if message is None:
        return None
    content = _field(message, "content")
    calls = [c for c in (_tool_call_dict(c) for c in (_field(message, "tool_calls") or [])) if c]
    if not (isinstance(content, (str, list)) and content) and not calls:
        return None
    out: dict = {"role": "assistant", "content": content if isinstance(content, (str, list)) else ""}
    if calls:
        out["tool_calls"] = calls
    return out


def on_post_api_request(**kw: Any) -> None:
    """Append the response's assistant message (the one that may ask for the consult) to the session's cache.
    ``pre_api_request`` replaces the list on the next request, so nothing is duplicated."""
    try:
        session_id = kw.get("session_id")
        if not session_id or not isinstance(session_id, str):
            return None
        message = _assistant_dict(kw.get("assistant_message"))
        if message is not None:
            CACHE.append(session_id, message)
    except Exception:  # a hook must never disturb the turn
        logger.debug("advisor transcript post hook failed", exc_info=True)
    return None


def register(ctx: Any) -> None:
    ctx.register_hook("pre_api_request", on_pre_api_request)
    ctx.register_hook("post_api_request", on_post_api_request)


# -- session-store fallback ---------------------------------------------------------------------------------------

def load_from_store(session_id: str) -> Optional[tuple[str, list[dict]]]:
    """The session's stored system prompt and messages (private ``_`` keys stripped), or None when the session is
    unknown, has no messages, or the store cannot be read. ``SessionDB()`` resolves the store under HERMES_HOME."""
    if not session_id or not isinstance(session_id, str):
        return None
    try:
        import hermes_state

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            db = hermes_state.SessionDB(read_only=True)
        try:
            row = db.get_session(session_id)
            if row is None:
                return None
            messages = db.get_messages_as_conversation(session_id)
        finally:
            db.close()
    except Exception:
        logger.warning("advisor: could not read session %s from the session store", session_id, exc_info=True)
        return None
    cleaned = [{k: v for k, v in m.items() if not str(k).startswith("_")} for m in messages if isinstance(m, dict)]
    if not cleaned:
        return None
    system_prompt = row.get("system_prompt") if isinstance(row, dict) else None
    return (system_prompt if isinstance(system_prompt, str) else "", cleaned)


# -- serialization ------------------------------------------------------------------------------------------------

def _text_of(content: Any) -> str:
    """Visible text of a message ``content``: strings as-is; list parts keep text, drop thinking/reasoning."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in _REASONING_PART_TYPES:
                    continue
                if isinstance(part.get("text"), str):
                    out.append(part["text"])
                elif kind and ("image" in str(kind)):
                    out.append("[image]")
                elif kind:
                    out.append(f"[{kind}]")
        return "\n".join(out)
    if isinstance(content, dict):
        return _text_of([content])
    return str(content)


def _call_parts(call: Any) -> tuple[str, str, str]:
    """``(id, name, args_json)`` of an OpenAI-style tool call, tolerating malformed entries."""
    if not isinstance(call, dict):
        return "", "unknown", ""
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = fn.get("name") or call.get("name") or "unknown"
    args = fn.get("arguments", call.get("arguments", call.get("input")))
    if isinstance(args, str):
        try:
            args = json.dumps(json.loads(args), ensure_ascii=False)
        except (ValueError, TypeError):
            pass
    elif args is not None:
        try:
            args = json.dumps(args, ensure_ascii=False)
        except (TypeError, ValueError):
            args = str(args)
    return str(call.get("id") or ""), str(name), args or "{}"


class _Block:
    __slots__ = ("text", "clipped")

    def __init__(self, text: str, clipped: Optional[str] = None) -> None:
        self.text = text
        self.clipped = clipped  # shorter form, set only for tool results over the clip size


def _clip(body: str, limit: int) -> str:
    return body[:limit] + f"\n...[clipped {len(body) - limit} chars]"


def _render(messages: list) -> tuple[list[_Block], Optional[int], str]:
    """Blocks per message, index of the first user block, and the first system message's text."""
    blocks: list[_Block] = []
    first_user: Optional[int] = None
    history_system = ""
    names: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "system":
            if not history_system:
                history_system = _text_of(msg.get("content"))
            continue
        if role == "tool":
            name = msg.get("name") or msg.get("tool_name") or names.get(str(msg.get("tool_call_id") or "")) or "unknown"
            body = _text_of(msg.get("content"))
            label = f"[tool result {name}]\n"
            clipped = label + _clip(body, CLIPPED_TOOL_RESULT_CHARS) if len(body) > CLIPPED_TOOL_RESULT_CHARS else None
            blocks.append(_Block(label + body, clipped))
            continue
        if role == "assistant":
            lines = []
            text = _text_of(msg.get("content"))
            if text.strip():
                lines.append("[assistant]\n" + text)
            calls = msg.get("tool_calls")
            for call in calls if isinstance(calls, list) else []:
                cid, name, args = _call_parts(call)
                if cid:
                    names[cid] = name
                lines.append(f"[tool call {name}] {args}")
            if lines:
                blocks.append(_Block("\n".join(lines)))
            continue
        text = _text_of(msg.get("content"))
        label = "[user]" if role == "user" else f"[{role or 'message'}]"
        if role == "user" and first_user is None:
            first_user = len(blocks)
        blocks.append(_Block(f"{label}\n{text}"))
    return blocks, first_user, history_system


def _omitted(n: int) -> str:
    return f"[{n} messages omitted]"


def _pieces(header: Optional[str], texts: list[Optional[str]]) -> list[str]:
    """Join kept texts; runs of dropped (``None``) entries become one omission marker."""
    parts = [header] if header else []
    run = 0
    for t in texts:
        if t is None:
            run += 1
            continue
        if run:
            parts.append(_omitted(run))
            run = 0
        parts.append(t)
    if run:
        parts.append(_omitted(run))
    return parts


def _assemble(header: Optional[str], texts: list[Optional[str]]) -> str:
    return _SEP.join(_pieces(header, texts))


def _length(header: Optional[str], texts: list[Optional[str]]) -> int:
    parts = _pieces(header, texts)
    return sum(map(len, parts)) + len(_SEP) * max(len(parts) - 1, 0)


def _hard_fit(text: str, max_chars: int) -> str:
    """Last resort: keep the head and the tail of ``text`` within ``max_chars``."""
    if len(text) <= max_chars:
        return text
    marker = "\n...[clipped]...\n"
    if max_chars <= len(marker):
        return text[:max(max_chars, 0)]
    keep = max_chars - len(marker)
    head = keep // 3
    return text[:head] + marker + text[len(text) - (keep - head):]


def serialize(system_prompt: str, messages: list[dict], budget_tokens: int) -> tuple[str, int]:
    """Labeled transcript text and its token estimate (``ceil(chars / 4)``), at most ``budget_tokens``.

    Over budget: the first user message and the newest messages stay whole; middle tool results are clipped to
    2000 chars oldest first, then middle messages are dropped oldest first behind ``[N messages omitted]``.
    """
    max_chars = max(int(budget_tokens), 0) * 4
    blocks, first_user, history_system = _render(messages if isinstance(messages, list) else [])
    system = system_prompt if isinstance(system_prompt, str) and system_prompt.strip() else history_system
    header = None
    if system:
        if len(system) > SYSTEM_PROMPT_MAX_CHARS:
            system = _clip(system, SYSTEM_PROMPT_MAX_CHARS)
        header = "[system]\n" + system

    texts: list[Optional[str]] = [b.text for b in blocks]

    def total() -> int:
        return _length(header, texts)

    if total() > max_chars:
        last = len(blocks) - 1
        middle = [i for i in range(len(blocks)) if i != first_user and i != last]
        # Phase 1: clip middle tool results, oldest first, until it fits.
        size = total()
        for i in middle:
            if size <= max_chars:
                break
            b = blocks[i]
            if b.clipped is not None and texts[i] == b.text:
                size -= len(b.text) - len(b.clipped)
                texts[i] = b.clipped
        # Phase 2: drop middle messages, oldest first.
        if total() > max_chars:
            for i in middle:
                texts[i] = None
                if total() <= max_chars:
                    break
        # Phase 3: still over (huge first user, newest message or system prompt): clip each kept piece.
        if total() > max_chars:
            if header is not None and len(header) > max_chars // 4:
                header = _hard_fit(header, max_chars // 4)
            kept = [i for i, t in enumerate(texts) if t is not None]
            if kept:
                room = max_chars - (len(header) + len(_SEP) if header else 0) - 64 * (len(blocks) - len(kept) > 0)
                share = max(room // len(kept) - len(_SEP), 0)
                for i in kept:
                    if blocks[i].clipped is not None and len(blocks[i].clipped) < len(texts[i]):
                        texts[i] = blocks[i].clipped
                    texts[i] = _hard_fit(texts[i], share)

    text = _assemble(header, texts)
    if len(text) > max_chars:  # guard: never exceed the budget
        text = _hard_fit(text, max_chars)
    return text, estimate_tokens(text)
