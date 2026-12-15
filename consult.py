"""The consult engine: checks, transcript, ``ctx.llm.complete`` call, provenance, accounting, log."""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Optional

from .prompts import ADVISOR_SYSTEM, DEFAULT_QUESTION
from .selection import AdvisorChoice, SessionState, effective_choice
from .settings import DEFAULTS, advisor_block, load_limits

logger = logging.getLogger(__name__)

DISABLED_ERROR = "the user has turned the advisor off for this session"


@dataclass
class ConsultResult:
    ok: bool
    text: str
    model: str
    provider: str
    fell_back: bool
    input_tokens: int
    output_tokens: int
    latency_s: float
    error: str = ""


def _strip_1m(model: str) -> str:
    model = str(model or "").strip()
    return model[:-4] if model.endswith("[1m]") else model


def allowed_models(cfg: dict, choice: AdvisorChoice) -> set[tuple[str, str]]:
    """The chosen route plus every well-formed ``fallback_chain`` entry, models without ``[1m]``."""
    allowed = {(str(choice.provider), _strip_1m(choice.model))}
    chain = advisor_block(cfg).get("fallback_chain", DEFAULTS["fallback_chain"])
    for entry in chain if isinstance(chain, list) else []:
        if isinstance(entry, dict) and entry.get("provider") and entry.get("model"):
            allowed.add((str(entry["provider"]), _strip_1m(entry["model"])))
    return allowed


def _estimate(text: str) -> int:
    return math.ceil(len(text) / 4)


def log_consult(result: ConsultResult, conv_id: str, entry: str, *,
                chosen: Optional[AdvisorChoice] = None, transcript_tokens: Optional[int] = None) -> None:
    """Append one JSON line to ``$HERMES_HOME/advisor-consult/consults.jsonl``. Never transcript content."""
    try:
        from hermes_constants import get_hermes_home
        record: dict[str, Any] = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "conversation": str(conv_id),
            "entry": entry,
            "ok": bool(result.ok),
            "provider": result.provider,
            "model": result.model,
            "fell_back": bool(result.fell_back),
            "input_tokens": int(result.input_tokens),
            "output_tokens": int(result.output_tokens),
            "latency_s": round(float(result.latency_s), 3),
            "error": result.error,
        }
        if chosen is not None:
            record["chosen_provider"] = chosen.provider
            record["chosen_model"] = chosen.model
        if transcript_tokens is not None:
            record["transcript_tokens"] = int(transcript_tokens)
        path = get_hermes_home() / "advisor-consult" / "consults.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("advisor-consult: could not write consult log", exc_info=True)


def _load_transcript(session_id: str):
    from .transcript import CACHE, load_from_store
    found = CACHE.get(session_id)
    if not found or not found[1]:
        found = load_from_store(session_id)
    return found if found and found[1] else None


def run_consult(ctx, *, session_id: str, conv_id: str, question: Optional[str], entry: str) -> ConsultResult:
    from hermes_cli import config as hermes_config

    started = time.monotonic()
    cfg = hermes_config.load_config_readonly() or {}
    state = SessionState(ctx.state)
    session = state.get(conv_id)
    choice = effective_choice(cfg, session)
    limits = load_limits(cfg)
    transcript_tokens: Optional[int] = None

    def finish(result: ConsultResult) -> ConsultResult:
        log_consult(result, conv_id, entry, chosen=choice, transcript_tokens=transcript_tokens)
        return result

    def refuse(error: str) -> ConsultResult:
        return finish(ConsultResult(False, "", choice.model, choice.provider, False, 0, 0,
                                    time.monotonic() - started, error))

    if session.get("enabled", True) is False:
        return refuse(DISABLED_ERROR)
    consults = int(session.get("consults", 0) or 0)
    if consults >= limits.max_consults_per_session:
        return refuse(f"advisor consult limit reached for this conversation "
                      f"({consults} of {limits.max_consults_per_session} used)")

    try:
        found = _load_transcript(session_id)
    except Exception as exc:
        logger.warning("advisor-consult: transcript load failed for %s", session_id, exc_info=True)
        return refuse(f"could not read the session transcript: {exc}")
    transcript_text = ""
    if found:
        from .transcript import serialize
        transcript_text, transcript_tokens = serialize(found[0], found[1], limits.max_transcript_tokens)
    ask = (question or "").strip() or DEFAULT_QUESTION
    user_content = (
        "Session transcript of the model you are advising:\n\n"
        f"<transcript>\n{transcript_text}\n</transcript>\n\n"
        f"Its question for you: {ask}"
    )
    estimate = int(transcript_tokens or 0) + _estimate(ADVISOR_SYSTEM) + _estimate(user_content) - _estimate(transcript_text)
    used = int(session.get("input_tokens", 0) or 0)
    if used + estimate > limits.max_session_input_tokens:
        return refuse(f"advisor token budget for this conversation would be exceeded "
                      f"({used} used + about {estimate} for this consult > {limits.max_session_input_tokens})")
    if not found or not transcript_text.strip():
        return refuse("no transcript is available for this session yet")

    default = effective_choice(cfg, {})
    kwargs: dict[str, Any] = {}
    if (choice.provider, choice.model) != (default.provider, default.model):
        # Needs plugins.entries.advisor-consult.llm.allow_provider_override/allow_model_override.
        kwargs.update(provider=choice.provider, model=choice.model)
    # PluginLlm.complete() has no reasoning parameter, so choice.reasoning is not forwarded.
    timeout = advisor_block(cfg).get("timeout", DEFAULTS["timeout"])
    try:
        timeout = float(timeout)
        timeout = int(timeout) if timeout.is_integer() else timeout
    except (TypeError, ValueError):
        timeout = DEFAULTS["timeout"]

    messages = [{"role": "system", "content": ADVISOR_SYSTEM}, {"role": "user", "content": user_content}]
    try:
        reply = ctx.llm.complete(messages, task="advisor", max_tokens=limits.max_output_tokens,
                                 timeout=timeout, purpose="advisor consult", **kwargs)
    except Exception as exc:
        return refuse(f"advisor route {choice.provider}/{choice.model} failed: {type(exc).__name__}: {exc}")

    latency = time.monotonic() - started
    usage = getattr(reply, "usage", None)
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    ans_provider = str(getattr(reply, "provider", "") or "")
    ans_model = str(getattr(reply, "model", "") or "")
    if (ans_provider, _strip_1m(ans_model)) not in allowed_models(cfg, choice):
        return finish(ConsultResult(False, "", ans_model, ans_provider, False, in_tok, out_tok, latency,
                                    f"advisor route unavailable; Hermes answered with {ans_model}, "
                                    "which is not an advisor route"))
    fell_back = (ans_provider, _strip_1m(ans_model)) != (choice.provider, _strip_1m(choice.model))
    advice = str(getattr(reply, "text", "") or "").strip()
    if not advice:
        return finish(ConsultResult(False, "", ans_model, ans_provider, fell_back, in_tok, out_tok, latency,
                                    f"advisor {ans_model} returned an empty reply"))

    text = f"Advisor ({ans_model}): {advice}"
    if fell_back:
        text += f" (fallback from {choice.model})"
    state.add_usage(conv_id, in_tok or estimate)
    state.set_last(conv_id, {"model": ans_model, "provider": ans_provider,
                             "latency_s": round(latency, 3), "fell_back": fell_back})
    return finish(ConsultResult(True, text, ans_model, ans_provider, fell_back, in_tok, out_tok, latency))
