"""``/advisor``: choose the advisor model the session can consult. It never runs a consult itself.

Forms: ``""`` (status plus a numbered list of configured models), ``<n>`` (pick from that list),
set forms (``parse_set_args``; ``--global`` also saves ``auxiliary.advisor.*``), ``status``,
``off`` / ``on`` (session switch), ``ask <focus>`` (queues a user message asking for a consult).
"""
from __future__ import annotations

import contextlib
import io
import logging
import re
from typing import Any, Optional

from .selection import AdvisorChoice, SessionState, conversation_key, effective_choice, parse_set_args
from .settings import DEFAULTS, advisor_block, load_limits

logger = logging.getLogger(__name__)

_CTX: Any = None

DESCRIPTION = "Choose the advisor model the session can consult"
ARGS_HINT = "[model|n|status|off|on|ask <focus>]"
NO_LIST = "Run /advisor first to list models"
ASK_USAGE = "Usage: /advisor ask <focus>"

# Claude Code's pairing table: an advisor below the main model is refused there; here it only warns.
_RANK = {"claude-haiku-5-5": 0, "claude-sonnet-5-5": 1, "claude-opus-5-5": 2, "claude-fable-5-2": 3}


def register(ctx) -> None:
    global _CTX
    _CTX = ctx
    ctx.register_command("advisor", handle, description=DESCRIPTION, args_hint=ARGS_HINT)


# ---------------------------------------------------------------- seams (patched in tests)

def _load_cfg() -> dict:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        logger.debug("advisor-consult: config read failed", exc_info=True)
        return {}


def inventory_rows(cfg: dict) -> list[tuple[str, str, str]]:
    """``(provider_slug, provider_label, model)`` for every configured, authenticated provider, from the
    same inventory ``/model`` uses (the TUI's ``model.options`` builds its context the same way)."""
    from hermes_cli.inventory import build_model_options_payload, load_picker_context
    payload = build_model_options_payload(load_picker_context())
    rows: list[tuple[str, str, str]] = []
    for prov in payload.get("providers") or []:
        if not isinstance(prov, dict) or prov.get("authenticated") is False:
            continue
        slug = str(prov.get("slug") or "")
        label = str(prov.get("name") or slug)
        for model in prov.get("models") or []:
            if slug and model:
                rows.append((slug, label, str(model)))
    return rows


def _save_default(choice: AdvisorChoice) -> Optional[str]:
    """Persist via ``set_config_value``; returns an error string instead of raising or exiting."""
    out = io.StringIO()
    try:
        from hermes_cli import config as hconfig
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            hconfig.set_config_value("auxiliary.advisor.provider", choice.provider)
            hconfig.set_config_value("auxiliary.advisor.model", choice.model)
            hconfig.set_config_value("auxiliary.advisor.reasoning_effort", choice.reasoning)
    except SystemExit:
        msg = out.getvalue().strip().splitlines()
        return msg[-1] if msg else "config write refused"
    except Exception as exc:  # noqa: BLE001
        logger.debug("advisor-consult: set_config_value failed", exc_info=True)
        return str(exc) or type(exc).__name__
    return None


# ---------------------------------------------------------------- helpers

def _norm_claude(model: str) -> str:
    """``anthropic/claude-opus-5.5[1m]`` -> ``claude-opus-5-5`` for ranking only."""
    m = str(model or "").strip().lower()
    m = re.sub(r"\[[^\]]*\]$", "", m)
    m = m.rsplit("/", 1)[-1]
    return m.replace(".", "-")


def _main_model(cfg: dict) -> str:
    model = cfg.get("model") if isinstance(cfg, dict) else None
    if isinstance(model, dict):
        model = model.get("default") or model.get("name") or ""
    return re.sub(r"\[[^\]]*\]$", "", str(model or "").strip())


def _pairing_note(cfg: dict, choice: AdvisorChoice) -> str:
    main = _main_model(cfg)
    a_rank, m_rank = _RANK.get(_norm_claude(choice.model)), _RANK.get(_norm_claude(main))
    if a_rank is None or m_rank is None or a_rank >= m_rank:
        return ""
    return (f"Note: {choice.model} ranks below the main model {main}; "
            "Claude Code would refuse this pairing.")


def _set_reply(cfg: dict, choice: AdvisorChoice, saved_err: Optional[str], persisted: bool) -> str:
    reply = f"Advisor set to {choice.model} ({choice.provider})"
    if persisted:
        reply += ", saved as default" if saved_err is None else f" for this session; could not save as default ({saved_err})"
    note = _pairing_note(cfg, choice)
    return f"{reply}\n{note}" if note else reply


def _fallback_models(cfg: dict) -> list[str]:
    chain = advisor_block(cfg).get("fallback_chain", DEFAULTS["fallback_chain"])
    out = []
    for entry in chain if isinstance(chain, list) else []:
        if isinstance(entry, dict) and entry.get("model"):
            out.append(str(entry["model"]))
    return out


def _rows_or_none(cfg: dict) -> Optional[list[tuple[str, str, str]]]:
    try:
        return inventory_rows(cfg)
    except Exception:
        logger.debug("advisor-consult: inventory failed", exc_info=True)
        return None


def _status_lines(cfg: dict, session: dict, rows: Optional[list] = None) -> list[str]:
    choice = effective_choice(cfg, session)
    scope = "session" if isinstance(session.get("choice"), dict) and session["choice"].get("model") else "default"
    limits = load_limits(cfg)
    fallback = _fallback_models(cfg)
    lines = [
        f"Advisor: {choice.model} ({choice.provider}) [{scope}]",
        f"Fallback: {', '.join(fallback) if fallback else 'none'}",
        f"Consults this session: {int(session.get('consults', 0) or 0)}/{limits.max_consults_per_session}",
        f"Advisor input tokens: {int(session.get('input_tokens', 0) or 0)}/{limits.max_session_input_tokens}",
    ]
    last = session.get("last")
    if isinstance(last, dict) and last.get("model"):
        latency = last.get("latency_s", last.get("latency"))
        try:
            lines.append(f"Last: {last['model']}, {float(latency):.1f}s")
        except (TypeError, ValueError):
            lines.append(f"Last: {last['model']}")
    else:
        lines.append("Last: none")
    if session.get("enabled") is False:
        lines.append("Advisor is off for this session")
    elif session.get("enabled") is not True and advisor_block(cfg).get("enabled", True) is False:
        lines.append("Advisor is off (default off; /advisor on to enable here)")
    if rows and choice.provider not in {slug for slug, _l, _m in rows}:
        lines.append(f"Warning: provider {choice.provider} is not configured; "
                     "consults on this route will fail until it is set up or the advisor is changed.")
    return lines


# ---------------------------------------------------------------- handler

def handle(raw_args: str, *, session_id: str = "", session_key: str = "", **_: Any) -> str:
    if _CTX is None:
        return "advisor-consult is not registered"
    raw = (raw_args or "").strip()
    cfg = _load_cfg()
    state = SessionState(_CTX.state)
    conv = conversation_key(session_id)
    session = state.get(conv)
    word, _sep, rest = raw.partition(" ")
    word = word.lower()

    if raw == "":
        rows = _rows_or_none(cfg) or []
        state.set_field(conv, "last_list", [list(r) for r in rows])
        lines = _status_lines(cfg, session, rows) + ["", "Configured models:"]
        if rows:
            lines += [f"  {i}. {model}  ({label})" for i, (_slug, label, model) in enumerate(rows, 1)]
        else:
            lines.append("  (none found)")
        lines.append("Pick with /advisor <n>, or /advisor <model> --provider <slug>")
        return "\n".join(lines)

    if raw.isdigit():
        listed = session.get("last_list")
        if not isinstance(listed, list) or not listed:
            return NO_LIST
        n = int(raw)
        if not 1 <= n <= len(listed):
            return f"No entry {n} in the last list (1-{len(listed)}). {NO_LIST}"
        slug, _label, model = listed[n - 1]
        choice = AdvisorChoice(str(slug), str(model), "")
        state.set_choice(conv, choice)
        return _set_reply(cfg, choice, None, False)

    if raw.lower() == "status":
        return "\n".join(_status_lines(cfg, session, _rows_or_none(cfg)))

    if raw.lower() == "off":
        state.set_enabled(conv, False)
        return "Advisor off for this session"
    if raw.lower() == "on":
        state.set_enabled(conv, True)
        return "Advisor on for this session"

    if word == "ask":
        focus = rest.strip()
        if not focus:
            return ASK_USAGE
        text = f"Consult the advisor about {focus} before continuing."
        try:
            if session_key:
                ok = _CTX.inject_message(text, role="user", session_key=session_key)
            else:
                ok = _CTX.inject_message(text, role="user")
        except Exception:
            logger.debug("advisor-consult: inject_message failed", exc_info=True)
            ok = False
        return "Asked the session model to consult the advisor" if ok else \
            "Could not queue the request; type it as a message instead."

    try:
        choice, persist = parse_set_args(raw)
    except ValueError as exc:
        return str(exc)
    state.set_choice(conv, choice)
    err = _save_default(choice) if persist else None
    return _set_reply(cfg, choice, err, persist)
