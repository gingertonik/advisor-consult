"""The ``consult_advisor`` tool: schema, handler, and the unattended-run gate.

The consult itself (caps, provenance, the LLM call) lives in ``consult.run_consult``; this module
resolves the conversation, refuses unattended runs that have not opted in, and shapes the result as
JSON for the session model.

Unattended opt-in:
- Cron: the job's own ``enabled_toolsets`` names ``advisor`` (set with the cronjob tool or
  ``hermes cron``). A job without a per-job list runs on the ``cron`` platform default, which has the
  advisor toolset like every platform, so presence there is not an opt-in.
- Kanban: tasks carry no per-task toolset knob (kanban_db rejects toolset names in task skills; the
  worker's toolsets come from the assignee profile), so a kanban worker is allowed only when that
  profile's config sets ``auxiliary.advisor.allow_unattended: true``. The same key also allows every
  cron job of the profile.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

from .selection import conversation_key

logger = logging.getLogger(__name__)

TOOL_NAME = "consult_advisor"
TOOLSET = "advisor"
EMOJI = "🧭"
UNATTENDED_REFUSAL = "the advisor is not enabled for unattended runs"

DESCRIPTION = (
    "Ask a stronger advisor model for guidance on the current task. The advisor reads this whole "
    "conversation, including tool calls and results, and replies with a plan, a course correction, or "
    "confirmation that the approach is sound. It cannot act. Use this tool when you are about to commit "
    "to an approach on a multi-step task, when the same error keeps recurring, before declaring a "
    "substantial task complete, or when the user asks you to consult the advisor. Each call costs a full "
    "read of the conversation by the advisor, so routine steps do not need it. Treat the reply as advice "
    "to weigh against your own evidence: if a recommended step fails or the files contradict it, say so "
    "rather than following it. Optional `question` focuses the advice."
)

SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": DESCRIPTION,
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "What the advice should focus on. Omit for a general review of the work so far.",
            },
        },
        "required": [],
    },
}

_CTX: Any = None


def register(ctx) -> None:
    """Keep ``ctx`` for the handler and register the tool. No ``default_platforms``: on everywhere."""
    global _CTX
    _CTX = ctx
    ctx.register_tool(TOOL_NAME, TOOLSET, SCHEMA, handle, description=DESCRIPTION, emoji=EMOJI)


# --- seams (patched in tests) ---------------------------------------------------------------

def _load_config() -> dict:
    from hermes_cli.config import load_config_readonly
    return load_config_readonly()


def _cron_job(job_id: str) -> Optional[dict]:
    from cron.jobs import get_job
    return get_job(job_id)


def _bound_cron_execution() -> Any:
    """The cron run bound to this context even inside a delegated child.

    ``current_cron_execution()`` reads ``None`` in a delegate_task child, which would let a child of
    a cron job that never opted in consult freely. Reads Hermes's private ContextVar; kept to this one
    function and fails open to ``None`` (then only the public check applies).
    """
    try:
        from cron.execution_identity import _CURRENT
        bound = _CURRENT.get()
        return bound.execution if bound is not None else None
    except Exception:
        logger.debug("advisor-consult: bound cron execution lookup failed", exc_info=True)
        return None


# --- gate -----------------------------------------------------------------------------------

def _allow_unattended(cfg: Any) -> bool:
    from .settings import advisor_block
    return advisor_block(cfg).get("allow_unattended") is True


def _cron_job_opted_in(job_id: str) -> bool:
    try:
        job = _cron_job(job_id)
    except Exception:
        logger.debug("advisor-consult: cron job %s lookup failed", job_id, exc_info=True)
        return False
    toolsets = (job or {}).get("enabled_toolsets")
    return isinstance(toolsets, (list, tuple)) and TOOLSET in toolsets


def unattended_refusal(ctx) -> Optional[str]:
    """``UNATTENDED_REFUSAL`` for a cron or kanban run that has not opted in, else ``None``."""
    execution = None
    try:
        execution = ctx.current_cron_execution() if ctx is not None else None
    except Exception:
        logger.debug("advisor-consult: current_cron_execution failed", exc_info=True)
    if execution is None:
        execution = _bound_cron_execution()
    kanban = bool((os.environ.get("HERMES_KANBAN_TASK") or "").strip())
    if execution is None and not kanban:
        return None
    try:
        if _allow_unattended(_load_config()):
            return None
    except Exception:
        logger.debug("advisor-consult: config read failed", exc_info=True)
    if execution is not None and not kanban and _cron_job_opted_in(str(getattr(execution, "job_id", "") or "")):
        return None
    return UNATTENDED_REFUSAL


# --- handler --------------------------------------------------------------------------------

def _error(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


def handle(args: dict, *, session_id: str = "", conversation_id: str = "", **_: Any) -> str:
    ctx = _CTX
    if ctx is None:
        return _error("the advisor plugin is not registered in this process")
    refusal = unattended_refusal(ctx)
    if refusal:
        return _error(refusal)
    raw = (args or {}).get("question") if isinstance(args, dict) else None
    question = raw.strip() if isinstance(raw, str) else ""
    conv_id = conversation_id or conversation_key(session_id)
    try:
        from .consult import run_consult
        result = run_consult(ctx, session_id=session_id or "", conv_id=conv_id or "",
                             question=question or None, entry="tool")
    except Exception as exc:
        logger.warning("advisor-consult: consult failed: %s", exc, exc_info=True)
        return _error(f"advisor consult failed: {exc}")
    if getattr(result, "ok", False):
        return json.dumps({"advice": result.text}, ensure_ascii=False)
    return _error(getattr(result, "error", "") or "advisor consult failed")
