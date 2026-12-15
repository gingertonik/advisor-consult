"""advisor-consult: let any session's model consult a stronger advisor model.

``/advisor`` chooses the advisor (TUI: the /model picker via a local patch; elsewhere a numbered
list). The session model consults it through the ``consult_advisor`` tool. The advisor reads the
session transcript and replies with advice; it never acts. Design and plan:
~/.hermes/plans/2026-12-15-advisor-design.md, ~/.hermes/plans/2026-12-15-advisor-plan.md.

Submodules are imported inside ``register`` so that loading the package for tests never pulls in
modules a test does not need.
"""
from __future__ import annotations


def register(ctx) -> None:
    from . import command, settings, tool, transcript

    ctx.register_auxiliary_task(
        "advisor",
        display_name="Advisor",
        description="Stronger model the session can consult for a plan or course correction (consult_advisor tool).",
        defaults=settings.DEFAULTS,
    )
    transcript.register(ctx)
    tool.register(ctx)
    command.register(ctx)
