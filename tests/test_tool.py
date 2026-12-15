import json
import os
import sys
import types
import unittest
from dataclasses import dataclass
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

pkg = load()
from advisor_consult import tool  # noqa: E402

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
REFUSAL = "the advisor is not enabled for unattended runs"


@dataclass
class FakeResult:
    ok: bool
    text: str = ""
    model: str = "claude-fable-5-2"
    provider: str = "claude-subscription-directsdk-experimental"
    fell_back: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str = ""


class StubConsult:
    """Stands in for consult.run_consult; counts consults per conversation like the real cap does."""

    def __init__(self, result=None, exc=None):
        self.result = result or FakeResult(ok=True, text="Advisor (claude-fable-5-2): looks sound")
        self.exc = exc
        self.calls = []
        self.consults = {}

    def __call__(self, ctx, *, session_id, conv_id, question, entry):
        self.calls.append(dict(ctx=ctx, session_id=session_id, conv_id=conv_id, question=question, entry=entry))
        if self.exc is not None:
            raise self.exc
        self.consults[conv_id] = self.consults.get(conv_id, 0) + 1
        return self.result

    def module(self):
        mod = types.ModuleType("advisor_consult.consult")
        mod.run_consult = self
        mod.ConsultResult = FakeResult
        return mod


@dataclass(frozen=True)
class FakeCronExecution:
    job_id: str = "job1"
    job_name: str = "nightly"


class FakeCtx:
    def __init__(self, cron=None):
        self.cron = cron
        self.registered = []

    def current_cron_execution(self):
        return self.cron

    def register_tool(self, *args, **kwargs):
        self.registered.append((args, kwargs))


class ToolTestBase(unittest.TestCase):
    def setUp(self):
        self.stub = StubConsult()
        self.ctx = FakeCtx()
        self.cfg = {}
        self.jobs = {}
        patches = [
            mock.patch.dict(sys.modules, {"advisor_consult.consult": self.stub.module()}),
            mock.patch.object(tool, "_CTX", self.ctx),
            mock.patch.object(tool, "_load_config", lambda: self.cfg),
            mock.patch.object(tool, "_cron_job", lambda job_id: self.jobs.get(job_id)),
            mock.patch.object(tool, "_bound_cron_execution", lambda: None),
            mock.patch.object(tool, "conversation_key", lambda sid: f"root-of-{sid}"),
        ]
        env = dict(os.environ)
        env.pop("HERMES_KANBAN_TASK", None)
        patches.append(mock.patch.dict(os.environ, env, clear=True))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def call(self, args=None, **kw):
        return json.loads(tool.handle(args if args is not None else {}, **kw))


class SchemaTests(ToolTestBase):
    def test_schema_names_no_model(self):
        blob = json.dumps(tool.SCHEMA).lower()
        self.assertFalse(any(m in blob for m in ("opus", "fable", "sonnet", "haiku", "claude-")))

    def test_schema_shape_and_exact_description(self):
        self.assertEqual(tool.SCHEMA["name"], "consult_advisor")
        self.assertEqual(tool.SCHEMA["description"], DESCRIPTION)
        self.assertEqual(tool.DESCRIPTION, DESCRIPTION)
        params = tool.SCHEMA["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertEqual(list(params["properties"]), ["question"])
        self.assertEqual(params["properties"]["question"]["type"], "string")
        self.assertEqual(params.get("required", []), [])

    def test_register_wires_tool_on_every_platform(self):
        ctx = FakeCtx()
        tool.register(ctx)
        self.assertIs(tool._CTX, ctx)
        (args, kwargs), = ctx.registered
        self.assertEqual(args[:4], ("consult_advisor", "advisor", tool.SCHEMA, tool.handle))
        self.assertEqual(kwargs["description"], DESCRIPTION)
        self.assertTrue(kwargs["emoji"])
        self.assertFalse(kwargs.get("default_platforms"))  # empty: on for every platform

    def test_dispatcher_passes_context_kwargs(self):
        from tools.registry import _kwargs_accepted_by
        offered = {"session_id": "s", "conversation_id": "c", "task_id": "t", "user_task": "u"}
        accepted = _kwargs_accepted_by(tool.handle, offered)
        self.assertEqual(accepted["session_id"], "s")
        self.assertEqual(accepted["conversation_id"], "c")


class HandlerTests(ToolTestBase):
    def test_handler_returns_advice_json(self):
        out = self.call({"question": "  is the plan sound?  "}, session_id="s1", conversation_id="c1")
        self.assertEqual(out, {"advice": "Advisor (claude-fable-5-2): looks sound"})
        call, = self.stub.calls
        self.assertIs(call["ctx"], self.ctx)
        self.assertEqual((call["session_id"], call["conv_id"], call["question"], call["entry"]),
                         ("s1", "c1", "is the plan sound?", "tool"))

    def test_blank_question_becomes_none(self):
        self.call({"question": "   "}, session_id="s1", conversation_id="c1")
        self.call({}, session_id="s1", conversation_id="c1")
        self.assertEqual([c["question"] for c in self.stub.calls], [None, None])

    def test_handler_returns_error_json(self):
        self.stub.result = FakeResult(ok=False, error="advisor consult cap reached (12)")
        out = self.call({}, session_id="s1", conversation_id="c1")
        self.assertEqual(out, {"error": "advisor consult cap reached (12)"})

    def test_engine_exception_becomes_error_json(self):
        self.stub.exc = RuntimeError("provider 'gone' not configured")
        out = self.call({}, session_id="s1", conversation_id="c1")
        self.assertIn("error", out)
        self.assertIn("gone", out["error"])

    def test_missing_conversation_id_uses_lineage_root(self):
        self.call({}, session_id="s9")
        self.assertEqual(self.stub.calls[0]["conv_id"], "root-of-s9")

    def test_child_shares_parent_cap(self):
        # A delegate_task child reports its parent's conversation_id with its own session_id.
        self.call({}, session_id="parent-sess", conversation_id="conv-1")
        self.call({}, session_id="child-sess", conversation_id="conv-1")
        self.assertEqual(self.stub.consults, {"conv-1": 2})
        self.assertEqual([c["session_id"] for c in self.stub.calls], ["parent-sess", "child-sess"])

    def test_unregistered_plugin_reports_error(self):
        with mock.patch.object(tool, "_CTX", None):
            out = self.call({}, session_id="s1")
        self.assertIn("error", out)
        self.assertEqual(self.stub.calls, [])


class UnattendedTests(ToolTestBase):
    def test_interactive_session_allowed(self):
        self.assertIsNone(tool.unattended_refusal(self.ctx))

    def test_cron_run_refused_by_default(self):
        self.ctx.cron = FakeCronExecution()
        self.jobs["job1"] = {"id": "job1", "enabled_toolsets": None}
        self.assertEqual(tool.unattended_refusal(self.ctx), REFUSAL)
        out = self.call({}, session_id="s1", conversation_id="c1")
        self.assertEqual(out, {"error": REFUSAL})
        self.assertEqual(self.stub.calls, [])

    def test_cron_job_without_advisor_toolset_refused(self):
        self.ctx.cron = FakeCronExecution()
        self.jobs["job1"] = {"id": "job1", "enabled_toolsets": ["web", "terminal"]}
        self.assertEqual(tool.unattended_refusal(self.ctx), REFUSAL)

    def test_cron_job_opts_in_with_advisor_toolset(self):
        self.ctx.cron = FakeCronExecution()
        self.jobs["job1"] = {"id": "job1", "enabled_toolsets": ["web", "advisor"]}
        self.assertIsNone(tool.unattended_refusal(self.ctx))
        self.assertIn("advice", self.call({}, session_id="s1", conversation_id="c1"))

    def test_cron_job_lookup_failure_refuses(self):
        self.ctx.cron = FakeCronExecution(job_id="vanished")
        self.assertEqual(tool.unattended_refusal(self.ctx), REFUSAL)

    def test_cron_child_detected_through_bound_execution(self):
        # Delegated children read None from current_cron_execution(); the bound run still gates them.
        with mock.patch.object(tool, "_bound_cron_execution", lambda: FakeCronExecution()):
            self.jobs["job1"] = {"id": "job1"}
            self.assertEqual(tool.unattended_refusal(self.ctx), REFUSAL)
            self.jobs["job1"] = {"id": "job1", "enabled_toolsets": ["advisor"]}
            self.assertIsNone(tool.unattended_refusal(self.ctx))

    def test_kanban_worker_refused_by_default(self):
        os.environ["HERMES_KANBAN_TASK"] = "t_123"
        self.assertEqual(tool.unattended_refusal(self.ctx), REFUSAL)
        self.assertEqual(self.call({}, session_id="s1"), {"error": REFUSAL})

    def test_blank_kanban_env_is_not_a_worker(self):
        os.environ["HERMES_KANBAN_TASK"] = "  "
        self.assertIsNone(tool.unattended_refusal(self.ctx))

    def test_allow_unattended_config_opts_in_kanban_and_cron(self):
        self.cfg = {"auxiliary": {"advisor": {"allow_unattended": True}}}
        os.environ["HERMES_KANBAN_TASK"] = "t_123"
        self.assertIsNone(tool.unattended_refusal(self.ctx))
        self.ctx.cron = FakeCronExecution()
        self.jobs["job1"] = {"id": "job1"}
        self.assertIsNone(tool.unattended_refusal(self.ctx))

    def test_allow_unattended_must_be_true(self):
        self.cfg = {"auxiliary": {"advisor": {"allow_unattended": "yes"}}}
        os.environ["HERMES_KANBAN_TASK"] = "t_123"
        self.assertEqual(tool.unattended_refusal(self.ctx), REFUSAL)


if __name__ == "__main__":
    unittest.main()
