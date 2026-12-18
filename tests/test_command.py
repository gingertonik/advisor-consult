import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

pkg = load()
import advisor_consult.command as command  # noqa: E402
from advisor_consult.selection import AdvisorChoice, SessionState, effective_choice  # noqa: E402

DSDK = "claude-subscription-directsdk-experimental"
ROWS = [
    (DSDK, "Claude Subscription DirectSDK (Experimental)", "claude-opus-5-5"),
    ("acme", "Acme", "strong-xl"),
    ("anthropic", "Anthropic", "claude-haiku-5-5"),
]


class FakeStore:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class FakeCtx:
    def __init__(self, inject_ok=True):
        self.state = FakeStore()
        self.commands = []
        self.injected = []
        self.inject_ok = inject_ok

    def register_command(self, name, handler, description="", args_hint=""):
        self.commands.append((name, handler, description, args_hint))

    def inject_message(self, content, role="user", **kw):
        self.injected.append((content, role, kw))
        return self.inject_ok


def lineage(sid):
    return {"s1": "c1", "s2": "c1"}.get(sid, sid)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.ctx = FakeCtx()
        command.register(self.ctx)
        self.state = SessionState(self.ctx.state)
        self.cfg = {"model": {"default": "claude-haiku-5-5", "provider": DSDK}}
        self.patches = [
            mock.patch.object(command, "_load_cfg", lambda: self.cfg),
            mock.patch.object(command, "inventory_rows", lambda cfg: list(ROWS)),
            mock.patch.object(command, "conversation_key", lineage),
            mock.patch("hermes_cli.config.set_config_value"),
        ]
        started = [p.start() for p in self.patches]
        self.setval = started[-1]
        self.addCleanup(mock.patch.stopall)

    def h(self, raw, sid="s1"):
        return command.handle(raw, session_id=sid, session_key="k1", source="cli", platform="cli")

    # registration
    def test_register_records_command(self):
        name, handler, desc, hint = self.ctx.commands[-1]
        self.assertEqual(name, "advisor")
        self.assertIs(handler, command.handle)
        self.assertEqual(desc, "Choose the advisor model the session can consult")
        self.assertEqual(hint, "[model|n|status|off|on|ask <focus>]")
        self.assertIs(command._CTX, self.ctx)

    # set forms
    def test_set_session_only_does_not_write_config(self):
        reply = self.h("opus")
        self.assertTrue(reply.startswith(f"Advisor set to claude-opus-5-5 ({DSDK})"), reply)
        self.assertNotIn("saved as default", reply)
        self.setval.assert_not_called()
        self.assertEqual(self.state.get("c1")["choice"]["model"], "claude-opus-5-5")

    def test_set_global_writes_three_keys(self):
        reply = self.h("strong --provider acme --reasoning high --global")
        self.assertEqual(reply, "Advisor set to strong (acme), saved as default")
        self.assertEqual(self.setval.call_args_list, [
            mock.call("auxiliary.advisor.provider", "acme"),
            mock.call("auxiliary.advisor.model", "strong"),
            mock.call("auxiliary.advisor.reasoning_effort", "high"),
        ])

    def test_set_global_failure_is_reported_not_raised(self):
        self.setval.side_effect = SystemExit(1)
        reply = self.h("opus --global")
        self.assertIn("Advisor set to claude-opus-5-5", reply)
        self.assertNotIn("saved as default", reply)
        self.assertIn("could not save as default", reply)
        self.assertEqual(self.state.get("c1")["choice"]["model"], "claude-opus-5-5")

    def test_bad_set_args_returns_usage(self):
        reply = self.h("strong")
        self.assertTrue(reply.startswith("Usage: /advisor"), reply)
        self.assertNotIn("choice", self.state.get("c1"))

    # numbered list
    def test_bare_lists_and_saves_last_list(self):
        reply = self.h("")
        self.assertIn("Advisor: claude-fable-5-2", reply)
        self.assertIn("Configured models:", reply)
        self.assertIn("  1. claude-opus-5-5  (Claude Subscription DirectSDK (Experimental))", reply)
        self.assertIn("  2. strong-xl  (Acme)", reply)
        self.assertTrue(reply.endswith("Pick with /advisor <n>, or /advisor <model> --provider <slug>"), reply)
        self.assertEqual(len(self.state.get("c1")["last_list"]), 3)

    def test_number_selects_from_last_list(self):
        self.h("")
        reply = self.h("2")
        self.assertEqual(reply, "Advisor set to strong-xl (acme)")
        self.assertEqual(effective_choice(self.cfg, self.state.get("c1")),
                         AdvisorChoice("acme", "strong-xl", ""))
        self.setval.assert_not_called()

    def test_number_out_of_range(self):
        self.h("")
        reply = self.h("9")
        self.assertIn("No entry 9", reply)
        self.assertNotIn("choice", self.state.get("c1"))

    def test_number_without_list_explains(self):
        self.assertEqual(self.h("1"), "Run /advisor first to list models")

    # Review Focus 4
    def test_choice_survives_compression_rotation(self):
        self.h("opus", sid="s1")
        self.assertEqual(effective_choice(self.cfg, self.state.get("c1")).model, "claude-opus-5-5")
        self.assertEqual(self.state.get(command.conversation_key("s2"))["choice"]["model"], "claude-opus-5-5")
        self.assertIn("claude-opus-5-5 (" + DSDK + ") [session]", self.h("status", sid="s2"))

    # status
    def test_status_default(self):
        reply = self.h("status")
        lines = reply.splitlines()
        self.assertEqual(lines[0], f"Advisor: claude-fable-5-2 ({DSDK}) [default]")
        self.assertEqual(lines[1], "Fallback: claude-opus-5-5")
        self.assertEqual(lines[2], "Consults this session: 0/12")
        self.assertEqual(lines[3], "Advisor input tokens: 0/1500000")
        self.assertEqual(lines[4], "Last: none")
        self.assertNotIn("off", reply)

    def test_status_shows_off_by_default_until_on(self):
        self.cfg.setdefault("auxiliary", {}).setdefault("advisor", {})["enabled"] = False
        self.assertIn("Advisor is off (default off; /advisor on to enable here)", self.h("status"))
        self.h("on")
        self.assertNotIn("Advisor is off", self.h("status"))

    def test_status_with_usage_and_last(self):
        self.state.add_usage("c1", 4000)
        self.state.set_last("c1", {"model": "claude-opus-5-5", "latency_s": 12.34})
        self.cfg["auxiliary"] = {"advisor": {"max_consults_per_session": 5}}
        reply = self.h("status")
        self.assertIn("Consults this session: 1/5", reply)
        self.assertIn("Advisor input tokens: 4000/1500000", reply)
        self.assertIn("Last: claude-opus-5-5, 12.3s", reply)

    def test_status_flags_unconfigured_provider(self):
        self.h("gone-model --provider removed-provider")
        reply = self.h("status")
        self.assertIn("removed-provider", reply.splitlines()[-1])
        self.assertIn("not configured", reply)

    # on/off
    def test_off_then_tool_refuses(self):
        self.assertEqual(self.h("off"), "Advisor off for this session")
        self.assertIs(self.state.get("c1")["enabled"], False)
        self.assertIn("Advisor is off for this session", self.h("status"))
        self.assertEqual(self.h("on"), "Advisor on for this session")
        self.assertIs(self.state.get("c1")["enabled"], True)
        self.assertNotIn("Advisor is off", self.h("status"))

    # ask
    def test_ask_injects_exact_text(self):
        reply = self.h("ask the migration plan")
        self.assertEqual(reply, "Asked the session model to consult the advisor")
        content, role, _kw = self.ctx.injected[-1]
        self.assertEqual(content, "Consult the advisor about the migration plan before continuing.")
        self.assertEqual(role, "user")

    def test_ask_injection_refused(self):
        self.ctx.inject_ok = False
        self.assertEqual(self.h("ask x"), "Could not queue the request; type it as a message instead.")

    def test_ask_without_focus(self):
        self.assertTrue(self.h("ask").startswith("Usage: /advisor ask"))
        self.assertEqual(self.ctx.injected, [])

    # pairing
    def test_pairing_warning_fable_main_opus_advisor(self):
        self.cfg["model"] = {"default": "claude-fable-5-2[1m]"}
        reply = self.h("opus")
        self.assertEqual(reply.splitlines()[-1],
                         "Note: claude-opus-5-5 ranks below the main model claude-fable-5-2; "
                         "Claude Code would refuse this pairing.")

    def test_no_pairing_warning_when_advisor_stronger_or_unknown(self):
        self.cfg["model"] = "claude-sonnet-5-5"
        self.assertNotIn("Note:", self.h("opus"))
        self.assertNotIn("Note:", self.h("strong --provider acme"))
        self.cfg["model"] = {"default": "strong"}
        self.assertNotIn("Note:", self.h("haiku"))

    def test_no_em_dash_or_exclamation_in_replies(self):
        self.h("")
        for raw in ("", "status", "off", "on", "opus --global", "1", "ask x", "bogus --x"):
            reply = self.h(raw)
            self.assertNotIn("\u2014", reply)
            self.assertNotIn("!", reply)


class RealLineageTests(unittest.TestCase):
    """Review Focus 4 against a real temp store: no conversation_key mock (final-review.md C1)."""

    def setUp(self):
        import shutil
        import tempfile
        import warnings
        self.home = tempfile.mkdtemp(prefix="advisor-rf4-")
        self.addCleanup(shutil.rmtree, self.home, True)
        old = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self.home
        self.addCleanup(lambda: os.environ.__setitem__("HERMES_HOME", old) if old is not None
                        else os.environ.pop("HERMES_HOME", None))
        import hermes_state
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            db = hermes_state.SessionDB()
        try:
            db.create_session("s1", "cli")
            db.end_session("s1", "compression")
            db.create_session("s2", "cli", parent_session_id="s1")
        finally:
            db.close()
        self.ctx = FakeCtx()
        command.register(self.ctx)
        self.state = SessionState(self.ctx.state)
        self.cfg = {"model": {"default": "claude-haiku-5-5", "provider": DSDK}}
        for p in (mock.patch.object(command, "_load_cfg", lambda: self.cfg),
                  mock.patch.object(command, "inventory_rows", lambda cfg: list(ROWS))):
            p.start()
        self.addCleanup(mock.patch.stopall)

    def h(self, raw, sid):
        return command.handle(raw, session_id=sid, session_key="k1", source="cli", platform="cli")

    def test_off_after_rotation_reaches_the_tools_key(self):
        # The tool keys on conversation_id = lineage root "s1" (prompt_cache_scope.conversation_id).
        self.h("off", sid="s2")
        self.assertIs(self.state.get("s1").get("enabled"), False)

    def test_choice_before_rotation_is_seen_after(self):
        self.h("opus", sid="s1")
        self.assertIn("claude-opus-5-5 (" + DSDK + ") [session]", self.h("status", sid="s2"))


if __name__ == "__main__":
    unittest.main()
