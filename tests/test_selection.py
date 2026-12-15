import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

pkg = load()
from advisor_consult.selection import (  # noqa: E402
    AdvisorChoice, SessionState, conversation_key, effective_choice, parse_set_args)
from advisor_consult.settings import DEFAULTS, Limits, load_limits  # noqa: E402

DSDK = "claude-subscription-directsdk-experimental"


class FakeStore:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class SelectionTests(unittest.TestCase):
    def test_alias_resolves_to_directsdk(self):
        choice, persist = parse_set_args("opus")
        self.assertEqual(choice, AdvisorChoice(DSDK, "claude-opus-5-5", ""))
        self.assertIs(persist, False)

    def test_all_aliases(self):
        for alias, model in (("fable", "claude-fable-5-2"), ("sonnet", "claude-sonnet-5-5"),
                             ("haiku", "claude-haiku-5-5")):
            self.assertEqual(parse_set_args(alias)[0].model, model)

    def test_picker_string_round_trips(self):
        choice, persist = parse_set_args("qwen4 --provider strata --reasoning high --global")
        self.assertEqual(choice, AdvisorChoice("strata", "qwen4", "high"))
        self.assertIs(persist, True)

    def test_picker_session_flag(self):
        choice, persist = parse_set_args("claude-opus-5-5 --provider p --tui-session")
        self.assertEqual(choice, AdvisorChoice("p", "claude-opus-5-5", ""))
        self.assertIs(persist, False)

    def test_session_flag_explicit(self):
        self.assertIs(parse_set_args("opus --session")[1], False)

    def test_full_model_without_provider_uses_directsdk_for_claude_ids(self):
        self.assertEqual(parse_set_args("claude-opus-5-5")[0].provider, DSDK)

    def test_unknown_model_without_provider_raises(self):
        with self.assertRaises(ValueError):
            parse_set_args("qwen4")

    def test_unknown_flag_raises_usage(self):
        with self.assertRaises(ValueError):
            parse_set_args("opus --bogus")

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            parse_set_args("   ")

    def test_session_choice_beats_default(self):
        cfg = {"auxiliary": {"advisor": {"provider": "p", "model": "m", "reasoning_effort": ""}}}
        session = {"choice": {"provider": "q", "model": "n", "reasoning": "low"}}
        self.assertEqual(effective_choice(cfg, session), AdvisorChoice("q", "n", "low"))
        self.assertEqual(effective_choice(cfg, {}).model, "m")

    def test_default_when_config_missing(self):
        self.assertEqual(effective_choice({}, {}), AdvisorChoice(DSDK, "claude-fable-5-2", ""))

    def test_limits_defaults(self):
        self.assertEqual(load_limits({}), Limits(150000, 12, 1500000, 8000))

    def test_limits_override(self):
        cfg = {"auxiliary": {"advisor": {"max_consults_per_session": 3}}}
        self.assertEqual(load_limits(cfg).max_consults_per_session, 3)

    def test_defaults_block(self):
        self.assertEqual(DEFAULTS["model"], "claude-fable-5-2")
        self.assertEqual(DEFAULTS["fallback_chain"], [{"provider": DSDK, "model": "claude-opus-5-5"}])
        self.assertEqual(DEFAULTS["timeout"], 300)

    def test_conversation_key_falls_back_to_session_id(self):
        with tempfile.TemporaryDirectory() as home:
            old = os.environ.get("HERMES_HOME")
            os.environ["HERMES_HOME"] = home
            try:
                self.assertEqual(conversation_key("no-such-session"), "no-such-session")
            finally:
                if old is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old

    def test_session_state_round_trip(self):
        st = SessionState(FakeStore())
        self.assertEqual(st.get("c1"), {})
        st.set_choice("c1", AdvisorChoice("p", "m", "high"))
        st.set_enabled("c1", False)
        st.add_usage("c1", 1000)
        st.add_usage("c1", 500)
        got = st.get("c1")
        self.assertEqual(got["choice"], {"provider": "p", "model": "m", "reasoning": "high"})
        self.assertIs(got["enabled"], False)
        self.assertEqual(got["consults"], 2)
        self.assertEqual(got["input_tokens"], 1500)
        st.set_choice("c1", None)
        self.assertNotIn("choice", st.get("c1"))


if __name__ == "__main__":
    unittest.main()
