import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

pkg = load()

# transcript.py is built by a parallel task; stub it so these tests never depend on it.
_stub = types.ModuleType("advisor_consult.transcript")


class _StubCache:
    def __init__(self):
        self.data = {}

    def get(self, session_id):
        return self.data.get(session_id)


_stub.CACHE = _StubCache()
_stub.store = {}
_stub.load_from_store = lambda session_id: _stub.store.get(session_id)
_stub.serialize_estimate = None


def _serialize(system_prompt, messages, budget_tokens):
    text = (system_prompt or "") + "\n" + "\n".join(str(m.get("content", "")) for m in messages)
    est = _stub.serialize_estimate if _stub.serialize_estimate is not None else -(-len(text) // 4)
    return text, est


_stub.serialize = _serialize
# consult.py imports .transcript lazily, so the stub is installed per test in setUp (never at
# module level, where it would leak into test_transcript during discovery).
from advisor_consult.consult import ConsultResult, allowed_models, log_consult, run_consult  # noqa: E402
from advisor_consult.prompts import ADVISOR_SYSTEM  # noqa: E402
from advisor_consult.selection import AdvisorChoice, SessionState  # noqa: E402
from advisor_consult.settings import DEFAULTS  # noqa: E402

DSDK = "claude-subscription-directsdk-experimental"
SECRET = "SECRET-TRANSCRIPT-MARKER-42"


class FakeStore:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class FakeLlm:
    def __init__(self):
        self.calls = []
        self._provider, self._model = DSDK, "claude-fable-5-2"
        self._exc = None
        self.text = "Looks fine. Biggest risk: the migration."

    def answer(self, provider, model):
        self._provider, self._model = provider, model

    def raise_(self, exc):
        self._exc = exc

    def complete(self, messages, **kw):
        self.calls.append((messages, kw))
        if self._exc is not None:
            raise self._exc
        from agent.plugin_llm import PluginLlmCompleteResult, PluginLlmUsage
        return PluginLlmCompleteResult(text=self.text, provider=self._provider, model=self._model,
                                       agent_id="a", usage=PluginLlmUsage(input_tokens=1234, output_tokens=56))


class ConsultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = {"auxiliary": {"advisor": dict(DEFAULTS)}}
        p1 = mock.patch("hermes_cli.config.load_config_readonly", side_effect=lambda: self.cfg)
        p2 = mock.patch("hermes_constants.get_hermes_home", return_value=Path(self.tmp.name))
        p3 = mock.patch.dict(sys.modules, {"advisor_consult.transcript": _stub})
        p1.start(); p2.start(); p3.start()
        self.addCleanup(mock.patch.stopall)
        _stub.CACHE.data.clear()
        _stub.store.clear()
        _stub.serialize_estimate = None
        _stub.CACHE.data["s"] = ("sys prompt", [{"role": "user", "content": f"fix the bug {SECRET}"}])
        self.fake = FakeLlm()
        self.ctx = types.SimpleNamespace(llm=self.fake, state=FakeStore())
        self.state = SessionState(self.ctx.state)

    def run_(self, question=None):
        return run_consult(self.ctx, session_id="s", conv_id="c", question=question, entry="tool")

    def log_lines(self):
        path = Path(self.tmp.name) / "advisor-consult" / "consults.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    # --- spec tests ---
    def test_success_names_answering_model(self):
        r = self.run_()
        self.assertTrue(r.ok, r.error)
        self.assertTrue(r.text.startswith("Advisor (claude-fable-5-2):"), r.text)
        self.assertIn("Biggest risk", r.text)
        self.assertFalse(r.fell_back)
        self.assertNotIn("fallback", r.text)

    def test_fallback_is_labeled(self):
        self.fake.answer(DSDK, "claude-opus-5-5")
        r = self.run_()
        self.assertTrue(r.ok, r.error)
        self.assertTrue(r.fell_back)
        self.assertTrue(r.text.startswith("Advisor (claude-opus-5-5):"))
        self.assertIn("(fallback from claude-fable-5-2)", r.text)

    def test_main_model_answer_is_rejected(self):
        self.fake.answer(provider="strata", model="qwen4")
        r = self.run_()
        self.assertFalse(r.ok)
        self.assertIn("not an advisor route", r.error)
        self.assertEqual(
            r.error, "advisor route unavailable; Hermes answered with qwen4, which is not an advisor route")
        self.assertNotIn("Biggest risk", r.text)

    def test_consult_cap_refuses_13th(self):
        for _ in range(12):
            self.assertTrue(self.run_().ok)
        n = len(self.fake.calls)
        r = self.run_()
        self.assertFalse(r.ok)
        self.assertIn("12", r.error)
        self.assertEqual(len(self.fake.calls), n)

    def test_token_ceiling_refuses(self):
        self.state.set_field("c", "input_tokens", 1_499_000)
        _stub.serialize_estimate = 5000
        r = self.run_()
        self.assertFalse(r.ok)
        self.assertIn("token", r.error)
        self.assertEqual(self.fake.calls, [])

    def test_disabled_refuses_without_call(self):
        self.state.set_enabled("c", False)
        r = self.run_()
        self.assertFalse(r.ok)
        self.assertEqual(r.error, "the user has turned the advisor off for this session")
        self.assertEqual(self.fake.calls, [])

    def test_unconfigured_provider_error_names_route(self):
        self.fake.raise_(RuntimeError("provider 'gone' not configured"))
        r = self.run_()
        self.assertFalse(r.ok)
        self.assertIn("gone", r.error)
        self.assertIn("claude-fable-5-2", r.error)

    def test_log_line_has_no_transcript(self):
        self.run_(question="should I refactor?")
        path = Path(self.tmp.name) / "advisor-consult" / "consults.jsonl"
        raw = path.read_text()
        self.assertNotIn(SECRET, raw)
        self.assertNotIn("should I refactor", raw)
        self.assertNotIn("Biggest risk", raw)
        line = self.log_lines()[-1]
        self.assertEqual(line["model"], "claude-fable-5-2")
        self.assertIn("latency_s", line)
        self.assertEqual(line["conversation"], "c")
        self.assertEqual(line["entry"], "tool")

    # --- extra coverage ---
    def test_call_shape_default_route(self):
        self.run_()
        messages, kw = self.fake.calls[0]
        self.assertEqual(messages[0], {"role": "system", "content": ADVISOR_SYSTEM})
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn(SECRET, messages[1]["content"])
        self.assertIn("Review the work so far and advise on the next step.", messages[1]["content"])
        self.assertEqual(kw["task"], "advisor")
        self.assertEqual(kw["max_tokens"], 8000)
        self.assertEqual(kw["timeout"], 300)
        self.assertEqual(kw["purpose"], "advisor consult")
        self.assertNotIn("provider", kw)
        self.assertNotIn("model", kw)

    def test_question_is_included(self):
        self.run_(question="is the cache key right?")
        self.assertIn("is the cache key right?", self.fake.calls[0][0][1]["content"])

    def test_session_choice_passes_override(self):
        self.state.set_choice("c", AdvisorChoice("strata", "qwen4", "high"))
        self.fake.answer("strata", "qwen4")
        r = self.run_()
        self.assertTrue(r.ok, r.error)
        kw = self.fake.calls[0][1]
        self.assertEqual((kw["provider"], kw["model"]), ("strata", "qwen4"))
        self.assertNotIn("reasoning", kw)

    def test_session_choice_equal_to_default_passes_no_override(self):
        self.state.set_choice("c", AdvisorChoice(DSDK, "claude-fable-5-2", ""))
        self.run_()
        self.assertNotIn("model", self.fake.calls[0][1])

    def test_1m_suffix_is_stripped_for_provenance(self):
        self.fake.answer(DSDK, "claude-fable-5-2[1m]")
        r = self.run_()
        self.assertTrue(r.ok, r.error)
        self.assertFalse(r.fell_back)

    def test_usage_and_last_recorded_on_success(self):
        self.run_()
        st = self.state.get("c")
        self.assertEqual(st["consults"], 1)
        self.assertEqual(st["input_tokens"], 1234)
        self.assertEqual(st["last"]["model"], "claude-fable-5-2")
        self.assertEqual(st["last"]["provider"], DSDK)
        self.assertIs(st["last"]["fell_back"], False)
        self.assertIn("latency_s", st["last"])

    def test_failure_records_no_usage_but_logs(self):
        self.fake.raise_(RuntimeError("boom"))
        self.run_()
        self.assertNotIn("consults", self.state.get("c"))
        line = self.log_lines()[-1]
        self.assertFalse(line["ok"])
        self.assertIn("boom", line["error"])

    def test_refusals_are_logged(self):
        self.state.set_enabled("c", False)
        self.run_()
        self.assertEqual(self.log_lines()[-1]["error"], "the user has turned the advisor off for this session")

    def test_empty_transcript_falls_back_to_store_then_refuses(self):
        _stub.CACHE.data.clear()
        _stub.store["s"] = ("sys", [{"role": "user", "content": "from store"}])
        r = self.run_()
        self.assertTrue(r.ok, r.error)
        self.assertIn("from store", self.fake.calls[0][0][1]["content"])
        _stub.store.clear()
        n = len(self.fake.calls)
        r = self.run_()
        self.assertFalse(r.ok)
        self.assertIn("transcript", r.error)
        self.assertEqual(len(self.fake.calls), n)

    def test_empty_advice_is_an_error(self):
        self.fake.text = "   "
        r = self.run_()
        self.assertFalse(r.ok)

    def test_allowed_models(self):
        got = allowed_models(self.cfg, AdvisorChoice("strata", "qwen4"))
        self.assertEqual(got, {("strata", "qwen4"), (DSDK, "claude-opus-5-5")})

    def test_allowed_models_tolerates_bad_chain(self):
        cfg = {"auxiliary": {"advisor": {"fallback_chain": ["x", {"model": "m"}, None]}}}
        self.assertEqual(allowed_models(cfg, AdvisorChoice("p", "q[1m]")), {("p", "q")})

    def test_log_consult_direct(self):
        res = ConsultResult(ok=True, text="Advisor (m): x", model="m", provider="p", fell_back=False,
                            input_tokens=1, output_tokens=2, latency_s=0.5)
        log_consult(res, "conv", "tool")
        line = self.log_lines()[-1]
        self.assertEqual((line["model"], line["provider"], line["conversation"]), ("m", "p", "conv"))
        self.assertNotIn("text", line)

    def test_prompt_style(self):
        self.assertNotIn("\u2014", ADVISOR_SYSTEM)
        self.assertNotIn("!", ADVISOR_SYSTEM)
        for needle in ("cannot", "risk", "unverified"):
            self.assertIn(needle, ADVISOR_SYSTEM.lower())


if __name__ == "__main__":
    unittest.main()
