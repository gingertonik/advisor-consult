import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

pkg = load()
from advisor_consult import transcript  # noqa: E402
from advisor_consult.transcript import (  # noqa: E402
    CACHE, TranscriptCache, estimate_tokens, load_from_store, on_pre_api_request, register, serialize)


def user(text):
    return {"role": "user", "content": text}


def assistant_text(text, reasoning=None):
    msg = {"role": "assistant", "content": text}
    if reasoning is not None:
        msg["reasoning"] = reasoning
        msg["reasoning_content"] = reasoning
    return msg


_ids = iter(range(10**6))


def assistant_call(name, args):
    call_id = f"call_{next(_ids)}"
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def tool_result(name, content, call_id=None):
    msg = {"role": "tool", "content": content, "tool_call_id": call_id or f"call_{next(_ids)}"}
    if name is not None:
        msg["name"] = name
    return msg


class SerializeTests(unittest.TestCase):
    def test_tool_calls_and_results_are_labeled(self):
        text, _ = serialize("SYS", [user("fix it"), assistant_call("terminal", {"command": "ls"}),
                                    tool_result("terminal", "a.py")], 150000)
        self.assertIn("[tool call terminal]", text)
        self.assertIn("[tool result terminal]", text)
        self.assertIn("a.py", text)
        self.assertIn('{"command": "ls"}', text)
        self.assertIn("[user]", text)
        self.assertIn("fix it", text)
        self.assertIn("SYS", text)

    def test_tool_result_name_from_call_id_when_missing(self):
        call = assistant_call("read_file", {"path": "x"})
        cid = call["tool_calls"][0]["id"]
        text, _ = serialize("", [user("go"), call, tool_result(None, "body", call_id=cid)], 150000)
        self.assertIn("[tool result read_file]", text)

    def test_tool_name_key_from_store_rows(self):
        msg = {"role": "tool", "content": "out", "tool_call_id": "zz", "tool_name": "web_search"}
        text, _ = serialize("", [user("q"), msg], 150000)
        self.assertIn("[tool result web_search]", text)

    def test_reasoning_is_excluded(self):
        text, _ = serialize("", [assistant_text("ok", reasoning="secret plan")], 150000)
        self.assertNotIn("secret plan", text)
        self.assertIn("[assistant]", text)
        self.assertIn("ok", text)

    def test_thinking_blocks_in_content_parts_are_excluded(self):
        msg = {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hidden thought"},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "visible answer"}]}
        text, _ = serialize("", [user("hi"), msg], 150000)
        self.assertNotIn("hidden thought", text)
        self.assertNotIn("opaque", text)
        self.assertIn("visible answer", text)

    def test_system_messages_in_history_are_not_duplicated(self):
        text, _ = serialize("SYSTEM-X", [{"role": "system", "content": "SYSTEM-X"}, user("hi")], 150000)
        self.assertEqual(text.count("SYSTEM-X"), 1)

    def test_system_prompt_from_history_when_argument_empty(self):
        text, _ = serialize("", [{"role": "system", "content": "FROM-HISTORY"}, user("hi")], 150000)
        self.assertIn("FROM-HISTORY", text)

    def test_system_prompt_capped_at_20000_chars(self):
        text, _ = serialize("S" * 50000, [user("hi")], 150000)
        self.assertLessEqual(text.count("S"), 20000)
        self.assertGreaterEqual(text.count("S"), 19000)

    def test_token_estimate_is_ceil_chars_over_4(self):
        text, tokens = serialize("abc", [user("hello")], 150000)
        self.assertEqual(tokens, -(-len(text) // 4))
        self.assertEqual(estimate_tokens("abcde"), 2)
        self.assertEqual(estimate_tokens(""), 0)

    def test_over_budget_keeps_first_user_and_tail(self):
        msgs = [user("GOAL")] + [tool_result("t", "x" * 50000) for _ in range(20)] + [user("LATEST")]
        text, tokens = serialize("", msgs, 20000)
        self.assertIn("GOAL", text)
        self.assertIn("LATEST", text)
        self.assertLessEqual(tokens, 20000)
        self.assertTrue("messages omitted" in text or "[clipped" in text)

    def test_clipping_happens_before_dropping(self):
        msgs = [user("GOAL")] + [tool_result("t", "y" * 10000) for _ in range(5)] + [user("LATEST")]
        text, tokens = serialize("", msgs, 4000)  # 50000 chars full; clipped fits in 16000 chars
        self.assertNotIn("messages omitted", text)
        self.assertIn("[clipped", text)
        self.assertEqual(text.count("[tool result t]"), 5)
        self.assertLessEqual(tokens, 4000)

    def test_newest_tool_result_kept_whole_when_room(self):
        msgs = [user("GOAL")] + [tool_result("t", "z" * 10000) for _ in range(5)] + [tool_result("t", "NEW" * 1000)]
        text, _ = serialize("", msgs, 5000)
        self.assertIn("NEW" * 1000, text)

    def test_dropping_reports_count(self):
        msgs = [user("GOAL")] + [assistant_text("m%d " % i + "w" * 3000) for i in range(30)] + [user("LATEST")]
        text, tokens = serialize("", msgs, 5000)
        self.assertRegex(text, r"\[\d+ messages omitted\]")
        self.assertIn("GOAL", text)
        self.assertIn("LATEST", text)
        self.assertIn("m29 ", text)  # newest middle message survives
        self.assertNotIn("m0 ", text)  # oldest middle message dropped first
        self.assertLessEqual(tokens, 5000)

    def test_tiny_budget_still_within_budget(self):
        msgs = [user("G" * 100000), assistant_text("A" * 100000), user("L" * 100000)]
        text, tokens = serialize("S" * 30000, msgs, 1000)
        self.assertLessEqual(tokens, 1000)
        self.assertLessEqual(estimate_tokens(text), 1000)

    def test_bad_messages_are_tolerated(self):
        text, _ = serialize(None, [None, "junk", {"role": "user", "content": None}, user("ok"),
                                   {"role": "assistant", "tool_calls": [{"function": None}]}], 150000)
        self.assertIn("ok", text)


class CacheTests(unittest.TestCase):
    def test_cache_keeps_latest_per_session(self):
        c = TranscriptCache()
        c.record("s", "A", [user("1")])
        c.record("s", "A", [user("1"), user("2")])
        self.assertEqual(len(c.get("s")[1]), 2)

    def test_cache_missing_returns_none(self):
        self.assertIsNone(TranscriptCache().get("nope"))

    def test_cache_is_lru_bounded_to_64(self):
        c = TranscriptCache()
        for i in range(64):
            c.record(f"s{i}", "", [user(str(i))])
        c.get("s0")  # touch: s0 becomes most recent
        c.record("s64", "", [user("64")])
        self.assertIsNotNone(c.get("s0"))
        self.assertIsNone(c.get("s1"))
        self.assertIsNotNone(c.get("s64"))
        self.assertEqual(len(c), 64)

    def test_record_copies_the_list(self):
        c = TranscriptCache()
        msgs = [user("1")]
        c.record("s", "", msgs)
        msgs.append(user("2"))
        self.assertEqual(len(c.get("s")[1]), 1)


class HookTests(unittest.TestCase):
    def test_hook_never_raises(self):
        on_pre_api_request(session_id=None, conversation_history="garbage")
        on_pre_api_request()
        on_pre_api_request(session_id="x", conversation_history=None, system_prompt=object())

    def test_hook_records_into_module_cache(self):
        on_pre_api_request(session_id="hook-s", system_prompt="SP", conversation_history=[user("hi")],
                           model="ignored", turn_id="t")
        self.assertEqual(CACHE.get("hook-s"), ("SP", [user("hi")]))

    def test_register_wires_hook(self):
        calls = []

        class Ctx:
            def register_hook(self, name, fn):
                calls.append((name, fn))

        self.assertIsNone(register(Ctx()))
        self.assertEqual(calls, [("pre_api_request", on_pre_api_request),
                                 ("post_api_request", transcript.on_post_api_request)])

    def test_post_hook_appends_the_asking_assistant_message(self):
        # I2: the response holding the consult call is not in pre_api_request's history; post_api_request
        # (agent/turn_response_intake.py:80-110: session_id, assistant_message) adds it.
        from types import SimpleNamespace as NS
        on_pre_api_request(session_id="i2-s", system_prompt="SP", conversation_history=[user("do the thing")])
        call = NS(id="call_c1", type="function",
                  function=NS(name="consult_advisor", arguments='{"question": "is PLAN-X sound?"}'))
        msg = NS(role="assistant", content="PLAN-X: rewrite the cache layer", tool_calls=[call],
                 reasoning="HIDDEN-REASONING", reasoning_content="HIDDEN-REASONING")
        transcript.on_post_api_request(session_id="i2-s", assistant_message=msg, model="m")
        cached = CACHE.get("i2-s")
        self.assertEqual(len(cached[1]), 2)
        text, _ = serialize(*cached, 150000)
        self.assertIn("PLAN-X: rewrite the cache layer", text)
        self.assertIn("[tool call consult_advisor]", text)
        self.assertNotIn("HIDDEN-REASONING", text)
        # The next request replaces the list, so the message is never duplicated.
        on_pre_api_request(session_id="i2-s", system_prompt="SP",
                           conversation_history=[user("do the thing"), {"role": "assistant", "content": "PLAN-X"}])
        self.assertEqual(len(CACHE.get("i2-s")[1]), 2)

    def test_post_hook_accepts_dict_message_and_never_raises(self):
        on_pre_api_request(session_id="i2-d", system_prompt="", conversation_history=[user("q")])
        transcript.on_post_api_request(session_id="i2-d", assistant_message={"role": "assistant", "content": "DICT-PLAN"})
        self.assertIn("DICT-PLAN", serialize(*CACHE.get("i2-d"), 150000)[0])
        transcript.on_post_api_request()
        transcript.on_post_api_request(session_id="i2-none", assistant_message=object())
        transcript.on_post_api_request(session_id=None, assistant_message=None)
        self.assertIsNone(CACHE.get("i2-none"))  # no pre_api_request for it: nothing invented


class StoreFallbackTests(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="advisor-t2-")
        self.old = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self.home
        import hermes_state
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            db = hermes_state.SessionDB()
        try:
            db.create_session("r1", "cli", system_prompt="STORED-SYS")
            db.append_message("r1", "user", "first")
            db.append_message("r1", "assistant", "second", reasoning="private")
        finally:
            db.close()

    def tearDown(self):
        if self.old is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self.old
        shutil.rmtree(self.home, ignore_errors=True)

    def test_store_fallback_used_when_cache_empty(self):
        self.assertIsNone(CACHE.get("r1"))
        loaded = load_from_store("r1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded[1][-1]["content"], "second")
        self.assertEqual(loaded[0], "STORED-SYS")
        self.assertFalse(any(k.startswith("_") for m in loaded[1] for k in m))
        text, _ = serialize(*loaded, 150000)
        self.assertIn("first", text)
        self.assertNotIn("private", text)

    def test_store_unknown_session_returns_none(self):
        self.assertIsNone(load_from_store("does-not-exist"))
        self.assertIsNone(load_from_store(""))


if __name__ == "__main__":
    unittest.main()
