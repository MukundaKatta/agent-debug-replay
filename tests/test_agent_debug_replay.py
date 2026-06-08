"""Tests for the cursor-based DebugReplay API (standard library unittest)."""
import json
import os
import sys
import tempfile
import unittest

# src-layout: make the package importable when running straight from a
# checkout (e.g. ``python3 -m unittest discover -s tests``) without an install.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_debug_replay import DebugReplay, ReplayFilter, ReplayStep, StepKind

SAMPLE_RECORDS = [
    {"kind": "message", "content": "Hello"},
    {"kind": "tool_call", "tool_name": "search", "content": "query"},
    {"kind": "tool_result", "tool_name": "search", "output": "results"},
    {"kind": "llm_response", "content": "Done"},
    {"kind": "error", "content": "oops"},
]


def make_replay() -> DebugReplay:
    return DebugReplay.from_dicts(SAMPLE_RECORDS)


class ConstructionTests(unittest.TestCase):
    def test_from_dicts_count(self) -> None:
        self.assertEqual(make_replay().total_steps, 5)

    def test_from_string(self) -> None:
        lines = "\n".join(json.dumps(d) for d in SAMPLE_RECORDS)
        r = DebugReplay.from_string(lines)
        self.assertEqual(r.total_steps, 5)

    def test_from_jsonl_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(json.dumps(rec) for rec in SAMPLE_RECORDS))
            r = DebugReplay.from_jsonl(path)
            self.assertEqual(r.total_steps, 5)

    def test_from_string_skips_blank_lines(self) -> None:
        text = '{"kind":"message"}\n\n{"kind":"error"}'
        r = DebugReplay.from_string(text)
        self.assertEqual(r.total_steps, 2)

    def test_unknown_kind_defaults_to_custom(self) -> None:
        r = DebugReplay.from_dicts([{"foo": "bar"}])
        self.assertEqual(r.current.kind, StepKind.CUSTOM.value)


class NavigationTests(unittest.TestCase):
    def test_step_advances_cursor(self) -> None:
        r = make_replay()
        s = r.step()
        self.assertIsNotNone(s)
        self.assertEqual(s.kind, "message")
        self.assertEqual(r.cursor, 1)

    def test_step_returns_none_at_end(self) -> None:
        r = make_replay()
        for _ in range(5):
            r.step()
        self.assertIsNone(r.step())
        self.assertTrue(r.at_end)

    def test_step_n(self) -> None:
        r = make_replay()
        steps = r.step_n(3)
        self.assertEqual(len(steps), 3)
        self.assertEqual(r.cursor, 3)

    def test_step_n_stops_at_end(self) -> None:
        r = make_replay()
        steps = r.step_n(100)
        self.assertEqual(len(steps), 5)
        self.assertTrue(r.at_end)

    def test_reset(self) -> None:
        r = make_replay()
        r.step_n(3)
        r.reset()
        self.assertEqual(r.cursor, 0)

    def test_seek(self) -> None:
        r = make_replay()
        r.seek(2)
        self.assertEqual(r.cursor, 2)
        self.assertEqual(r.current.kind, "tool_result")

    def test_seek_to_end_is_allowed(self) -> None:
        r = make_replay()
        r.seek(5)
        self.assertTrue(r.at_end)
        self.assertIsNone(r.current)

    def test_seek_out_of_range(self) -> None:
        r = make_replay()
        with self.assertRaises(IndexError):
            r.seek(100)
        with self.assertRaises(IndexError):
            r.seek(-1)

    def test_current_at_start(self) -> None:
        self.assertEqual(make_replay().current.kind, "message")


class QueryTests(unittest.TestCase):
    def test_steps_by_kind(self) -> None:
        tool_calls = make_replay().steps_by_kind("tool_call")
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].tool_name, "search")

    def test_tool_calls_helper(self) -> None:
        self.assertEqual(len(make_replay().tool_calls()), 1)

    def test_errors_helper(self) -> None:
        self.assertEqual(len(make_replay().errors()), 1)

    def test_kind_counts(self) -> None:
        counts = make_replay().kind_counts()
        self.assertEqual(counts["message"], 1)
        self.assertEqual(counts["tool_call"], 1)
        self.assertEqual(counts["error"], 1)

    def test_summary(self) -> None:
        s = make_replay().summary()
        self.assertEqual(s["total_steps"], 5)
        self.assertEqual(s["tool_calls"], 1)
        self.assertEqual(s["errors"], 1)

    def test_all_steps_returns_copy(self) -> None:
        r = make_replay()
        steps = r.all_steps()
        steps.clear()
        self.assertEqual(r.total_steps, 5)

    def test_len(self) -> None:
        self.assertEqual(len(make_replay()), 5)

    def test_query_helpers_do_not_move_cursor(self) -> None:
        r = make_replay()
        r.steps_by_kind("error")
        r.summary()
        r.kind_counts()
        self.assertEqual(r.cursor, 0)


class FilterTests(unittest.TestCase):
    def test_filter_only_kinds(self) -> None:
        f = ReplayFilter().only_kinds("tool_call", "tool_result")
        result = make_replay().filter(f)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(s.kind in ("tool_call", "tool_result") for s in result))

    def test_filter_exclude_kinds(self) -> None:
        f = ReplayFilter().exclude_kinds("error")
        result = make_replay().filter(f)
        self.assertTrue(all(s.kind != "error" for s in result))

    def test_filter_only_tools(self) -> None:
        f = ReplayFilter().only_tools("search")
        result = make_replay().filter(f)
        # tool_call + tool_result both carry tool_name=search
        self.assertEqual(len(result), 2)

    def test_filter_custom_predicate(self) -> None:
        f = ReplayFilter().add(lambda s: s.content == "Done")
        result = make_replay().filter(f)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "llm_response")

    def test_filter_chaining_is_conjunctive(self) -> None:
        f = ReplayFilter().only_kinds("tool_call", "tool_result").only_tools("search")
        f.add(lambda s: s.kind == "tool_call")
        result = make_replay().filter(f)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "tool_call")

    def test_iterate(self) -> None:
        self.assertEqual(len(list(make_replay().iterate())), 5)

    def test_iterate_with_filter(self) -> None:
        f = ReplayFilter().only_kinds("message")
        self.assertEqual(len(list(make_replay().iterate(f))), 1)


class ReplayStepTests(unittest.TestCase):
    def test_tool_name_from_tool_key(self) -> None:
        s = ReplayStep(index=0, kind="tool_call", data={"tool": "calc"}, raw="{}")
        self.assertEqual(s.tool_name, "calc")

    def test_properties(self) -> None:
        s = ReplayStep(
            index=0,
            kind="tool_call",
            data={"kind": "tool_call", "tool_name": "calc"},
            raw="{}",
        )
        self.assertEqual(s.tool_name, "calc")
        self.assertIsNone(s.timestamp)

    def test_content_falls_back_across_keys(self) -> None:
        self.assertEqual(
            ReplayStep(index=0, kind="m", data={"message": "hi"}, raw="{}").content, "hi"
        )
        self.assertEqual(
            ReplayStep(index=0, kind="m", data={"output": "out"}, raw="{}").content, "out"
        )


class StepKindTests(unittest.TestCase):
    def test_str_enum_equality(self) -> None:
        # str-Enum members compare equal to their value
        self.assertEqual(StepKind.ERROR, "error")
        self.assertEqual(StepKind.TOOL_CALL.value, "tool_call")


if __name__ == "__main__":
    unittest.main()
