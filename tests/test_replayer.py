"""Tests for the immutable edit-and-diff Replayer API (stdlib unittest)."""
import os
import sys
import tempfile
import unittest

# src-layout: make the package importable when running straight from a
# checkout (e.g. ``python3 -m unittest discover -s tests``) without an install.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_debug_replay import DiffResult, Replayer, Step, StepEdit, Summary


def sample_steps() -> list[Step]:
    return [
        Step.from_dict(
            {
                "name": "llm_call",
                "started_at": "2024-01-01T00:00:00Z",
                "duration_ms": 120.0,
                "run_id": "run-1",
                "cost_usd": 0.002,
                "model": "test-model",
                "tokens_in": 100,
            }
        ),
        Step.from_dict(
            {
                "name": "tool",
                "duration_ms": 30.0,
                "run_id": "run-1",
                "tool_name": "search",
                "tool_args": {"q": "hello"},
            }
        ),
        Step.from_dict(
            {
                "name": "llm_call",
                "duration_ms": 90.0,
                "run_id": "run-1",
                "cost_usd": 0.001,
            }
        ),
    ]


def sample_replayer() -> Replayer:
    return Replayer.from_steps(sample_steps())


class StepTests(unittest.TestCase):
    def test_attribute_access_for_attrs(self) -> None:
        s = sample_steps()[0]
        self.assertEqual(s.model, "test-model")
        self.assertEqual(s.tokens_in, 100)

    def test_attribute_access_missing_raises(self) -> None:
        s = sample_steps()[0]
        with self.assertRaises(AttributeError):
            _ = s.does_not_exist

    def test_get_across_spine_attrs_meta(self) -> None:
        s = sample_steps()[0]
        self.assertEqual(s.get("name"), "llm_call")          # spine
        self.assertEqual(s.get("cost_usd"), 0.002)           # attrs
        self.assertIsNone(s.get("missing"))
        self.assertEqual(s.get("missing", 42), 42)

    def test_meta_not_aliased_by_get(self) -> None:
        s = Step.from_dict({"name": "n", "meta": {"foo": "bar"}})
        # get() reaches meta only as a whole, not by individual key
        self.assertIsNone(s.get("foo"))
        self.assertEqual(s.meta, {"foo": "bar"})

    def test_replace_returns_new_step(self) -> None:
        s = sample_steps()[0]
        s2 = s.replace(name="renamed", cost_usd=9.9)
        self.assertEqual(s.name, "llm_call")          # original untouched
        self.assertEqual(s2.name, "renamed")          # spine change
        self.assertEqual(s2.get("cost_usd"), 9.9)     # attr change
        self.assertEqual(s2.model, "test-model")      # carried over

    def test_replace_meta(self) -> None:
        s = sample_steps()[0]
        s2 = s.replace(meta={"_stale": True})
        self.assertEqual(s2.meta, {"_stale": True})
        self.assertEqual(s.meta, {})

    def test_to_dict_round_trip(self) -> None:
        s = sample_steps()[1]
        d = s.to_dict()
        self.assertEqual(d["name"], "tool")
        self.assertEqual(d["tool_name"], "search")
        s2 = Step.from_dict(d)
        self.assertEqual(s2.to_dict(), d)

    def test_to_dict_omits_empty_meta(self) -> None:
        self.assertNotIn("meta", Step.from_dict({"name": "n"}).to_dict())

    def test_from_dict_non_dict_meta_ignored(self) -> None:
        s = Step.from_dict({"name": "n", "meta": "not a dict"})
        self.assertEqual(s.meta, {})


class ReplayerConstructionTests(unittest.TestCase):
    def test_len_and_indexing(self) -> None:
        r = sample_replayer()
        self.assertEqual(len(r), 3)
        self.assertEqual(r.step(0).name, "llm_call")

    def test_steps_returns_copy(self) -> None:
        r = sample_replayer()
        steps = r.steps
        steps.clear()
        self.assertEqual(len(r), 3)

    def test_from_steps_copies_input(self) -> None:
        steps = sample_steps()
        r = Replayer.from_steps(steps)
        steps.clear()
        self.assertEqual(len(r), 3)

    def test_iteration(self) -> None:
        names = [s.name for s in sample_replayer()]
        self.assertEqual(names, ["llm_call", "tool", "llm_call"])

    def test_from_log_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            Replayer.from_log("/no/such/file.jsonl")


class LogIOTests(unittest.TestCase):
    def test_export_then_from_log_round_trips(self) -> None:
        r = sample_replayer()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.jsonl")
            r.export(path)
            r2 = Replayer.from_log(path)
            self.assertEqual(len(r2), 3)
            self.assertTrue(r.diff(r2).is_empty)

    def test_export_creates_parent_dirs(self) -> None:
        r = sample_replayer()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "nested", "deep", "out.jsonl")
            r.export(path)
            self.assertTrue(os.path.exists(path))

    def test_from_log_skips_blank_corrupt_and_non_object_lines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "messy.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"name":"ok"}\n')
                f.write("\n")
                f.write("not valid json\n")
                f.write("[1, 2, 3]\n")  # valid JSON but not an object
                f.write('{"name":"ok2"}\n')
            r = Replayer.from_log(path)
            self.assertEqual([s.name for s in r], ["ok", "ok2"])

    def test_empty_file_gives_empty_replayer(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "empty.jsonl")
            open(path, "w").close()
            self.assertEqual(len(Replayer.from_log(path)), 0)


class EditTests(unittest.TestCase):
    def test_edit_step_is_immutable_and_marks_downstream_stale(self) -> None:
        r = sample_replayer()
        r2 = r.edit_step(0, cost_usd=0.5)
        # edited value applied on the new replayer
        self.assertEqual(r2.step(0).get("cost_usd"), 0.5)
        # downstream steps marked stale on the new replayer only
        self.assertTrue(r2.step(1).meta.get("_stale"))
        self.assertTrue(r2.step(2).meta.get("_stale"))
        # original is untouched
        self.assertEqual(r.step(0).get("cost_usd"), 0.002)
        self.assertIsNone(r.step(1).meta.get("_stale"))

    def test_edit_last_step_has_no_downstream(self) -> None:
        r = sample_replayer()
        r2 = r.edit_step(2, cost_usd=0.0)
        self.assertEqual(r2.step(2).get("cost_usd"), 0.0)
        # nothing downstream of the last step
        self.assertIsNone(r2.step(0).meta.get("_stale"))
        self.assertIsNone(r2.step(1).meta.get("_stale"))

    def test_edit_step_out_of_range(self) -> None:
        r = sample_replayer()
        with self.assertRaises(IndexError):
            r.edit_step(99, cost_usd=1.0)
        with self.assertRaises(IndexError):
            r.edit_step(-1, cost_usd=1.0)

    def test_step_edit_helper(self) -> None:
        r = sample_replayer()
        edit = StepEdit(index=0, changes={"cost_usd": 1.0})
        r2 = edit.apply(r)
        self.assertEqual(r2.step(0).get("cost_usd"), 1.0)
        self.assertEqual(r.step(0).get("cost_usd"), 0.002)


class DiffTests(unittest.TestCase):
    def test_identical_replayers_diff_empty(self) -> None:
        r = sample_replayer()
        d = r.diff(sample_replayer())
        self.assertIsInstance(d, DiffResult)
        self.assertTrue(d.is_empty)
        self.assertFalse(bool(d))

    def test_diff_reports_field_change(self) -> None:
        r = sample_replayer()
        r2 = r.edit_step(0, cost_usd=0.5)
        d = r.diff(r2)
        self.assertFalse(d.is_empty)
        self.assertTrue(bool(d))
        cost_diffs = [x for x in d.differences if x["field"] == "cost_usd"]
        self.assertEqual(len(cost_diffs), 1)
        self.assertEqual(cost_diffs[0]["before"], 0.002)
        self.assertEqual(cost_diffs[0]["after"], 0.5)
        self.assertEqual(cost_diffs[0]["step_index"], 0)

    def test_diff_reports_added_step(self) -> None:
        short = Replayer.from_steps(sample_steps()[:2])
        full = sample_replayer()
        d = short.diff(full)
        added = [x for x in d.differences if x["field"] == "<step>"]
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["step_index"], 2)
        self.assertIsNone(added[0]["before"])
        self.assertIsNotNone(added[0]["after"])

    def test_diff_reports_removed_step(self) -> None:
        full = sample_replayer()
        short = Replayer.from_steps(sample_steps()[:2])
        d = full.diff(short)
        removed = [x for x in d.differences if x["field"] == "<step>"]
        self.assertEqual(len(removed), 1)
        self.assertIsNotNone(removed[0]["before"])
        self.assertIsNone(removed[0]["after"])

    def test_diff_reports_meta_changes_dotted(self) -> None:
        r = sample_replayer()
        r2 = r.edit_step(0, cost_usd=0.5)
        d = r.diff(r2)
        meta_diffs = [x for x in d.differences if x["field"] == "meta._stale"]
        self.assertTrue(meta_diffs)
        self.assertTrue(all(x["after"] is True for x in meta_diffs))


class SummaryAndFilterTests(unittest.TestCase):
    def test_summary_totals(self) -> None:
        s = sample_replayer().summary()
        self.assertIsInstance(s, Summary)
        self.assertEqual(s.step_count, 3)
        self.assertAlmostEqual(s.total_cost, 0.003)
        self.assertAlmostEqual(s.total_duration_ms, 240.0)
        self.assertEqual(s.by_step_name, {"llm_call": 2, "tool": 1})

    def test_summary_tolerates_bad_numeric_fields(self) -> None:
        bad = Step.from_dict({"name": "x", "duration_ms": "oops", "cost_usd": "nope"})
        s = Replayer.from_steps([bad]).summary()
        self.assertEqual(s.step_count, 1)
        self.assertEqual(s.total_cost, 0.0)
        self.assertEqual(s.total_duration_ms, 0.0)

    def test_filter_by_name(self) -> None:
        result = sample_replayer().filter(name="llm_call")
        self.assertEqual(len(result), 2)

    def test_filter_by_tool_name(self) -> None:
        result = sample_replayer().filter(tool_name="search")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].name, "tool")

    def test_filter_by_name_and_tool_is_conjunctive(self) -> None:
        self.assertEqual(sample_replayer().filter(name="tool", tool_name="search")[0].name, "tool")
        self.assertEqual(sample_replayer().filter(name="llm_call", tool_name="search"), [])


class ReplayThroughTests(unittest.TestCase):
    def test_replay_through_replaces_each_step(self) -> None:
        r = sample_replayer()
        r2 = r.replay_through(lambda s: s.replace(name=s.name.upper()))
        self.assertEqual([s.name for s in r2], ["LLM_CALL", "TOOL", "LLM_CALL"])
        # original untouched
        self.assertEqual([s.name for s in r], ["llm_call", "tool", "llm_call"])

    def test_replay_through_rejects_non_step_return(self) -> None:
        r = sample_replayer()
        with self.assertRaises(TypeError):
            r.replay_through(lambda s: {"not": "a step"})


if __name__ == "__main__":
    unittest.main()
