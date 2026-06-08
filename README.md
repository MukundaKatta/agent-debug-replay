# agent-debug-replay

Step-through replay, inspection, and edit-and-diff tooling for JSONL agent run
traces. When an LLM agent emits a line-per-event log (a message, a tool call, a
tool result, an LLM request/response, an error, ...), this library lets you load
that log and either **walk it like a debugger** or **edit a step and diff the
result against the original run**.

It is pure standard-library Python with **no runtime dependencies**.

## Install

From source (the package uses a `src/` layout):

```bash
pip install -e .
```

Requires Python 3.10+.

## Two APIs

The package ships two small, independent APIs, both importable directly from
`agent_debug_replay`:

| API | Use it for |
| --- | --- |
| [`DebugReplay`](#cursor-based-replay-debugreplay) | Walking a trace one event at a time, with a movable cursor and filtering. |
| [`Replayer`](#edit-and-diff-replayer) | Treating a run as an immutable list of steps you can edit, diff, summarize, and export. |

---

## Cursor-based replay: `DebugReplay`

`DebugReplay` reads a JSONL trace into a list of [`ReplayStep`](#replaystep)
records and keeps an internal cursor you move with `step()`, `step_n()`,
`seek()`, and `reset()`.

```python
from agent_debug_replay import DebugReplay, ReplayFilter, StepKind

trace = """
{"kind": "message", "content": "Find the weather in Paris"}
{"kind": "tool_call", "tool_name": "search", "content": "weather Paris"}
{"kind": "tool_result", "tool_name": "search", "output": "18C, clear"}
{"kind": "llm_response", "content": "It is 18C and clear in Paris."}
"""

# Load from a string, a file, or a list of dicts.
replay = DebugReplay.from_string(trace)
# replay = DebugReplay.from_jsonl("run.jsonl")
# replay = DebugReplay.from_dicts([{"kind": "message", "content": "hi"}])

# Step through like a debugger.
while not replay.at_end:
    step = replay.step()
    print(step.index, step.kind, step.content)

# Jump around with the cursor.
replay.seek(1)
print(replay.current.tool_name)   # "search"
replay.reset()                    # back to the start

# Filter to just the tool calls (read-only; the cursor is untouched).
only_tools = ReplayFilter().only_kinds(StepKind.TOOL_CALL.value)
for step in replay.iterate(only_tools):
    print(step.tool_name, step.content)

# High-level summary.
print(replay.summary())
# {'total_steps': 4, 'kind_counts': {...}, 'tool_calls': 1, 'errors': 0}
```

### `ReplayStep`

Each record exposes the parsed object as `.data` (and the original line as
`.raw`) plus convenience accessors that paper over the various shapes traces
come in:

- `step.kind` — the record's `kind` (unknown kinds load as `"custom"`).
- `step.tool_name` — read from either `tool_name` or `tool`.
- `step.content` — first non-empty of `content`, `message`, or `output`.
- `step.timestamp` — the `timestamp` field, if present.

### `ReplayFilter`

A chainable, conjunctive predicate over `ReplayStep`s:

```python
f = (
    ReplayFilter()
    .only_kinds("tool_call", "tool_result")   # kind whitelist
    .exclude_kinds("error")                    # kind blacklist
    .only_tools("search")                      # tool-name whitelist
    .add(lambda s: "Paris" in (s.content or ""))  # arbitrary predicate
)
matches = replay.filter(f)
```

A step matches only if it satisfies **every** configured constraint.

---

## Edit-and-diff: `Replayer`

`Replayer` is an immutable view over a list of [`Step`](#step)s. Mutating
methods (`edit_step`, `replay_through`) return a **new** `Replayer` and leave
the receiver untouched, so you can compare a tweaked run against the original.

```python
from agent_debug_replay import Replayer, Step

run = Replayer.from_log("run.jsonl")
# run = Replayer.from_steps([Step.from_dict({...}), ...])

# Totals across the run.
s = run.summary()
print(s.step_count, s.total_cost, s.total_duration_ms, s.by_step_name)

# "What if step 2 had cost less?" -- edit returns a new Replayer and marks
# every downstream step meta._stale=True so you can see what is no longer
# guaranteed to follow.
tweaked = run.edit_step(2, cost_usd=0.0)

# Diff the two runs field-by-field.
diff = run.diff(tweaked)
if diff:                       # truthy when there are differences
    for d in diff.differences:
        print(d["step_index"], d["field"], d["before"], "->", d["after"])

# Re-run every step through your own function (e.g. to re-execute or redact).
redacted = run.replay_through(lambda step: step.replace(input="<redacted>"))

# Write the result back out as JSONL.
tweaked.export("run.tweaked.jsonl")
```

### `Step`

A `Step` holds well-known "spine" fields (`name`, `started_at`, `duration_ms`,
`run_id`, `meta`) as dataclass attributes and folds everything else (`input`,
`output`, `cost_usd`, `tokens_in`, `tokens_out`, `model`, `tool_name`,
`tool_args`, `error`, ...) into an open-ended `attrs` dict. Those extra fields
are reachable by attribute (`step.cost_usd`) or via the uniform getter
(`step.get("cost_usd")`), and `step.replace(**changes)` returns a new `Step`
without mutating the original. `Step.from_dict` / `step.to_dict` round-trip a
step-log line.

### Diff semantics

`Replayer.diff(other)` returns a `DiffResult` whose `.differences` is a flat
list of dicts, each `{"step_index", "field", "before", "after"}`. Nested `meta`
keys are reported dotted (`"meta._stale"`). An added or removed step is reported
as a single entry with `field="<step>"` and `None` on the missing side.
`DiffResult.is_empty` (and `bool(diff)`) tell you whether anything changed.

### Robust loading

`Replayer.from_log` skips blank lines, logs and skips corrupt JSON lines and
non-object lines (warning on stderr), and raises `FileNotFoundError` for a
missing path. An empty file yields an empty `Replayer`.

---

## Development

Run the test suite with the standard library — no third-party test deps needed:

```bash
python -m unittest discover -s tests -v
```

CI (`.github/workflows/ci.yml`) byte-compiles the sources and runs this same
suite across Python 3.10–3.13, then builds and imports the wheel.

## License

MIT — see [LICENSE](LICENSE).
