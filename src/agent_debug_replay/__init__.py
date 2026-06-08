"""
agent-debug-replay: Step-through replay of JSONL agent run traces.

This package exposes two complementary APIs:

* :class:`DebugReplay` -- a *cursor based* reader for stepping through a
  trace one record at a time (``step``, ``seek``, ``reset``) and filtering
  it with :class:`ReplayFilter` / :class:`StepKind`.
* :class:`Replayer` -- an *immutable, edit-and-diff* view over a step-log
  (``edit_step``, ``diff``, ``replay_through``, ``export``) built on
  :class:`Step`, :class:`DiffResult`, :class:`Summary` and :class:`StepEdit`.

Both are importable directly from ``agent_debug_replay``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Iterator, Optional

from .replay import DiffResult, Replayer, Step, StepEdit, Summary

__version__ = "0.1.0"


class StepKind(str, Enum):
    """Well-known values for the ``kind`` field of a trace record.

    Records may use any string for ``kind``; unknown kinds fall back to
    :attr:`CUSTOM` when loading. Because this is a ``str`` enum, members
    compare equal to their string value (``StepKind.ERROR == "error"``).
    """

    MESSAGE = "message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    LLM_REQUEST = "llm_request"
    LLM_RESPONSE = "llm_response"
    ERROR = "error"
    CHECKPOINT = "checkpoint"
    CUSTOM = "custom"


@dataclass
class ReplayStep:
    """A single record from a trace, with convenience accessors.

    ``data`` holds the parsed JSON object and ``raw`` the original line.
    The :attr:`timestamp`, :attr:`tool_name` and :attr:`content` properties
    read common keys out of ``data`` so callers don't have to special-case
    the various shapes traces come in.
    """

    index: int
    kind: str
    data: dict[str, Any]
    raw: str

    @property
    def timestamp(self) -> Optional[str]:
        """The record's ``timestamp`` field, or ``None`` if absent."""
        return self.data.get("timestamp")

    @property
    def tool_name(self) -> Optional[str]:
        """Tool name from either the ``tool_name`` or ``tool`` key."""
        return self.data.get("tool_name") or self.data.get("tool")

    @property
    def content(self) -> Any:
        """First non-empty of ``content``, ``message`` or ``output``."""
        return self.data.get("content") or self.data.get("message") or self.data.get("output")

    def __repr__(self) -> str:
        return f"ReplayStep(index={self.index}, kind={self.kind!r})"


class ReplayFilter:
    """Composable predicate over :class:`ReplayStep` records.

    The builder methods return ``self`` so they can be chained, e.g.
    ``ReplayFilter().only_kinds("tool_call").only_tools("search")``. A step
    matches only if it satisfies *every* configured constraint (kind
    whitelist, kind blacklist, tool-name whitelist and any custom
    predicates added with :meth:`add`).
    """

    def __init__(self) -> None:
        self._kind_whitelist: Optional[set[str]] = None
        self._kind_blacklist: set[str] = set()
        self._tool_names: Optional[set[str]] = None
        self._custom: list[Callable[[ReplayStep], bool]] = []

    def only_kinds(self, *kinds: str) -> "ReplayFilter":
        self._kind_whitelist = set(kinds)
        return self

    def exclude_kinds(self, *kinds: str) -> "ReplayFilter":
        self._kind_blacklist.update(kinds)
        return self

    def only_tools(self, *tool_names: str) -> "ReplayFilter":
        self._tool_names = set(tool_names)
        return self

    def add(self, fn: Callable[[ReplayStep], bool]) -> "ReplayFilter":
        self._custom.append(fn)
        return self

    def matches(self, step: ReplayStep) -> bool:
        """Return ``True`` if ``step`` satisfies every configured constraint."""
        if self._kind_whitelist is not None and step.kind not in self._kind_whitelist:
            return False
        if step.kind in self._kind_blacklist:
            return False
        if self._tool_names is not None and step.tool_name not in self._tool_names:
            return False
        return all(fn(step) for fn in self._custom)


class DebugReplay:
    """Load and replay a JSONL agent trace step by step.

    The replay keeps an internal cursor. :meth:`step` returns the record at
    the cursor and advances it; :meth:`seek`, :meth:`reset` and
    :meth:`step_n` move it explicitly. Read-only inspection helpers
    (:meth:`steps_by_kind`, :meth:`filter`, :meth:`iterate`,
    :meth:`summary`, ...) never touch the cursor.
    """

    def __init__(self, steps: list[ReplayStep]) -> None:
        self._steps = steps
        self._cursor = 0

    @classmethod
    def from_jsonl(cls, path: str) -> "DebugReplay":
        """Build a replay from a JSONL file path. Blank lines are skipped."""
        steps: list[ReplayStep] = []
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                kind = data.get("kind", StepKind.CUSTOM.value)
                steps.append(ReplayStep(index=i, kind=kind, data=data, raw=line))
        return cls(steps)

    @classmethod
    def from_string(cls, text: str) -> "DebugReplay":
        """Build a replay from JSONL held in a string. Blank lines are skipped."""
        steps: list[ReplayStep] = []
        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            kind = data.get("kind", StepKind.CUSTOM.value)
            steps.append(ReplayStep(index=i, kind=kind, data=data, raw=line))
        return cls(steps)

    @classmethod
    def from_dicts(cls, records: list[dict[str, Any]]) -> "DebugReplay":
        """Build a replay from an in-memory list of already-parsed records."""
        steps = [
            ReplayStep(index=i, kind=r.get("kind", StepKind.CUSTOM.value), data=r, raw=json.dumps(r))
            for i, r in enumerate(records)
        ]
        return cls(steps)

    def reset(self) -> None:
        """Move the cursor back to the first step."""
        self._cursor = 0

    def seek(self, index: int) -> None:
        """Move the cursor to ``index``.

        ``index`` may equal ``len(steps)`` to position the cursor at the end
        (so :attr:`at_end` is ``True``). Raises :class:`IndexError` outside
        the closed range ``[0, len(steps)]``.
        """
        if index < 0 or index > len(self._steps):
            raise IndexError(f"Index {index} out of range [0, {len(self._steps)}]")
        self._cursor = index

    @property
    def current(self) -> Optional[ReplayStep]:
        """The step at the cursor, or ``None`` if the cursor is at the end."""
        if self._cursor < len(self._steps):
            return self._steps[self._cursor]
        return None

    @property
    def cursor(self) -> int:
        """The current 0-based cursor position."""
        return self._cursor

    @property
    def at_end(self) -> bool:
        """``True`` once the cursor has advanced past the last step."""
        return self._cursor >= len(self._steps)

    def step(self) -> Optional[ReplayStep]:
        """Return the current step and advance the cursor, or ``None`` at end."""
        if self.at_end:
            return None
        s = self._steps[self._cursor]
        self._cursor += 1
        return s

    def step_n(self, n: int) -> list[ReplayStep]:
        """Advance up to ``n`` steps, returning the steps consumed.

        Stops early (returning fewer than ``n``) if the end is reached.
        """
        result = []
        for _ in range(n):
            s = self.step()
            if s is None:
                break
            result.append(s)
        return result

    def all_steps(self) -> list[ReplayStep]:
        return list(self._steps)

    def steps_by_kind(self, kind: str) -> list[ReplayStep]:
        return [s for s in self._steps if s.kind == kind]

    def filter(self, f: ReplayFilter) -> list[ReplayStep]:
        return [s for s in self._steps if f.matches(s)]

    def iterate(self, f: Optional[ReplayFilter] = None) -> Iterator[ReplayStep]:
        for s in self._steps:
            if f is None or f.matches(s):
                yield s

    @property
    def total_steps(self) -> int:
        return len(self._steps)

    def kind_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self._steps:
            counts[s.kind] = counts.get(s.kind, 0) + 1
        return counts

    def tool_calls(self) -> list[ReplayStep]:
        return self.steps_by_kind(StepKind.TOOL_CALL.value)

    def errors(self) -> list[ReplayStep]:
        return self.steps_by_kind(StepKind.ERROR.value)

    def summary(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "kind_counts": self.kind_counts(),
            "tool_calls": len(self.tool_calls()),
            "errors": len(self.errors()),
        }

    def __len__(self) -> int:
        return len(self._steps)

    def __repr__(self) -> str:
        return f"DebugReplay(total_steps={self.total_steps}, cursor={self._cursor})"


__all__ = [
    # cursor-based reader API
    "DebugReplay",
    "ReplayStep",
    "ReplayFilter",
    "StepKind",
    # immutable edit-and-diff API (from .replay)
    "Replayer",
    "Step",
    "DiffResult",
    "Summary",
    "StepEdit",
    "__version__",
]
