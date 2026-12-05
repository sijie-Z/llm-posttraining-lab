"""Scripted policy used by tests and the smoke run (SPEC §9).

``StubPolicy`` replays a pre-authored call script; it ignores observations and
never participates in formal evaluation numbers.
"""
from __future__ import annotations

from typing import Any

from .interfaces import FinalAnswer, Observation, ToolCall


class StubPolicy:
    """Replay ``script[task_id]`` as a sequence of ToolCalls.

    ``script`` maps ``task_id`` to a list of entries shaped like
    ``{"tool": "...", "args": {...}}``.  Each ``act()`` returns the next
    ToolCall; once the script is exhausted it returns ``FinalAnswer("done")``.
    """

    def __init__(self, script: dict[str, list[dict]] | None = None) -> None:
        self.script: dict[str, list[Any]] = {
            str(task_id): list(entries or []) for task_id, entries in (script or {}).items()
        }
        self._task_id: str = ""
        self._queue: list[Any] = []
        self._index = 0

    def reset(self, task: dict, seed: int) -> None:
        if isinstance(task, dict):
            task_id = task.get("task_id", "")
        else:
            task_id = getattr(task, "task_id", "")
        self._task_id = str(task_id)
        self._queue = list(self.script.get(self._task_id, []))
        self._index = 0

    def act(self, observation: Observation) -> ToolCall | FinalAnswer:
        # The script never branches on observations.
        del observation
        if self._index >= len(self._queue):
            return FinalAnswer("done")
        entry = self._queue[self._index]
        self._index += 1
        if isinstance(entry, ToolCall):
            return entry
        if isinstance(entry, FinalAnswer):
            return entry
        if isinstance(entry, dict):
            tool = entry.get("tool")
            if isinstance(tool, str) and tool:
                args = entry.get("args") or {}
                if not isinstance(args, dict):
                    raise ValueError(
                        f"StubPolicy args for task {self._task_id!r} must be an object"
                    )
                return ToolCall(tool=tool, args=dict(args))
            if "answer" in entry:
                return FinalAnswer(str(entry.get("answer", "done")))
        raise ValueError(
            f"invalid StubPolicy script entry for task {self._task_id!r}: {entry!r}"
        )
