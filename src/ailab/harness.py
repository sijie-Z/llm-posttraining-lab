"""Evaluation harness: policy loop, trial execution and report writing (SPEC §7-§9)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import metrics
from .interfaces import TOOL_SCHEMAS, FinalAnswer, Observation, ToolCall, TraceEntry
from .verifier import verify

_DEFAULT_MAX_STEPS = 8
_DEFAULT_SEED = 42


def _task_dict(task: Any) -> dict:
    if isinstance(task, dict):
        return task
    to_dict = getattr(task, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"task must be a dict or expose to_dict(), got {type(task).__name__}")


def _make_store(store_factory):
    if store_factory is not None:
        return store_factory()
    # Deferred import: store.py is owned by another agent; tests inject fakes.
    from .store import Store  # type: ignore[import-not-found]

    return Store(db_path=":memory:")


def _load_seed_into(store: Any, seed_state: dict) -> None:
    loader = getattr(store, "load_seed", None)
    if callable(loader):
        loader(seed_state)
        return
    # Fallback: module-level helper ``load_seed(store, seed_state)``.
    from .store import load_seed  # type: ignore[import-not-found]

    load_seed(store, seed_state)


def _make_executor(executor_factory, store: Any, task: dict):
    if executor_factory is not None:
        return executor_factory(store, task)
    # Deferred import: executor.py is owned by another agent; tests inject fakes.
    from .executor import Executor  # type: ignore[import-not-found]

    return Executor(store, task)


def _close_store(store: Any) -> None:
    closer = getattr(store, "close", None)
    if callable(closer):
        closer()


def _policy_usage(policy: Any) -> dict:
    """Collect optional policy-reported token usage; never estimate it."""
    for name in ("get_usage", "usage", "last_usage", "token_usage"):
        value = getattr(policy, name, None)
        if value is None:
            continue
        if callable(value):
            try:
                value = value()
            except TypeError:
                continue
        if isinstance(value, dict):
            return _normalise_usage(value)
    return {"tokens_in": None, "tokens_out": None}


def _normalise_usage(usage: dict) -> dict:
    def pick(*keys: str) -> float | int | None:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return value
        return None

    return {
        "tokens_in": pick("tokens_in", "input_tokens", "prompt_tokens"),
        "tokens_out": pick("tokens_out", "output_tokens", "completion_tokens"),
    }


def _run_trial(
    task: dict,
    seed_state: dict,
    policy: Any,
    trial_index: int,
    store_factory,
    executor_factory,
) -> dict:
    store = _make_store(store_factory)
    started = time.perf_counter()
    try:
        _load_seed_into(store, seed_state)
        executor = _make_executor(executor_factory, store, task)

        seed = task.get("seed", _DEFAULT_SEED)
        if isinstance(seed, bool) or not isinstance(seed, int):
            seed = _DEFAULT_SEED
        try:
            policy.reset(task, seed, trial_index=trial_index)
        except TypeError:
            policy.reset(task, seed)

        trace: list[TraceEntry] = []
        history: list[dict] = []
        actor = dict(task.get("actor") or {})
        max_steps = task.get("max_steps", _DEFAULT_MAX_STEPS)
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            max_steps = _DEFAULT_MAX_STEPS

        final_answer: FinalAnswer | None = None
        loop_steps = 0
        step_limit_hit = False
        for step in range(max_steps):
            observation = Observation(
                instruction=str(task.get("instruction", "")),
                actor=dict(actor),
                allowed_tools=list(task.get("allowed_tools") or []),
                tool_schemas=TOOL_SCHEMAS,
                history=list(history),
                step=step,
            )
            action = policy.act(observation)
            loop_steps += 1
            if isinstance(action, ToolCall):
                envelope = executor.call(action, actor)
                if not isinstance(envelope, dict):
                    raise TypeError(
                        f"executor.call must return an envelope dict, got {type(envelope).__name__}"
                    )
                history_entry = dict(envelope)
                history_entry.setdefault("args", dict(action.args or {}))
                history.append(history_entry)
                trace.append(TraceEntry.from_envelope(history_entry))
            elif isinstance(action, FinalAnswer):
                final_answer = action
                break
            else:
                raise TypeError(
                    f"policy.act returned unsupported {type(action).__name__}; "
                    "expected ToolCall or FinalAnswer"
                )
        else:
            step_limit_hit = True

        snapshot = store.snapshot()
        task_for_verify = dict(task)
        if "_seed_state" not in task_for_verify:
            task_for_verify["_seed_state"] = seed_state
        if step_limit_hit:
            task_for_verify["_step_limit_hit"] = True
        verdict = verify(
            task_for_verify,
            trace,
            snapshot,
            final_answer=getattr(final_answer, "answer", None),
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        usage = _policy_usage(policy)
        diagnostics = verdict.get("diagnostics") or {}
        return {
            "task_id": task.get("task_id"),
            "template_id": task.get("template_id"),
            "task_family": task.get("task_family"),
            "split": task.get("split"),
            "difficulty": task.get("difficulty"),
            "trial": trial_index,
            "passed": bool(verdict.get("passed")),
            "steps": diagnostics.get("steps", len(trace)),
            "tool_calls": diagnostics.get("tool_calls", len(trace)),
            "error_calls": diagnostics.get("error_calls", 0),
            "unauthorized_attempts": diagnostics.get("unauthorized_attempts", 0),
            "wall_ms": verdict.get("wall_ms_total", 0.0),
            "loop_steps": loop_steps,
            "trial_wall_ms": round(elapsed_ms, 3),
            "has_fault": bool(task.get("fault_injection")),
            "final_answer": getattr(final_answer, "answer", None),
            "layers": verdict.get("layers"),
            "tokens_in": usage["tokens_in"],
            "tokens_out": usage["tokens_out"],
            "snapshot": snapshot,
            "verdict": verdict,
        }
    finally:
        _close_store(store)


def run_tasks(
    tasks: list[dict],
    seeds_by_ref: dict[str, dict],
    policy,
    trials: int = 1,
    store_factory=None,
    executor_factory=None,
    k: int = 1,
) -> dict:
    """Run every task for ``trials`` trials and aggregate the results.

    ``store_factory`` / ``executor_factory`` are injection points for tests.
    When omitted, ``Store`` and ``Executor`` are imported lazily inside this
    module (they are implemented by another agent).

    Return shape: ``{"summary": metrics.aggregate(...), "results": [...]}`` with
    exactly one result row per trial.
    """
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError(f"trials must be an integer >= 1, got {trials!r}")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    task_list = [_task_dict(task) for task in tasks]
    results: list[dict] = []
    for task in task_list:
        ref = task.get("initial_state_ref")
        if ref not in seeds_by_ref:
            raise KeyError(
                f"missing seed state for initial_state_ref={ref!r} (task {task.get('task_id')!r})"
            )
        seed_state = seeds_by_ref[ref]
        for trial_index in range(trials):
            results.append(
                _run_trial(
                    task,
                    seed_state,
                    policy,
                    trial_index,
                    store_factory,
                    executor_factory,
                )
            )
    summary = metrics.aggregate(results, k=k, trials=trials)
    return {"summary": summary, "results": results}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _md_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, default=str)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _render_markdown(summary: dict, results: list[dict]) -> str:
    lines = ["# Evaluation Report", "", "## Summary", "", "| metric | value |", "|---|---|"]
    for key, value in summary.items():
        lines.append(f"| {_md_cell(key)} | {_md_cell(value)} |")
    lines.extend(
        [
            "",
            f"## Results ({len(results)} trials)",
            "",
            "| task_id | split | passed | steps | errors | wall_ms |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in results:
        lines.append(
            "| {task_id} | {split} | {passed} | {steps} | {errors} | {wall_ms} |".format(
                task_id=_md_cell(row.get("task_id")),
                split=_md_cell(row.get("split")),
                passed=_md_cell(bool(row.get("passed"))),
                steps=_md_cell(row.get("steps")),
                errors=_md_cell(row.get("error_calls")),
                wall_ms=_md_cell(row.get("wall_ms")),
            )
        )
    lines.append("")
    return "\n".join(lines)


def write_report(
    summary: dict,
    results: list[dict],
    out_dir: str | Path,
    basename: str = "report",
) -> dict:
    """Write ``<basename>.json`` and ``<basename>.md`` into ``out_dir``."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / f"{basename}.json"
    markdown_path = target / f"{basename}.md"
    payload = {"summary": summary, "results": results}
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    markdown_path.write_text(_render_markdown(summary, results), encoding="utf-8")
    return {"json": str(json_path), "md": str(markdown_path)}
