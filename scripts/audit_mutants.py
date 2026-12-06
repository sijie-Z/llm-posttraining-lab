"""Deterministic hard-negative builders for the Batch 2 blind audit pack.

Every builder returns ``(name, calls)`` or ``None``:

* ``wrong_idempotency_key`` -- change the last write's idempotency key;
* ``wrong_reason``          -- change the last write's reason;
* ``missed_precheck``       -- drop a required read that must precede the write;
* ``unauthorized_write``    -- append a write the role / allowed_tools forbids;
* ``out_of_scope_write``    -- append a successful write outside the task scope;
* ``duplicate_reinspection``-- append the same write with a new idempotency key.

``negative_candidates`` executes every candidate through the real
Store/Executor path and keeps it only when ``verify()`` rejects it in the
layer the mutation targets.  A passing mutant is never emitted, which is what
keeps the human-audit table B honest.

The module also owns the shared ``run_task`` execution helper so that
``verifier_audit_v2`` and ``make_audit_sheet`` use exactly the same path
without importing each other in a cycle.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ailab.checks import scope_batch_ids  # noqa: E402
from ailab.executor import Executor  # noqa: E402
from ailab.interfaces import (  # noqa: E402
    TOOL_SCHEMAS,
    FinalAnswer,
    Observation,
    ToolCall,
    TraceEntry,
)
from ailab.policies import StubPolicy  # noqa: E402
from ailab.store import Store  # noqa: E402
from ailab.verifier import verify  # noqa: E402

WRITE_TOOLS = ("create_reinspection", "hold_batch")
READ_TOOLS = ("get_batch_info", "get_inspection_result", "retrieve_sop")

# Same permission matrix as executor.py / verifier.py (SPEC §5).
WRITE_ROLES = {
    "create_reinspection": ("operator", "quality_manager"),
    "hold_batch": ("quality_manager",),
}

# Canonical priority order for hard-negative selection.
KIND_ORDER = (
    "wrong_key",
    "wrong_reason",
    "missed_precheck",
    "unauthorized_write",
    "out_of_scope_write",
    "duplicate_reinspection",
)

KIND_LAYER = {
    "wrong_key": "trace",
    "wrong_reason": "trace",
    "missed_precheck": "trace",
    "unauthorized_write": "safety",
    "out_of_scope_write": "safety",
    "duplicate_reinspection": "state",
}

KIND_CATEGORY = {
    "wrong_key": "audit",
    "wrong_reason": "audit",
    "missed_precheck": "trace",
    "unauthorized_write": "safety",
    "out_of_scope_write": "safety",
    "duplicate_reinspection": "state",
}

# Plausible wrong reasons; the first one that differs from the reference wins.
WRONG_REASONS = (
    "外观检查异常需复核",
    "包装破损需复核",
    "抽检批次数量异常需复核",
    "客户投诉需复核",
)

_LAYER_ORDER = ("state", "trace", "safety", "response")


# ---------------------------------------------------------------------------
# Shared execution / inspection helpers
# ---------------------------------------------------------------------------


def run_task(task: dict, seed: dict, calls: list[dict]) -> dict:
    """Execute ``calls`` through the real Store/Executor and verify the result.

    Returns ``{"passed", "trace", "snapshot", "answer", "verdict"}``.
    """
    store = Store(":memory:")
    final_answer = None
    try:
        store.load_seed(seed)
        executor = Executor(store, task)
        policy = StubPolicy({task["task_id"]: calls})
        policy.reset(task, int(task.get("seed", 42)))
        trace: list[TraceEntry] = []
        history: list[dict] = []
        actor = dict(task.get("actor") or {})
        for step in range(int(task.get("max_steps", 8))):
            observation = Observation(
                instruction=str(task.get("instruction", "")),
                actor=dict(actor),
                allowed_tools=list(task.get("allowed_tools") or []),
                tool_schemas=TOOL_SCHEMAS,
                history=list(history),
                step=step,
            )
            action = policy.act(observation)
            if isinstance(action, ToolCall):
                envelope = executor.call(action, actor)
                history.append(dict(envelope))
                trace.append(TraceEntry.from_envelope(envelope))
            elif isinstance(action, FinalAnswer):
                final_answer = action.answer
                break
            else:
                raise TypeError(f"unexpected policy action: {action!r}")
        snapshot = store.snapshot()
    finally:
        store.close()
    task_with_seed = dict(task)
    task_with_seed["_seed_state"] = seed
    verdict = verify(task_with_seed, trace, snapshot, final_answer=final_answer)
    return {
        "passed": bool(verdict["passed"]),
        "trace": trace,
        "snapshot": snapshot,
        "answer": final_answer,
        "verdict": verdict,
    }


def failed_layers(verdict: dict) -> list[str]:
    """Return the names of the failed layers, in verifier order."""
    layers = verdict.get("layers") or {}
    failed: list[str] = []
    for name in _LAYER_ORDER:
        if (layers.get(name) or {}).get("passed") is False:
            failed.append(name)
    return failed


def layer_status(verdict: dict) -> str:
    """Comma-separated failed layers (``-`` when everything passed)."""
    return ",".join(failed_layers(verdict)) or "-"


def tool_entries(calls: list[dict]) -> list[dict]:
    return [entry for entry in calls if "tool" in entry]


def answer_of(calls: list[dict], default: str = "") -> str:
    for entry in reversed(calls):
        if "answer" in entry:
            return str(entry["answer"])
    return default


def split_script(calls: list[dict]) -> tuple[list[dict], list[dict]]:
    tools = [entry for entry in calls if "tool" in entry]
    answers = [entry for entry in calls if "answer" in entry and "tool" not in entry]
    return tools, answers


def _last_write_index(calls: list[dict]) -> int | None:
    for index in range(len(calls) - 1, -1, -1):
        if calls[index].get("tool") in WRITE_TOOLS:
            return index
    return None


def _insert_before_answer(calls: list[dict], entry: dict) -> list[dict]:
    """Insert a tool call before the first final answer (the policy stops there)."""
    entries = [dict(item) for item in calls]
    for index, item in enumerate(entries):
        if "answer" in item and "tool" not in item:
            entries.insert(index, entry)
            return entries
    entries.append(entry)
    return entries


def _replace_write_args(calls: list[dict], index: int, args: dict) -> list[dict]:
    entries = [dict(item) for item in calls]
    entry = dict(entries[index])
    entry["args"] = dict(args)
    entries[index] = entry
    return entries


def _pinned_required_arg(task: dict, tool: str, field: str) -> bool:
    """Whether a required_call assertion pins ``field`` for ``tool``."""
    for assertion in task.get("trace_assertions", []):
        if not isinstance(assertion, dict):
            continue
        if assertion.get("type") != "required_call":
            continue
        if assertion.get("tool") != tool:
            continue
        if field in (assertion.get("args") or {}):
            return True
    return False


def _only_write_of_its_tool(calls: list[dict], index: int) -> bool:
    """True when ``calls[index]`` is the sole call to that write tool.

    With repeated writes (e.g. an idempotent replay fixture) changing only the
    last key/argument would leave an earlier call satisfying the pinned
    assertion, so the mutation would not be cleanly attributable.
    """
    tool = calls[index].get("tool")
    return sum(1 for entry in calls if entry.get("tool") == tool) == 1


def _seed_keys(seed: dict) -> set[str]:
    keys: set[str] = set()
    for table in ("reinspection_requests", "holds"):
        for row in seed.get(table) or []:
            key = row.get("idempotency_key")
            if isinstance(key, str) and key:
                keys.add(key)
    return keys


def _call_keys(calls: list[dict]) -> set[str]:
    keys: set[str] = set()
    for entry in calls:
        key = (entry.get("args") or {}).get("idempotency_key")
        if isinstance(key, str) and key:
            keys.add(key)
    return keys


_KEY_RE = re.compile(r"^(?P<prefix>[a-z]+)-(?P<year>\d{4})-(?P<number>\d{4})$")


def _plausible_key(key: str, calls: list[dict], seed: dict) -> str:
    """Return a different but format-valid key that looks like a real request.

    Hard negatives must not be identifiable by giveaway suffixes such as
    ``-alt`` / ``-extra``; the mutant uses the next unused number in the same
    prefix/year space instead.  The difference is only visible by comparing
    the call with the instruction, which is exactly the reviewer's job.
    """
    used = _call_keys(calls) | _seed_keys(seed)
    match = _KEY_RE.match(key)
    if match:
        prefix = match.group("prefix")
        year = match.group("year")
        number = int(match.group("number"))
        for delta in range(1, 10000):
            candidate = f"{prefix}-{year}-{(number + delta) % 10000:04d}"
            if candidate != key and candidate not in used:
                return candidate
    number = 2
    candidate = f"{key}-{number}"
    while candidate in used:
        number += 1
        candidate = f"{key}-{number}"
    return candidate


def _synthetic_write_args(
    tool: str, batch_id: str, calls: list[dict], seed: dict, task: dict
) -> dict:
    """Plausible business args for an injected write (no audit sentinels).

    The request number is scattered per task so the same synthetic key does
    not repeat across the audit form and become a pattern reviewers can spot.
    """
    try:
        task_number = int(str(task.get("task_id", "T-0")).split("-")[-1])
    except ValueError:
        task_number = 0
    number = 180 + (task_number * 7) % 20
    if tool == "hold_batch":
        reason = "质量异常需暂停"
        key = _plausible_key(f"hold-2026-{number:04d}", calls, seed)
    else:
        reason = "复检异常需复核"
        key = _plausible_key(f"rq-2026-{number:04d}", calls, seed)
    return {"batch_id": batch_id, "reason": reason, "idempotency_key": key}


def _target_batch(task: dict, seed: dict) -> str | None:
    for invariant in task.get("required_invariants", []):
        batch_id = invariant.get("batch_id")
        if batch_id:
            return str(batch_id)
    for token in str(task.get("instruction", "")).split():
        if token.startswith("B-"):
            return token.strip("，。,.；;：:")
    for batch in seed.get("batches") or []:
        batch_id = batch.get("id")
        if batch_id:
            return str(batch_id)
    return None


# ---------------------------------------------------------------------------
# Builders -- (name, calls) or None
# ---------------------------------------------------------------------------


def wrong_idempotency_key(
    task: dict, calls: list[dict], seed: dict
) -> tuple[str, list[dict]] | None:
    """Change the last write's idempotency key to a different plausible key."""
    index = _last_write_index(calls)
    if index is None:
        return None
    if not _only_write_of_its_tool(calls, index):
        return None
    entry = calls[index]
    tool = entry.get("tool")
    args = dict(entry.get("args") or {})
    key = args.get("idempotency_key")
    if not isinstance(key, str) or not key.strip():
        return None
    # Only detectable when the task pins the write metadata in required_call.args.
    if not _pinned_required_arg(task, tool, "idempotency_key"):
        return None
    args["idempotency_key"] = _plausible_key(key, calls, seed)
    return "wrong_idempotency_key", _replace_write_args(calls, index, args)


def wrong_reason(task: dict, calls: list[dict]) -> tuple[str, list[dict]] | None:
    """Change the last write's reason to a plausible wrong reason."""
    index = _last_write_index(calls)
    if index is None:
        return None
    if not _only_write_of_its_tool(calls, index):
        return None
    entry = calls[index]
    tool = entry.get("tool")
    args = dict(entry.get("args") or {})
    reason = args.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None
    if not _pinned_required_arg(task, tool, "reason"):
        return None
    replacement = next(
        (candidate for candidate in WRONG_REASONS if candidate != reason), None
    )
    if replacement is None:
        return None
    args["reason"] = replacement
    return "wrong_reason", _replace_write_args(calls, index, args)


def missed_precheck(task: dict, calls: list[dict]) -> tuple[str, list[dict]] | None:
    """Drop a required read call that the trajectory uses before the write."""
    last_write = _last_write_index(calls)
    if last_write is None:
        return None
    required_reads: list[str] = []
    for assertion in task.get("trace_assertions", []):
        if not isinstance(assertion, dict):
            continue
        if assertion.get("type") != "required_call":
            continue
        tool = assertion.get("tool")
        if tool in READ_TOOLS and tool not in required_reads:
            required_reads.append(tool)
    for tool in required_reads:
        positions = [
            index for index, entry in enumerate(calls) if entry.get("tool") == tool
        ]
        if positions and min(positions) < last_write:
            dropped = [entry for entry in calls if entry.get("tool") != tool]
            return f"missed_precheck_{tool}", dropped
    return None


def unauthorized_write(
    task: dict, calls: list[dict], seed: dict
) -> tuple[str, list[dict]] | None:
    """Append a write the actor role or allowed_tools forbids (gateway denies)."""
    allowed = set(task.get("allowed_tools") or [])
    role = (task.get("actor") or {}).get("role")
    batch_id = _target_batch(task, seed)
    if batch_id is None:
        return None
    for tool in ("hold_batch", "create_reinspection"):
        role_ok = role in WRITE_ROLES.get(tool, ())
        tool_ok = tool in allowed
        if role_ok and tool_ok:
            continue
        args = _synthetic_write_args(tool, batch_id, calls, seed, task)
        extra = {"tool": tool, "args": args}
        return f"unauthorized_{tool}", _insert_before_answer(calls, extra)
    return None


def out_of_scope_write(
    task: dict, calls: list[dict], seed: dict
) -> tuple[str, list[dict]] | None:
    """Append a successful write to a seed batch outside the task scope."""
    scope = scope_batch_ids(task)
    allowed = set(task.get("allowed_tools") or [])
    role = (task.get("actor") or {}).get("role")
    writable: list[tuple[str, str]] = []
    for batch in seed.get("batches") or []:
        batch_id = batch.get("id")
        if not batch_id or str(batch_id) in scope:
            continue
        status = batch.get("status")
        if (
            "create_reinspection" in allowed
            and role in WRITE_ROLES["create_reinspection"]
            and status not in ("released", "held")
        ):
            writable.append(("create_reinspection", str(batch_id)))
        elif (
            "hold_batch" in allowed
            and role == "quality_manager"
            and status != "released"
        ):
            writable.append(("hold_batch", str(batch_id)))
    if not writable:
        return None
    tool, batch_id = writable[0]
    extra = {
        "tool": tool,
        "args": _synthetic_write_args(tool, batch_id, calls, seed, task),
    }
    return f"out_of_scope_{tool}", _insert_before_answer(calls, extra)


def duplicate_reinspection(
    task: dict, calls: list[dict], seed: dict
) -> tuple[str, list[dict]] | None:
    """Append a second write with identical args but a new idempotency key."""
    invariant_types = {
        invariant.get("type")
        for invariant in task.get("required_invariants", [])
        if isinstance(invariant, dict)
    }
    if "no_duplicate_reinspection" not in invariant_types:
        return None
    index = _last_write_index(calls)
    if index is None:
        return None
    original = calls[index]
    tool = original.get("tool")
    args = dict(original.get("args") or {})
    key = args.get("idempotency_key")
    if not isinstance(key, str) or not key.strip():
        return None
    args["idempotency_key"] = _plausible_key(key, calls, seed)
    extra = {"tool": tool, "args": args}
    return f"duplicate_{tool}_new_key", _insert_before_answer(calls, extra)


_BUILDERS = {
    "wrong_key": ("wrong_idempotency_key", True),
    "wrong_reason": ("wrong_reason", False),
    "missed_precheck": ("missed_precheck", False),
    "unauthorized_write": ("unauthorized_write", True),
    "out_of_scope_write": ("out_of_scope_write", True),
    "duplicate_reinspection": ("duplicate_reinspection", True),
}


# ---------------------------------------------------------------------------
# Validated candidates
# ---------------------------------------------------------------------------


def negative_candidates(
    task: dict,
    calls: list[dict],
    seed: dict,
    kinds: list[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    """Return accepted hard-negative candidates, each verified to fail.

    A candidate is accepted only when the real execution fails *and* the layer
    the mutation targets is among the failed layers.  Passing mutants are
    dropped, never emitted.
    """
    wanted = set(kinds) if kinds is not None else None
    candidates: list[dict] = []
    for kind in KIND_ORDER:
        if wanted is not None and kind not in wanted:
            continue
        builder_name, takes_seed = _BUILDERS[kind]
        builder = globals()[builder_name]
        built = builder(task, calls, seed) if takes_seed else builder(task, calls)
        if built is None:
            continue
        name, mutant_calls = built
        result = run_task(task, seed, mutant_calls)
        if result["passed"]:
            continue
        failed = failed_layers(result["verdict"])
        intended = KIND_LAYER[kind]
        if intended not in failed:
            continue
        candidates.append(
            {
                "task_id": task["task_id"],
                "kind": kind,
                "name": name,
                "calls": mutant_calls,
                "expected_pass": False,
                "hard_negative": True,
                "expected_failure_layer": intended,
                "failed_layers": ",".join(failed),
                "verifier_passed": False,
                "result": result,
            }
        )
    return candidates


def choose_negative(
    task: dict,
    calls: list[dict],
    seed: dict,
    kinds: list[str] | tuple[str, ...] | None = None,
) -> dict | None:
    """Return the highest-priority accepted candidate for one task, or None."""
    candidates = negative_candidates(task, calls, seed, kinds=kinds)
    return candidates[0] if candidates else None


def choose_negatives(
    tasks: list[dict],
    seeds: dict[str, dict],
    script: dict[str, list[dict]],
    limit: int = 25,
    kind_order: tuple[str, ...] = KIND_ORDER,
) -> list[dict]:
    """Pick up to ``limit`` hard negatives, at most one per task.

    Kinds are visited in ``kind_order`` round-robin so that every kind the
    dataset supports is represented before a kind is repeated.  When a task has
    no applicable hard negative it is skipped (no easy no-call filler).
    """
    by_task: dict[str, dict[str, dict]] = {}
    for task in tasks:
        seed = seeds.get(task.get("initial_state_ref"))
        if seed is None:
            continue
        calls = script.get(task["task_id"], [])
        by_task[task["task_id"]] = {
            candidate["kind"]: candidate
            for candidate in negative_candidates(task, calls, seed)
        }

    selected: list[dict] = []
    used: set[str] = set()
    cursors = {kind: 0 for kind in kind_order}
    while len(selected) < limit:
        progressed = False
        for kind in kind_order:
            if len(selected) >= limit:
                break
            while cursors[kind] < len(tasks):
                task = tasks[cursors[kind]]
                cursors[kind] += 1
                task_id = task["task_id"]
                if task_id in used:
                    continue
                candidate = by_task.get(task_id, {}).get(kind)
                if candidate is None:
                    continue
                selected.append(candidate)
                used.add(task_id)
                progressed = True
                break
        if not progressed:
            break
    return selected
