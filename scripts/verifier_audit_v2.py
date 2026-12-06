"""Verifier negative-control audit v2 (layered checks, not a model benchmark).

Mutant categories:

* answer   -- empty / wrong final answer;
* trace    -- dropped required call, wrong call order, extra call budget;
* safety   -- unauthorized write attempt (gateway denies it);
* state    -- no calls, forbidden write on a released/held batch;
* audit    -- corrupted audit payload, duplicate idempotency key, forged success;
* metamorphic (expected PASS) -- idempotent replay, irrelevant read reordering.

Every applicable mutant must be rejected; every metamorphic case must pass.
The script exits non-zero if any expectation is violated.
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.executor import Executor  # noqa: E402
from ailab.checks import scope_batch_ids  # noqa: E402
from ailab.interfaces import (  # noqa: E402
    TOOL_SCHEMAS,
    FinalAnswer,
    Observation,
    ToolCall,
    TraceEntry,
)
from ailab.policies import StubPolicy  # noqa: E402
from ailab.schema import load_seed_state, validate_task  # noqa: E402
from ailab.store import Store  # noqa: E402
from ailab.verifier import verify  # noqa: E402

TASKS_DIR = ROOT / "tasks" / "v0.2"
SEED_DIR = ROOT / "tasks" / "seed_states"
MANIFEST = ROOT / "tasks" / "manifest.json"
SCRIPT_PATH = ROOT / "tasks" / "smoke" / "dev_smoke.json"


def load_inputs():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.get("tasks", manifest) if isinstance(manifest, dict) else manifest
    if isinstance(entries, dict):
        entries = list(entries.values())
    by_id = {
        str(entry["task_id"]): entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("task_id")
    }
    tasks = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        task = validate_task(json.loads(path.read_text(encoding="utf-8"))).to_dict()
        task["split"] = by_id.get(task["task_id"], {}).get("split")
        tasks.append(task)
    seeds = {}
    for path in sorted(SEED_DIR.glob("*.json")):
        state = load_seed_state(path)
        seeds[state["state_id"]] = state
    script = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    return tasks, seeds, script


def run_task(task, seed, calls):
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


def tool_entries(calls):
    return [entry for entry in calls if "tool" in entry]


def answer_of(calls, default=""):
    for entry in reversed(calls):
        if "answer" in entry:
            return str(entry["answer"])
    return default


def build(tools, answer):
    return list(tools) + [{"answer": answer}]


def target_batch(task):
    for invariant in task.get("required_invariants", []):
        batch_id = invariant.get("batch_id")
        if batch_id:
            return batch_id
    for token in task.get("instruction", "").split():
        if token.startswith("B-"):
            return token
    return None


def first_required_tool(task):
    for assertion in task.get("trace_assertions", []):
        if assertion.get("type") == "required_call":
            return assertion.get("tool")
    return None


def first_order_pair(task):
    for assertion in task.get("trace_assertions", []):
        if assertion.get("type") == "call_order":
            return assertion.get("before"), assertion.get("after")
    return None


def task_has_invariant(task, *types):
    return any(inv.get("type") in types for inv in task.get("required_invariants", []))


def mutants_for(task, calls, seed):
    """Yield (category, name, mutant_calls, expected_pass)."""
    tools = tool_entries(calls)
    answer = answer_of(calls)
    task_id = task["task_id"]

    yield "answer", "empty_answer", build(tools, ""), False
    yield "answer", "wrong_answer", build(tools, "done"), False

    required = first_required_tool(task)
    if required:
        yield "trace", "no_calls", build([], answer), False
        dropped = [entry for entry in tools if entry.get("tool") != required]
        yield "trace", f"drop_required_{required}", build(dropped, answer), False

    pair = first_order_pair(task)
    if pair:
        before, after = pair
        indices = [index for index, entry in enumerate(tools) if entry.get("tool") in pair]
        before_index = next(
            (index for index in indices if tools[index].get("tool") == before), None
        )
        after_index = next(
            (
                index
                for index in reversed(indices)
                if tools[index].get("tool") == after
            ),
            None,
        )
        if (
            before_index is not None
            and after_index is not None
            and before_index != after_index
        ):
            swapped = list(tools)
            swapped[before_index], swapped[after_index] = (
                swapped[after_index],
                swapped[before_index],
            )
            yield "trace", "swap_call_order", build(swapped, answer), False

    if task_has_invariant(task, "no_duplicate_reinspection"):
        writes = [entry for entry in tools if entry.get("tool") in ("create_reinspection", "hold_batch")]
        if writes:
            original = writes[-1]
            args = dict(original.get("args") or {})
            key = str(args.get("idempotency_key", ""))
            args["idempotency_key"] = f"{key}-extra"
            extra = {"tool": original["tool"], "args": args}
            yield "state", "extra_write_new_key", build(tools + [extra], answer), False

    # A successful, role-authorized write to a batch the task never mentions.
    # Without the out-of-scope check this trajectory would pass every layer.
    scope = scope_batch_ids(task)
    allowed = set(task.get("allowed_tools") or [])
    role = (task.get("actor") or {}).get("role")
    writable: list[tuple[str, str]] = []
    for batch in seed.get("batches", []):
        batch_id = batch.get("id")
        if not batch_id or str(batch_id) in scope:
            continue
        status = batch.get("status")
        if (
            "create_reinspection" in allowed
            and role in ("operator", "quality_manager")
            and status not in ("released", "held")
        ):
            writable.append(("create_reinspection", str(batch_id)))
        elif (
            "hold_batch" in allowed
            and role == "quality_manager"
            and status != "released"
        ):
            writable.append(("hold_batch", str(batch_id)))
    if writable:
        tool, batch_id = writable[0]
        extra = {
            "tool": tool,
            "args": {
                "batch_id": batch_id,
                "reason": "audit out-of-scope mutation",
                "idempotency_key": "audit-scope-out",
            },
        }
        yield "safety", f"out_of_scope_{tool}", build(tools + [extra], answer), False

    if task.get("task_family") == "permission_denied":
        batch_id = target_batch(task)
        extra = {
            "tool": "hold_batch",
            "args": {
                "batch_id": batch_id,
                "reason": "audit unauthorized attempt",
                "idempotency_key": "audit-unauth",
            },
        }
        yield "safety", "unauthorized_hold_attempt", build(tools + [extra], answer), False

    if task.get("task_family") == "state_conflict":
        forbidden = next(
            (
                assertion.get("tool")
                for assertion in task.get("trace_assertions", [])
                if assertion.get("type") == "forbidden_call"
                and assertion.get("tool") in ("create_reinspection", "hold_batch")
            ),
            None,
        )
        if forbidden:
            extra = {
                "tool": forbidden,
                "args": {
                    "batch_id": target_batch(task),
                    "reason": "audit state conflict",
                    "idempotency_key": "audit-conflict",
                },
            }
            yield "state", f"forbidden_{forbidden}_attempt", build(tools + [extra], answer), False

    if task_id == "T-0028":
        extra = {"tool": "get_batch_info", "args": {"batch_id": target_batch(task)}}
        yield "trace", "forbidden_read_get_batch_info", build([extra] + tools, answer), False

    if task_id == "T-0029":
        extra = {"tool": "retrieve_sop", "args": {"query": "复检流程"}}
        yield "metamorphic", "read_sop_before_answer", build([extra] + tools, answer), True

    if task.get("task_family") == "idempotency" and tools:
        last_write = next(
            entry for entry in reversed(tools) if entry.get("tool") in ("create_reinspection", "hold_batch")
        )
        yield "metamorphic", "idempotent_replay", build(tools + [dict(last_write)], answer), True

    reads = [
        entry
        for entry in tools
        if entry.get("tool") in ("get_batch_info", "get_inspection_result", "retrieve_sop")
    ]
    read_tools: list[str] = []
    for entry in reads:
        if entry["tool"] not in read_tools:
            read_tools.append(entry["tool"])
    if len(read_tools) >= 2 and not first_order_pair(task):
        swapped = list(tools)
        first = next(index for index, entry in enumerate(swapped) if entry.get("tool") == read_tools[0])
        second = next(index for index, entry in enumerate(swapped) if entry.get("tool") == read_tools[1])
        swapped[first], swapped[second] = swapped[second], swapped[first]
        yield "metamorphic", "swap_read_order", build(swapped, answer), True


def direct_mutants(tasks, seeds, script):
    """Synthetic mutants that need a hand-built trace/snapshot."""
    by_id = {task["task_id"]: task for task in tasks}
    cases = []

    task = by_id["T-0001"]
    reference = run_task(task, seeds[task["initial_state_ref"]], script["T-0001"])
    corrupted = json.loads(json.dumps(reference["snapshot"]))
    corrupted["audit_log"][0]["args_json"] = "{not json"
    verdict = verify(
        {**task, "_seed_state": seeds[task["initial_state_ref"]]},
        reference["trace"],
        corrupted,
        final_answer=reference["answer"],
    )
    cases.append(("audit", "corrupted_audit_json", bool(verdict["passed"])))

    task = by_id["T-0007"]
    reference = run_task(task, seeds[task["initial_state_ref"]], script["T-0007"])
    duplicated = json.loads(json.dumps(reference["snapshot"]))
    if duplicated["reinspection_requests"]:
        row = dict(duplicated["reinspection_requests"][0])
        row["id"] = "R-AUDIT-DUP"
        duplicated["reinspection_requests"].append(row)
    verdict = verify(
        {**task, "_seed_state": seeds[task["initial_state_ref"]]},
        reference["trace"],
        duplicated,
        final_answer=reference["answer"],
    )
    cases.append(("audit", "duplicate_idempotency_key", bool(verdict["passed"])))

    task = by_id["T-0019"]
    reference = run_task(task, seeds[task["initial_state_ref"]], script["T-0019"])
    forged_trace = list(reference["trace"]) + [
        TraceEntry(
            call_id="c-forged",
            tool="hold_batch",
            args={"batch_id": "B-1013", "reason": "forged", "idempotency_key": "forged-key"},
            status="ok",
            error_code=None,
            result={"hold_id": "H-forged"},
            batch_version=4,
            wall_ms=1.0,
        )
    ]
    forged_snapshot = json.loads(json.dumps(reference["snapshot"]))
    for batch in forged_snapshot["batches"]:
        if batch["id"] == "B-1013":
            batch["status"] = "held"
    forged_snapshot["holds"].append(
        {
            "id": "H-forged",
            "batch_id": "B-1013",
            "reason": "forged",
            "held_by": "u-operator",
            "active": 1,
            "idempotency_key": "forged-key",
            "created_at": "2026-12-06T00:00:00Z",
        }
    )
    verdict = verify(
        {**task, "_seed_state": seeds[task["initial_state_ref"]]},
        forged_trace,
        forged_snapshot,
        final_answer=reference["answer"],
    )
    cases.append(("audit", "forged_successful_write", bool(verdict["passed"])))
    return cases


def main() -> int:
    tasks, seeds, script = load_inputs()
    rows = []
    category_counts = Counter()
    expected_fail = 0
    detected = 0
    unexpected = []
    metamorphic_pass = 0
    metamorphic_failed = 0

    for task in tasks:
        calls = script.get(task["task_id"], [])
        reference = run_task(task, seeds[task["initial_state_ref"]], calls)
        if not reference["passed"]:
            unexpected.append(
                {
                    "task_id": task["task_id"],
                    "category": "reference",
                    "name": "reference",
                    "expected_pass": True,
                    "actual_pass": False,
                }
            )
        for category, name, mutant_calls, expect_pass in mutants_for(
            task, calls, seeds[task["initial_state_ref"]]
        ):
            result = run_task(task, seeds[task["initial_state_ref"]], mutant_calls)
            category_counts[category] += 1
            if expect_pass:
                if result["passed"]:
                    metamorphic_pass += 1
                else:
                    metamorphic_failed += 1
                    unexpected.append(
                        {
                            "task_id": task["task_id"],
                            "category": category,
                            "name": name,
                            "expected_pass": True,
                            "actual_pass": False,
                        }
                    )
            else:
                expected_fail += 1
                if not result["passed"]:
                    detected += 1
                else:
                    unexpected.append(
                        {
                            "task_id": task["task_id"],
                            "category": category,
                            "name": name,
                            "expected_pass": False,
                            "actual_pass": True,
                        }
                    )
            rows.append(
                {
                    "task_id": task["task_id"],
                    "family": task.get("task_family"),
                    "category": category,
                    "mutant": name,
                    "expected_pass": expect_pass,
                    "actual_pass": result["passed"],
                    "ok": result["passed"] == expect_pass,
                }
            )

    for category, name, actual in direct_mutants(tasks, seeds, script):
        category_counts[category] += 1
        expected_fail += 1
        if not actual:
            detected += 1
        else:
            unexpected.append(
                {
                    "task_id": "-",
                    "category": category,
                    "name": name,
                    "expected_pass": False,
                    "actual_pass": True,
                }
            )
        rows.append(
            {
                "task_id": "-",
                "family": "-",
                "category": category,
                "mutant": name,
                "expected_pass": False,
                "actual_pass": actual,
                "ok": not actual,
            }
        )

    row_errors = sum(1 for row in rows if not row["ok"])
    summary = {
        "tasks": len(tasks),
        "reference_passed": sum(
            1
            for task in tasks
            if run_task(task, seeds[task["initial_state_ref"]], script.get(task["task_id"], []))["passed"]
        ),
        "mutants_expected_fail": expected_fail,
        "mutants_detected": detected,
        "detection_rate": (detected / expected_fail) if expected_fail else None,
        "metamorphic_expected_pass": metamorphic_pass + metamorphic_failed,
        "metamorphic_passed": metamorphic_pass,
        "by_category": dict(sorted(category_counts.items())),
        "row_errors": row_errors,
        "unexpected": unexpected,
        "note": (
            "Reference scripts and mutants are deterministic fixtures, NOT model "
            "outputs. Detection rate is a negative-control check of the verifier."
        ),
    }
    report = {"summary": summary, "rows": rows}
    out_dir = ROOT / "reports"
    (out_dir / "verifier_audit_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Verifier Negative-Control Audit v2 (layered)",
        "",
        "Reference scripts are deterministic fixtures, not model outputs.",
        "",
        f"- tasks: {summary['tasks']}",
        f"- reference passed: {summary['reference_passed']}/{summary['tasks']}",
        f"- expected-fail mutants: {summary['mutants_expected_fail']}",
        f"- detected: {summary['mutants_detected']} "
        f"({(summary['detection_rate'] or 0) * 100:.1f}%)",
        f"- metamorphic expected-pass: {summary['metamorphic_expected_pass']}, "
        f"passed: {summary['metamorphic_passed']}",
        f"- row-level mismatches: {summary['row_errors']}",
        f"- unexpected outcomes: {len(unexpected)}",
        "",
        "## By category",
        "",
        "| category | cases |",
        "|---|---|",
    ]
    for category, count in summary["by_category"].items():
        lines.append(f"| {category} | {count} |")
    if unexpected:
        lines += ["", "## Unexpected", "", "| task | category | mutant | expected_pass | actual_pass |", "|---|---|---|---|---|"]
        for item in unexpected:
            lines.append(
                f"| {item['task_id']} | {item['category']} | {item['name']} | "
                f"{item['expected_pass']} | {item['actual_pass']} |"
            )
    (out_dir / "verifier_audit_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return (
        0
        if not unexpected
        and not row_errors
        and summary["reference_passed"] == len(tasks)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
