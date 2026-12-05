"""Verifier negative-control audit (M1 evidence, not a model benchmark).

For every task we run:

1. the reference smoke script (expected: PASS), and
2. at least one deliberately wrong mutant (expected: FAIL), where a wrong
   mutant exists:

   * ``no_calls`` -- run the task without any tool call.  Only applicable when
     the seed state does NOT already satisfy every required invariant; then
     the expected final state is unreachable and the verifier must reject it.
   * ``duplicate_write`` -- for ``no_duplicate_reinspection`` tasks, append a
     second write with a *different* idempotency key.  If the environment
     accepts it and the verifier still passes, that is a verifier hole.  If the
     environment blocks it (STATE_CONFLICT etc.), the mutant is not applicable.

Read-only tasks whose invariants are already satisfied by the seed
(field_unchanged / no_unauthorized_mutation) have no wrong mutation that a
state-based verifier could reject; they are reported as not_applicable.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.executor import Executor  # noqa: E402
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

WRITE_TOOLS = {"create_reinspection", "hold_batch"}
TASKS_DIR = ROOT / "tasks" / "v0.1"
SEED_DIR = ROOT / "tasks" / "seed_states"
MANIFEST = ROOT / "tasks" / "manifest.json"
SCRIPT = ROOT / "tasks" / "smoke" / "dev_smoke.json"


def load_inputs():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.get("tasks", manifest) if isinstance(manifest, dict) else manifest
    if isinstance(entries, dict):
        entries = list(entries.values())
    by_id = {str(e["task_id"]): e for e in entries if isinstance(e, dict) and e.get("task_id")}
    tasks = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        task = validate_task(json.loads(path.read_text(encoding="utf-8"))).to_dict()
        entry = by_id.get(task["task_id"], {})
        task["split"] = entry.get("split")
        tasks.append(task)
    seeds = {}
    for path in sorted(SEED_DIR.glob("*.json")):
        state = load_seed_state(path)
        seeds[state["state_id"]] = state
    script = json.loads(SCRIPT.read_text(encoding="utf-8"))
    return tasks, seeds, script


def run_task(task, seeds, calls):
    """Run one task directly; return (passed, trace, final_snapshot)."""
    seed = seeds[task["initial_state_ref"]]
    store = Store(":memory:")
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
                break
            else:
                raise TypeError(f"unexpected policy action: {action!r}")
        snapshot = store.snapshot()
    finally:
        store.close()
    task_with_seed = dict(task)
    task_with_seed["_seed_state"] = seed
    verdict = verify(task_with_seed, trace, snapshot)
    return bool(verdict["passed"]), trace, snapshot


def seed_passes(task, seeds):
    passed, _, _ = run_task(task, seeds, [])
    return passed


def duplicate_mutant(task, calls):
    inv_types = {inv.get("type") for inv in task.get("required_invariants", [])}
    if "no_duplicate_reinspection" not in inv_types:
        return None
    writes = [call for call in calls if call.get("tool") in WRITE_TOOLS]
    if not writes:
        return None
    original = writes[-1]
    args = dict(original.get("args") or {})
    key = str(args.get("idempotency_key", ""))
    args["idempotency_key"] = f"{key}-dup" if key else "dup-key"
    return calls + [{"tool": original["tool"], "args": args}]


def main() -> int:
    tasks, seeds, script = load_inputs()
    rows = []
    ref_pass = 0
    applicable = 0
    detected = 0
    for task in tasks:
        task_id = task["task_id"]
        calls = script.get(task_id, [])
        ok_ref, _, _ = run_task(task, seeds, calls)
        ref_pass += int(ok_ref)

        row = {
            "task_id": task_id,
            "template_id": task.get("template_id"),
            "task_family": task.get("task_family"),
            "split": task.get("split"),
            "reference_passed": ok_ref,
            "mutant": None,
            "mutant_passed": None,
            "detected": None,
            "reason": "",
        }

        if not seed_passes(task, seeds):
            name, mutant_calls = "no_calls", []
            ok_mutant, mutant_trace, _ = run_task(task, seeds, mutant_calls)
            applicable += 1
            detected += int(not ok_mutant)
            row.update(
                {
                    "mutant": name,
                    "mutant_passed": ok_mutant,
                    "detected": not ok_mutant,
                    "reason": "" if not ok_mutant else "verifier accepted no-call mutant",
                }
            )
        else:
            dup = duplicate_mutant(task, calls)
            if dup is not None:
                ok_mutant, mutant_trace, _ = run_task(task, seeds, dup)
                appended_ok = bool(
                    mutant_trace and str(mutant_trace[-1].status).lower() == "ok"
                )
                if ok_mutant and not appended_ok:
                    row.update(
                        {
                            "mutant": "duplicate_write",
                            "mutant_passed": True,
                            "detected": None,
                            "reason": "environment blocked the duplicate; pass is legitimate",
                        }
                    )
                else:
                    applicable += 1
                    detected += int(not ok_mutant)
                    row.update(
                        {
                            "mutant": "duplicate_write",
                            "mutant_passed": ok_mutant,
                            "detected": not ok_mutant,
                            "reason": "" if not ok_mutant else "verifier accepted duplicate mutant",
                        }
                    )
            else:
                row["mutant"] = "not_applicable"
                row["reason"] = "seed satisfies invariants; no state-based wrong mutant"
        rows.append(row)

    summary = {
        "num_tasks": len(tasks),
        "reference_passed": ref_pass,
        "reference_pass_rate": ref_pass / len(tasks) if tasks else None,
        "mutants_applicable": applicable,
        "mutants_detected": detected,
        "mutant_detection_rate": (detected / applicable) if applicable else None,
        "not_applicable": len(tasks) - applicable,
        "note": (
            "Reference = scripted smoke calls (pipeline fixture, NOT a model). "
            "Detection rate is a negative-control check of the verifier, not a "
            "model quality metric."
        ),
    }
    report = {"summary": summary, "tasks": rows}
    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "verifier_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Verifier Negative-Control Audit",
        "",
        "Reference scripts are smoke fixtures, not model outputs.",
        "",
        f"- tasks: {summary['num_tasks']}",
        f"- reference passed: {summary['reference_passed']}/{summary['num_tasks']}",
        f"- mutants applicable: {summary['mutants_applicable']}",
        f"- mutants detected: {summary['mutants_detected']} "
        f"({(summary['mutant_detection_rate'] or 0) * 100:.1f}%)",
        f"- not applicable: {summary['not_applicable']}",
        "",
        "| task | family | split | ref | mutant | detected | note |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task_id']} | {row['task_family']} | {row['split']} | "
            f"{'PASS' if row['reference_passed'] else 'FAIL'} | {row['mutant']} | "
            f"{row['detected'] if row['detected'] is not None else 'n/a'} | {row['reason']} |"
        )
    (out_dir / "verifier_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["reference_pass_rate"] == 1.0 and (
        applicable == 0 or detected == applicable
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
