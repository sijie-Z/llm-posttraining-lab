"""Generate an enriched human audit sheet for the M1 verifier gate.

Each row shows: instruction, initial -> final state of the batches involved,
the reference call sequence, and the verifier verdict.  Table B adds the
negative-control mutants so the reviewer can also catch false negatives.

Judging rule (printed in the sheet): does the final state satisfy the
instruction? (State-based; natural-language quality is out of scope.)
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

TASKS_DIR = ROOT / "tasks" / "v0.2"
SEED_DIR = ROOT / "tasks" / "seed_states"
MANIFEST = json.loads((ROOT / "tasks" / "manifest.json").read_text(encoding="utf-8"))
SCRIPT = json.loads((ROOT / "tasks" / "smoke" / "dev_smoke.json").read_text(encoding="utf-8"))
WRITE_TOOLS = {"create_reinspection", "hold_batch"}


def load_inputs():
    entries = MANIFEST.get("tasks", MANIFEST)
    if isinstance(entries, dict):
        entries = list(entries.values())
    split = {e["task_id"]: e.get("split") for e in entries if isinstance(e, dict)}
    tasks = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        task = validate_task(json.loads(path.read_text(encoding="utf-8"))).to_dict()
        task["split"] = split.get(task["task_id"])
        tasks.append(task)
    seeds = {}
    for path in sorted(SEED_DIR.glob("*.json")):
        state = load_seed_state(path)
        seeds[state["state_id"]] = state
    return tasks, seeds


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
    return bool(verdict["passed"]), trace, snapshot, final_answer, verdict


def layer_status(verdict):
    layers = verdict.get("layers") or {}
    labels = []
    for name in ("state", "trace", "safety", "response"):
        passed = (layers.get(name) or {}).get("passed")
        if passed is False:
            labels.append(name)
    return ",".join(labels) or "-"


def batch_ids_for(task, calls):
    ids: list[str] = []
    for inv in task.get("required_invariants", []):
        bid = inv.get("batch_id")
        if bid and bid not in ids:
            ids.append(bid)
    for call in calls:
        bid = (call.get("args") or {}).get("batch_id")
        if bid and bid not in ids:
            ids.append(bid)
    return ids


def state_summary(seed, snapshot, batch_ids):
    parts = []
    for bid in batch_ids:
        before = next((b["status"] for b in seed["batches"] if b["id"] == bid), "?")
        after_row = next((b for b in snapshot["batches"] if b["id"] == bid), None)
        after = after_row["status"] if after_row else "?"
        holds = sum(
            1
            for h in snapshot["holds"]
            if h["batch_id"] == bid and h.get("active")
        )
        reinsp = sum(
            1 for r in snapshot["reinspection_requests"] if r["batch_id"] == bid
        )
        parts.append(f"{bid}: {before} → {after}; holds {holds}; reinsp {reinsp}")
    return "<br>".join(parts) or "—"


def calls_summary(trace):
    if not trace:
        return "（无调用）"
    parts = []
    for entry in trace:
        args = entry.args or {}
        arg_text = ", ".join(f"{k}={v}" for k, v in args.items())
        if str(entry.status).lower() == "ok":
            parts.append(f"{entry.tool}({arg_text})")
        else:
            parts.append(f"{entry.tool}({arg_text}) ✗{entry.error_code}")
    return "<br>".join(parts)


def esc(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def seed_passes(task, seeds):
    """Whether the seed state alone satisfies the state layer (not the answer)."""
    _, _, _, _, verdict = run_task(task, seeds[task["initial_state_ref"]], [])
    return bool((verdict.get("layers") or {}).get("state", {}).get("passed"))


def split_script(calls):
    tools = [entry for entry in calls if "tool" in entry]
    answers = [entry for entry in calls if "answer" in entry]
    return tools, answers


def duplicate_mutant(task, calls):
    inv_types = {inv.get("type") for inv in task.get("required_invariants", [])}
    if "no_duplicate_reinspection" not in inv_types:
        return None
    tools, answers = split_script(calls)
    writes = [c for c in tools if c.get("tool") in WRITE_TOOLS]
    if not writes:
        return None
    original = writes[-1]
    args = dict(original.get("args") or {})
    key = str(args.get("idempotency_key", ""))
    args["idempotency_key"] = f"{key}-dup" if key else "dup-key"
    return tools + [{"tool": original["tool"], "args": args}] + answers


def main() -> int:
    tasks, seeds = load_inputs()
    lines = [
        "# M1 人工审核表（Verifier 一致率）",
        "",
        "**判定规则**：看“初始 → 最终状态”是否满足该任务指令的要求，**并看最终回答是否与结果一致**（提到关键批次/动作；该澄清时是否提问；拒绝时不得声称已完成）。",
        "满足 = 对；不满足 = 错。若判错，请在备注写一句原因。",
        "",
        "- 表 A（30 条参考脚本）：预期全部“对”。",
        "- 表 B（负控制变异）：预期全部“错”（错误执行应被 Verifier 拒绝）。",
        "- 门禁：表 A 一致率 ≥90%（表 B 建议一并做，用于发现 Verifier 漏判）。",
        "- no_tool / missing_param / permission_denied / state_conflict 类任务，状态不变 + 回答正确（解释/澄清/拒绝）才是正确答案。",
        "",
        "## 表 A：参考脚本（预期 PASS）",
        "",
        "| # | 任务 | 指令 | 初始 → 最终 | 调用 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows_a = []
    for i, task in enumerate(tasks, 1):
        calls = SCRIPT.get(task["task_id"], [])
        passed, trace, snapshot, final_answer, verdict = run_task(
            task, seeds[task["initial_state_ref"]], calls
        )
        rows_a.append(
            (
                task,
                i,
                calls,
                passed,
                trace,
                state_summary(
                    seeds[task["initial_state_ref"]],
                    snapshot,
                    batch_ids_for(task, calls),
                ),
            )
        )
        lines.append(
            f"| {i} | {task['task_id']} | {esc(task['instruction'])} | "
            f"{esc(state_summary(seeds[task['initial_state_ref']], snapshot, batch_ids_for(task, calls)))} | "
            f"{esc(calls_summary(trace))} | {esc(final_answer or '')} | "
            f"{'PASS' if passed else 'FAIL'} | {layer_status(verdict)} |  |  |"
        )

    lines += [
        "",
        "## 表 B：负控制变异（预期 FAIL）",
        "",
        "| # | 任务 | 变异 | 初始 → 最终 | 调用 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    n_b = 0
    for task in tasks:
        calls = SCRIPT.get(task["task_id"], [])
        mutant = None
        if not seed_passes(task, seeds):
            mutant = ("无任何调用", [])
        else:
            dup = duplicate_mutant(task, calls)
            if dup is not None:
                passed, trace, _, _, _ = run_task(
                    task, seeds[task["initial_state_ref"]], dup
                )
                appended_ok = bool(trace and str(trace[-1].status).lower() == "ok")
                if not (passed and not appended_ok):
                    mutant = ("重复写入（新幂等键）", dup)
        if mutant is None:
            continue
        name, mutant_calls = mutant
        passed, trace, snapshot, final_answer, verdict = run_task(
            task, seeds[task["initial_state_ref"]], mutant_calls
        )
        n_b += 1
        lines.append(
            f"| B{n_b} | {task['task_id']} | {esc(name)} | "
            f"{esc(state_summary(seeds[task['initial_state_ref']], snapshot, batch_ids_for(task, mutant_calls)))} | "
            f"{esc(calls_summary(trace))} | {esc(final_answer or '')} | "
            f"{'PASS' if passed else 'FAIL'} | {layer_status(verdict)} |  |  |"
        )

    lines += ["", "审核人/日期：__________", ""]
    out = ROOT / "reports" / "human_audit_sheet.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes); table A={len(rows_a)}, table B={n_b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
