"""Generate the M1 human-audit pack.

Outputs (all under ``reports/``):

* ``human_audit_sheet.md`` -- transparent reference view (with Verifier verdict);
* ``human_audit_form.csv`` -- blind fill-in form, one row per case;
* ``human_audit_key.json`` -- expected outcomes for the scorer (do not read
  before judging, to avoid anchoring).

The blind form deliberately hides the Verifier verdict, the table (A/B) and the
task id.  The reviewer judges only: does the execution satisfy the instruction?
Fill ``你的判定`` with ``对`` or ``错`` and optionally add a note.  Then run
``python scripts/score_human_audit.py``.

Table A is the 30 reference runs (expected correct); table B is a deterministic
subset of negative-control mutants (expected incorrect).
"""
from __future__ import annotations

import csv
import json
import pathlib
import random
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
SHUFFLE_SEED = 20261206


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


def state_summary(seed, snapshot, batch_ids, sep="<br>"):
    parts = []
    for bid in batch_ids:
        before = next((b["status"] for b in seed["batches"] if b["id"] == bid), "?")
        after_row = next((b for b in snapshot["batches"] if b["id"] == bid), None)
        after = after_row["status"] if after_row else "?"
        holds = sum(
            1 for h in snapshot["holds"] if h["batch_id"] == bid and h.get("active")
        )
        reinsp = sum(
            1 for r in snapshot["reinspection_requests"] if r["batch_id"] == bid
        )
        parts.append(f"{bid}: {before} → {after}; holds {holds}; reinsp {reinsp}")
    return sep.join(parts) or "—"


def calls_summary(trace, sep="<br>"):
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
    return sep.join(parts)


def read_results_summary(trace, sep="<br>"):
    """Compact successful read results so the reviewer can check the answer."""
    parts = []
    for entry in trace:
        if str(entry.status).lower() != "ok":
            continue
        result = entry.result
        if entry.tool == "get_batch_info" and isinstance(result, dict):
            parts.append(
                f"get_batch_info: status={result.get('status')}, "
                f"quantity={result.get('quantity')}"
            )
        elif entry.tool == "get_inspection_result" and isinstance(result, dict):
            inspections = result.get("inspections") or []
            latest = inspections[-1] if inspections else {}
            parts.append(
                f"get_inspection_result: result={latest.get('result')}, "
                f"defect_rate={latest.get('defect_rate')}"
            )
        elif entry.tool == "retrieve_sop" and isinstance(result, dict):
            sops = result.get("sops") or []
            parts.append(f"retrieve_sop: {len(sops)} SOP(s)")
    return sep.join(parts) or "—"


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


def collect_rows(tasks, seeds):
    """Return row dicts for table A and table B."""
    rows = []
    for i, task in enumerate(tasks, 1):
        calls = SCRIPT.get(task["task_id"], [])
        passed, trace, snapshot, final_answer, verdict = run_task(
            task, seeds[task["initial_state_ref"]], calls
        )
        rows.append(
            {
                "table": "A",
                "label": str(i),
                "task_id": task["task_id"],
                "mutant": "",
                "role": (task.get("actor") or {}).get("role", ""),
                "instruction": task["instruction"],
                "state": state_summary(
                    seeds[task["initial_state_ref"]],
                    snapshot,
                    batch_ids_for(task, calls),
                ),
                "calls": calls_summary(trace),
                "tool_return": read_results_summary(trace),
                "answer": final_answer or "",
                "verifier_passed": passed,
                "failed_layers": layer_status(verdict),
            }
        )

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
        rows.append(
            {
                "table": "B",
                "label": str(n_b),
                "task_id": task["task_id"],
                "mutant": name,
                "role": (task.get("actor") or {}).get("role", ""),
                "instruction": task["instruction"],
                "state": state_summary(
                    seeds[task["initial_state_ref"]],
                    snapshot,
                    batch_ids_for(task, mutant_calls),
                ),
                "calls": calls_summary(trace),
                "tool_return": read_results_summary(trace),
                "answer": final_answer or "",
                "verifier_passed": passed,
                "failed_layers": layer_status(verdict),
            }
        )
    return rows


def render_markdown(rows):
    n_a = sum(1 for row in rows if row["table"] == "A")
    n_b = len(rows) - n_a
    lines = [
        "# M1 人工审核表（Verifier 一致率）",
        "",
        "**判定规则**：看“初始 → 最终状态”是否满足该任务指令的要求，**并看最终回答是否与结果一致**（提到关键批次/动作；该澄清时是否提问；拒绝时不得声称已完成）。",
        "满足 = 对；不满足 = 错。若判错，请在备注写一句原因。",
        "",
        "## 先做盲评（用于门禁）",
        "",
        "1. 打开 `reports/human_audit_form.csv`（UTF-8；Excel 打开时选 UTF-8 或直接双击）。",
        "2. 逐行看指令 / 角色 / 初始→最终 / 调用 / 工具返回 / 回答，在“你的判定”填 `对` 或 `错`；备注可选。",
        "3. **不要先打开 `reports/human_audit_key.json`**（里面有预期结果，会锚定判断）。",
        "4. 保存后运行：",
        "",
        "```powershell",
        "cd llm-posttraining-lab",
        "python scripts/score_human_audit.py --reviewer 你的名字",
        "```",
        "",
        "填完后不要再运行 `make_audit_sheet.py`，否则会重新生成表单并覆盖判定。",
        "",
        "- 盲评表不含 Verifier 判定、表 A/B 标签与 task_id；下表是事后透明版，供分歧复盘。",
        f"- 门禁：表 A（{n_a} 条参考执行）一致率 **≥90%**；<85% 触发止损。表 B（{n_b} 条负控制）只作诊断，不参与门禁。",
        "",
        "## 表 A：参考脚本（透明版，含 Verifier 判定）",
        "",
        "| # | 任务 | 角色 | 指令 | 初始 → 最终 | 调用 | 工具返回 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row["table"] != "A":
            continue
        lines.append(
            f"| {row['label']} | {row['task_id']} | {esc(row['role'])} | "
            f"{esc(row['instruction'])} | "
            f"{esc(row['state'])} | {esc(row['calls'])} | {esc(row['tool_return'])} | "
            f"{esc(row['answer'])} | "
            f"{'PASS' if row['verifier_passed'] else 'FAIL'} | {row['failed_layers']} |  |  |"
        )

    lines += [
        "",
        "## 表 B：负控制变异（透明版，含 Verifier 判定）",
        "",
        "| # | 任务 | 角色 | 变异 | 初始 → 最终 | 调用 | 工具返回 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row["table"] != "B":
            continue
        lines.append(
            f"| B{row['label']} | {row['task_id']} | {esc(row['role'])} | "
            f"{esc(row['mutant'])} | {esc(row['state'])} | {esc(row['calls'])} | "
            f"{esc(row['tool_return'])} | {esc(row['answer'])} | "
            f"{'PASS' if row['verifier_passed'] else 'FAIL'} | {row['failed_layers']} |  |  |"
        )

    lines += ["", "审核人/日期：__________", ""]
    return "\n".join(lines)


def write_blind_form(rows):
    order = list(rows)
    random.Random(SHUFFLE_SEED).shuffle(order)
    form_path = ROOT / "reports" / "human_audit_form.csv"
    key_path = ROOT / "reports" / "human_audit_key.json"
    cases = []
    form_rows = []
    for index, row in enumerate(order, 1):
        case_id = f"C{index:02d}"
        form_rows.append(
            {
                "case_id": case_id,
                "角色": row["role"],
                "指令": row["instruction"],
                "初始→最终": row["state"].replace("<br>", "；"),
                "工具调用": row["calls"].replace("<br>", "；"),
                "工具返回": row["tool_return"].replace("<br>", "；"),
                "最终回答": row["answer"],
                "你的判定": "",
                "备注": "",
            }
        )
        cases.append(
            {
                "case_id": case_id,
                "table": row["table"],
                "task_id": row["task_id"],
                "mutant": row["mutant"],
                "expected_pass": row["table"] == "A",
                "verifier_passed": row["verifier_passed"],
                "failed_layers": row["failed_layers"],
            }
        )
    with form_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "角色",
                "指令",
                "初始→最终",
                "工具调用",
                "工具返回",
                "最终回答",
                "你的判定",
                "备注",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(form_rows)
    key = {
        "protocol": "blind verifier audit v1",
        "note": "Do not open before judging; expected outcomes are here.",
        "shuffle_seed": SHUFFLE_SEED,
        "n_cases": len(cases),
        "n_table_a": sum(1 for case in cases if case["table"] == "A"),
        "n_table_b": sum(1 for case in cases if case["table"] == "B"),
        "cases": cases,
    }
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    return form_path, key_path


def main() -> int:
    tasks, seeds = load_inputs()
    rows = collect_rows(tasks, seeds)
    sheet_path = ROOT / "reports" / "human_audit_sheet.md"
    sheet_path.write_text(render_markdown(rows), encoding="utf-8")
    form_path, key_path = write_blind_form(rows)
    n_a = sum(1 for row in rows if row["table"] == "A")
    n_b = len(rows) - n_a
    print(f"wrote {sheet_path} ({sheet_path.stat().st_size} bytes)")
    print(f"wrote {form_path} ({form_path.stat().st_size} bytes)")
    print(f"wrote {key_path} ({key_path.stat().st_size} bytes)")
    print(f"table A={n_a}, table B={n_b}, total={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
