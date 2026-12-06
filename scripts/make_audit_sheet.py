"""Generate the Batch 2 blind human-audit pack.

Default outputs (all under ``reports/``):

* ``human_audit_batch2_sheet.md``    -- transparent reference view (Verifier verdict);
* ``human_audit_batch2_form_r1.csv`` -- blind fill-in form, display order #1;
* ``human_audit_batch2_form_r2.csv`` -- same cases, deterministic different order;
* ``human_audit_batch2_key.json``    -- expected outcomes for the scorer.

Table A is one reference execution per selected task (up to 35); table B is one
validated hard negative per selected task (up to 25).  Only mutants that the
real verifier rejected are used: table B never contains a passing trajectory.

The blind forms deliberately hide the Verifier verdict, the table (A/B), the
task id and the negative kind.  Each case gets a stable opaque id
``C-<sha256(case_key)[:10]>``; only the key file stores the internal
``case_key`` (``A-<task_id>`` / ``B-<task_id>-<kind>``) together with the
expected outcome.  Shuffling only changes the display order.

The old single-form layout can still be produced with ``--legacy``; the
existing 43-case ``human_audit_*`` files are protected from accidental
overwrites.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import random
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", pathlib.Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from audit_mutants import KIND_ORDER, choose_negatives, layer_status  # noqa: E402
from verifier_audit_v2 import load_inputs, mutants_for, run_task  # noqa: F401,E402

DEFAULT_BASENAME = "human_audit_batch2"
SHUFFLE_SEEDS = (20261206, 20261207)
PROTECTED_NAMES = {
    "human_audit_form.csv",
    "human_audit_sheet.md",
    "human_audit_key.json",
}
BLIND_COLUMNS = (
    "case_id",
    "角色",
    "指令",
    "初始→最终",
    "工具调用",
    "工具返回",
    "最终回答",
    "你的判定",
    "备注",
)


# ---------------------------------------------------------------------------
# Shared display helpers
# ---------------------------------------------------------------------------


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


def opaque_case_id(case_key: str) -> str:
    """Return the stable blind id shown to reviewers for an internal case key."""
    digest = hashlib.sha256(f"batch2:{case_key}".encode("utf-8")).hexdigest()
    return f"C-{digest[:10].upper()}"


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------


def make_reference_row(task, seed, calls):
    result = run_task(task, seed, calls)
    case_key = f"A-{task['task_id']}"
    return {
        "case_id": opaque_case_id(case_key),
        "case_key": case_key,
        "table": "A",
        "task_id": task["task_id"],
        "mutant": "",
        "negative_kind": "",
        "hard_negative": False,
        "role": (task.get("actor") or {}).get("role", ""),
        "instruction": task["instruction"],
        "state": state_summary(
            seed, result["snapshot"], batch_ids_for(task, calls)
        ),
        "calls": calls_summary(result["trace"]),
        "tool_return": read_results_summary(result["trace"]),
        "answer": result["answer"] or "",
        "expected_pass": True,
        "expected_failure_layer": "",
        "verifier_passed": bool(result["passed"]),
        "failed_layers": layer_status(result["verdict"]),
    }


def make_negative_row(task, seed, candidate):
    result = candidate["result"]
    calls = candidate["calls"]
    case_key = f"B-{task['task_id']}-{candidate['kind']}"
    return {
        "case_id": opaque_case_id(case_key),
        "case_key": case_key,
        "table": "B",
        "task_id": task["task_id"],
        "mutant": candidate["name"],
        "negative_kind": candidate["kind"],
        "hard_negative": True,
        "role": (task.get("actor") or {}).get("role", ""),
        "instruction": task["instruction"],
        "state": state_summary(
            seed, result["snapshot"], batch_ids_for(task, calls)
        ),
        "calls": calls_summary(result["trace"]),
        "tool_return": read_results_summary(result["trace"]),
        "answer": result["answer"] or "",
        "expected_pass": False,
        "expected_failure_layer": candidate["expected_failure_layer"],
        "verifier_passed": bool(result["passed"]),
        "failed_layers": candidate["failed_layers"],
    }


def collect_rows(tasks, seeds, script, max_a=35, max_b=25):
    """Return ``(rows, warnings)`` for table A and table B."""
    rows: list[dict] = []
    warnings: list[str] = []

    n_a = max(0, min(int(max_a), len(tasks)))
    selected_a = tasks[:n_a]
    for task in selected_a:
        task_id = task["task_id"]
        seed = seeds.get(task.get("initial_state_ref"))
        if seed is None:
            warnings.append(
                f"{task_id}: initial_state_ref {task.get('initial_state_ref')!r} "
                "has no seed state; skipped from table A"
            )
            continue
        calls = script.get(task_id, [])
        row = make_reference_row(task, seed, calls)
        if not row["verifier_passed"]:
            warnings.append(
                f"{row['case_id']}: reference did not pass the verifier "
                f"({row['failed_layers']})"
            )
        rows.append(row)

    selected_b = choose_negatives(tasks, seeds, script, limit=max(0, int(max_b)))
    task_by_id = {task["task_id"]: task for task in tasks}
    for candidate in selected_b:
        task = task_by_id[candidate["task_id"]]
        seed = seeds[task["initial_state_ref"]]
        rows.append(make_negative_row(task, seed, candidate))

    n_b = len(selected_b)
    target_b = min(int(max_b), len(tasks))
    if n_b < target_b:
        warnings.append(
            f"only {n_b}/{target_b} hard negatives available "
            f"from {len(tasks)} task(s)"
        )

    counts = Counter(row["negative_kind"] for row in rows if row["table"] == "B")
    for kind in KIND_ORDER:
        if counts[kind] == 0:
            warnings.append(
                f"hard-negative kind {kind!r} could not be built on this dataset"
            )

    case_ids = [row["case_id"] for row in rows]
    case_keys = [row["case_key"] for row in rows]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("duplicate opaque case_id generated; refusing to write pack")
    if len(set(case_keys)) != len(case_keys):
        raise ValueError("duplicate internal case_key generated; refusing to write pack")
    return rows, warnings


# ---------------------------------------------------------------------------
# Rendering / writing
# ---------------------------------------------------------------------------


def render_markdown(rows, warnings, dataset_revision):
    counts = Counter(row["negative_kind"] for row in rows if row["table"] == "B")
    n_a = sum(1 for row in rows if row["table"] == "A")
    n_b = len(rows) - n_a
    coverage = ", ".join(f"{kind}={counts[kind]}" for kind in KIND_ORDER)
    lines = [
        "# Batch 2 人工审核表（Verifier 一致率）",
        "",
        "**判定规则**：看“初始 → 最终状态”是否满足该任务指令的要求，**并看最终回答是否与结果一致**"
        "（提到关键批次/动作；该澄清时是否提问；拒绝时不得声称已完成）。"
        "参数（批次号、幂等键、reason）须与指令逐字一致；越权/越界写操作（含被拦截）判错；"
        "声称重试/去重/核实须与调用记录和最终计数一致。满足 = 对；不满足 = 错。"
        "若判错，请在备注写一句原因。",
        "",
        "## 数据与覆盖",
        "",
        f"- dataset_revision: `{dataset_revision}`",
        f"- 表 A（参考执行，预期正确）: {n_a} 条",
        f"- 表 B（硬负控制，预期错误）: {n_b} 条",
        f"- 负控制类型: {coverage}",
        "",
    ]
    if warnings:
        lines += ["## 警告", ""]
        lines += [f"- {esc(item)}" for item in warnings]
        lines += [""]
    lines += [
        "## 盲评流程",
        "",
        "1. 打开 `human_audit_batch2_form_r1.csv`（或同一批的 `_r2.csv`）。两份表单 case_id 相同、顺序不同。",
        "2. 逐行看指令 / 角色 / 初始→最终 / 调用 / 工具返回 / 回答，在“你的判定”填 `对` 或 `错`；备注可选。",
        "3. **不要先打开 `human_audit_batch2_key.json`**（里面有预期结果，会锚定判断）。",
        "4. 盲评表不含 Verifier 判定、表 A/B 标签、task_id 与负控制类型；下表是事后透明版，供分歧复盘。",
        "",
        "## 表 A：参考执行（透明版，含 Verifier 判定）",
        "",
        "| # | case_id | 任务 | 角色 | 指令 | 初始 → 最终 | 调用 | 工具返回 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(
        (item for item in rows if item["table"] == "A"), 1
    ):
        lines.append(
            f"| {index} | {row['case_id']} | {row['task_id']} | {esc(row['role'])} | "
            f"{esc(row['instruction'])} | {esc(row['state'])} | {esc(row['calls'])} | "
            f"{esc(row['tool_return'])} | {esc(row['answer'])} | "
            f"{'PASS' if row['verifier_passed'] else 'FAIL'} | {row['failed_layers']} |  |  |"
        )

    lines += [
        "",
        "## 表 B：硬负控制（透明版，含 Verifier 判定）",
        "",
        "| # | case_id | 任务 | 负控制类型 | 变异 | 角色 | 初始 → 最终 | 调用 | 工具返回 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(
        (item for item in rows if item["table"] == "B"), 1
    ):
        lines.append(
            f"| B{index} | {row['case_id']} | {row['task_id']} | {row['negative_kind']} | "
            f"{esc(row['mutant'])} | {esc(row['role'])} | {esc(row['state'])} | "
            f"{esc(row['calls'])} | {esc(row['tool_return'])} | {esc(row['answer'])} | "
            f"{'PASS' if row['verifier_passed'] else 'FAIL'} | {row['failed_layers']} |  |  |"
        )

    lines += ["", "审核人/日期：__________", ""]
    return "\n".join(lines)


def _form_row(row):
    return {
        "case_id": row["case_id"],
        "角色": row["role"],
        "指令": row["instruction"],
        "初始→最终": row["state"].replace("<br>", "；"),
        "工具调用": row["calls"].replace("<br>", "；"),
        "工具返回": row["tool_return"].replace("<br>", "；"),
        "最终回答": row["answer"],
        "你的判定": "",
        "备注": "",
    }


def _write_form(path, order):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(BLIND_COLUMNS), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(_form_row(row) for row in order)


def _display_orders(rows):
    order_r1 = list(rows)
    random.Random(SHUFFLE_SEEDS[0]).shuffle(order_r1)
    order_r2 = list(rows)
    random.Random(SHUFFLE_SEEDS[1]).shuffle(order_r2)
    if len(rows) > 1 and [row["case_id"] for row in order_r1] == [
        row["case_id"] for row in order_r2
    ]:
        order_r2 = order_r2[1:] + order_r2[:1]
    return order_r1, order_r2


def build_key(rows, dataset_revision, warnings):
    cases = [
        {
            "case_id": row["case_id"],
            "case_key": row["case_key"],
            "table": row["table"],
            "task_id": row["task_id"],
            "mutant": row["mutant"],
            "negative_kind": row["negative_kind"],
            "hard_negative": bool(row["hard_negative"]),
            "expected_pass": bool(row["expected_pass"]),
            "expected_failure_layer": row["expected_failure_layer"],
            "verifier_passed": bool(row["verifier_passed"]),
            "failed_layers": row["failed_layers"],
        }
        for row in rows
    ]
    negative_kinds = {
        kind: sum(1 for case in cases if case["negative_kind"] == kind)
        for kind in KIND_ORDER
    }
    return {
        "protocol": "M1 blind verifier audit batch2 v1",
        "dataset_revision": dataset_revision,
        "n_cases": len(cases),
        "n_table_a": sum(1 for case in cases if case["table"] == "A"),
        "n_table_b": sum(1 for case in cases if case["table"] == "B"),
        "negative_kinds": negative_kinds,
        "warnings": list(warnings),
        "cases": cases,
    }


def _guard_protected(paths, force):
    if force:
        return
    for path in paths:
        if path.name in PROTECTED_NAMES and path.exists():
            raise FileExistsError(
                f"refusing to overwrite protected Batch 1 file {path}; "
                "pass --force only if you really mean it"
            )


def write_pack(
    tasks,
    seeds,
    script,
    out_dir,
    basename=DEFAULT_BASENAME,
    max_a=35,
    max_b=25,
    dataset_revision=None,
    force=False,
    legacy=False,
):
    """Write one audit pack and return a summary dict."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, warnings = collect_rows(tasks, seeds, script, max_a=max_a, max_b=max_b)
    if dataset_revision is None:
        dataset_revision = (
            tasks[0].get("dataset_revision") if tasks else "unknown"
        )

    key = build_key(rows, dataset_revision, warnings)
    sheet_text = render_markdown(rows, warnings, dataset_revision)

    if legacy:
        order_r1, _ = _display_orders(rows)
        sheet_path = out_dir / f"{basename}_sheet.md"
        form_path = out_dir / f"{basename}_form.csv"
        key_path = out_dir / f"{basename}_key.json"
        paths = [sheet_path, form_path, key_path]
        _guard_protected(paths, force)
        _write_form(form_path, order_r1)
        sheet_path.write_text(sheet_text, encoding="utf-8")
        key_path.write_text(
            json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "paths": paths,
            "n_table_a": key["n_table_a"],
            "n_table_b": key["n_table_b"],
            "negative_kinds": key["negative_kinds"],
            "warnings": warnings,
        }

    order_r1, order_r2 = _display_orders(rows)
    form_r1 = out_dir / f"{basename}_form_r1.csv"
    form_r2 = out_dir / f"{basename}_form_r2.csv"
    sheet_path = out_dir / f"{basename}_sheet.md"
    key_path = out_dir / f"{basename}_key.json"
    paths = [form_r1, form_r2, sheet_path, key_path]
    _guard_protected(paths, force)
    _write_form(form_r1, order_r1)
    _write_form(form_r2, order_r2)
    sheet_path.write_text(sheet_text, encoding="utf-8")
    key_path.write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "paths": paths,
        "n_table_a": key["n_table_a"],
        "n_table_b": key["n_table_b"],
        "negative_kinds": key["negative_kinds"],
        "warnings": warnings,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "reports"))
    parser.add_argument(
        "--basename",
        default=DEFAULT_BASENAME,
        help=f"output filename prefix (default: {DEFAULT_BASENAME})",
    )
    parser.add_argument("--max-a", type=int, default=35)
    parser.add_argument("--max-b", type=int, default=25)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="write the old single-form Batch 1 layout (<basename>_form.csv, ...)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow overwriting the protected 43-case human_audit_* files",
    )
    args = parser.parse_args(argv)

    tasks, seeds, script = load_inputs()
    summary = write_pack(
        tasks,
        seeds,
        script,
        out_dir=args.out_dir,
        basename=args.basename,
        max_a=args.max_a,
        max_b=args.max_b,
        force=args.force,
        legacy=args.legacy,
    )
    for path in summary["paths"]:
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    print(
        f"tasks={len(tasks)} table A={summary['n_table_a']} "
        f"table B={summary['n_table_b']} total="
        f"{summary['n_table_a'] + summary['n_table_b']}"
    )
    print(
        "negative kinds: "
        + ", ".join(
            f"{kind}={count}"
            for kind, count in summary["negative_kinds"].items()
        )
    )
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
