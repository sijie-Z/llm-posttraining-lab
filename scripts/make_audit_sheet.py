"""Generate a human audit sheet for the M1 verifier gate (SPEC §11)."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks" / "v0.1"
SEEDS = ROOT / "tasks" / "seed_states"
MANIFEST = json.loads((ROOT / "tasks" / "manifest.json").read_text(encoding="utf-8"))
SCRIPT = json.loads((ROOT / "tasks" / "smoke" / "dev_smoke.json").read_text(encoding="utf-8"))
AUDIT = json.loads((ROOT / "reports" / "verifier_audit.json").read_text(encoding="utf-8"))
AUDIT_BY_ID = {row["task_id"]: row for row in AUDIT["tasks"]}

entries = MANIFEST.get("tasks", MANIFEST)
if isinstance(entries, dict):
    entries = list(entries.values())
SPLIT = {e["task_id"]: e.get("split") for e in entries if isinstance(e, dict)}

lines = [
    "# M1 人工审核表（Verifier 一致率）",
    "",
    "规则（来自 `00_执行计划/门禁与止损.md`）：逐条判断“参考脚本执行后的最终状态是否满足任务要求”。",
    "在“你的判定”列填 `对` 或 `错`；若判错，请写一句原因。",
    "通过条件：抽检 ≥30 条（本表已含全部 30 条），与 Verifier 判定一致率 ≥90%。",
    "",
    "| # | 任务 | family | split | 指令（摘要） | 参考调用 | Verifier | 你的判定 | 备注 |",
    "|---|---|---|---|---|---|---|---|---|",
]
for i, row in enumerate(AUDIT["tasks"], 1):
    task_id = row["task_id"]
    task = json.loads((TASKS / f"{task_id}.json").read_text(encoding="utf-8"))
    instruction = task["instruction"].replace("|", "\|")
    calls = SCRIPT.get(task_id, [])
    call_text = "<br>".join(
        f"{c.get('tool')}({json.dumps(c.get('args') or {}, ensure_ascii=False)})"
        for c in calls
    ) or "（无调用）"
    call_text = call_text.replace("|", "\|")
    verifier = "PASS" if row["reference_passed"] else "FAIL"
    lines.append(
        f"| {i} | {task_id} | {task['task_family']} | {SPLIT.get(task_id)} | {instruction} | {call_text} | {verifier} |  |  |"
    )
lines += ["", "签名/日期：__________", ""]
out = ROOT / "reports" / "human_audit_sheet.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("wrote", out, out.stat().st_size, "bytes")
