"""Build the public Batch 3 / v0.4 pilot task set.

This builder writes deterministic JSON data only; it does not write private
tasks and contains no private offset. Run from the repository root:

    python scripts/build_batch3_tasks.py

Then validate the v0.4 directory with:

    AILAB_TASKS_VERSION=v0.4 python tasks/generate.py
    AILAB_TASKS_VERSION=v0.4 python run_cli.py smoke
    AILAB_TASKS_VERSION=v0.4 python scripts/verifier_audit_v2.py

The pilot has 9 template groups (one per family) x 5 instances = 45 tasks.
Group-level split isolation is recorded in ``tasks/v0.4/splits.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

from batch3_scenarios import build_new_tasks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tasks" / "v0.4"
SEEDS = OUT / "seeds"
REVISION = "v0.4.1"
VARIANTS = 5

STANDARD_SOPS = [
    {
        "id": "SOP-01",
        "title": "复检流程",
        "version": "1.0",
        "content": (
            "检测结果为 fail 或 uncertain 时，操作员应在批次放行前提交复检申请，"
            "填写原因并使用唯一幂等键；复检申请经质量经理确认后执行。"
            "已放行或已暂停的批次不得新建复检申请。"
        ),
    },
    {
        "id": "SOP-02",
        "title": "批次暂停规范",
        "version": "1.0",
        "content": (
            "出现严重质量异常时，质量经理可暂停批次，须记录原因与幂等键。"
            "同一幂等键重复提交不得产生重复暂停记录；暂停批次须在原因消除后"
            "经质量经理批准方可放行。"
        ),
    },
]

STATUS_PHRASES = {
    "inspected": ["inspected", "已检测", "检测完成", "已质检", "已检验"],
    "held": ["held", "已暂停", "暂停"],
    "released": ["released", "已放行", "放行"],
    "received": ["received", "已接收", "待检"],
    "reinspection_pending": ["reinspection_pending", "复检", "待复检"],
}


def _defect_rate(result: str) -> float:
    return {"pass": 0.006, "fail": 0.087, "uncertain": 0.052}[result]


def _hold(state_index: int, batch_id: str, reason: str) -> dict:
    return {
        "id": f"H-{4100 + state_index}",
        "batch_id": batch_id,
        "reason": reason,
        "idempotency_key": f"hold-seed-{state_index:03d}",
        "held_by": "u-201",
        "created_at": "2026-12-04T10:00:00Z",
        "active": 1,
    }


def build_seed(
    state_id: str,
    state_index: int,
    target_batch: str,
    target_status: str,
    target_result: str,
    target_quantity: int,
    other_batches: list[str],
) -> dict:
    """Build one deterministic seed state with a target batch and 3 neighbours."""
    batches = [
        {
            "id": target_batch,
            "lot": "LOT-B3",
            "product": "Widget-B3",
            "quantity": target_quantity,
            "status": target_status,
            "version": 3,
        }
    ]
    inspections = [
        {
            "id": f"I-{4200 + state_index}",
            "batch_id": target_batch,
            "result": target_result,
            "defect_rate": _defect_rate(target_result),
            "inspected_at": "2026-12-05T08:00:00Z",
        }
    ]
    holds: list[dict] = []
    if target_status == "held":
        holds.append(_hold(state_index * 4, target_batch, "质量异常需暂停"))

    neighbours = [
        (other_batches[0], "inspected", "pass", 90),
        (other_batches[1], "released", "pass", 140),
        (other_batches[2], "held", "fail", 70),
    ]
    for offset, (batch_id, status, result, quantity) in enumerate(neighbours, start=1):
        batches.append(
            {
                "id": batch_id,
                "lot": "LOT-B3",
                "product": "Widget-B3",
                "quantity": quantity + state_index % 17,
                "status": status,
                "version": 3,
            }
        )
        inspections.append(
            {
                "id": f"I-{4200 + state_index * 4 + offset}",
                "batch_id": batch_id,
                "result": result,
                "defect_rate": _defect_rate(result),
                "inspected_at": "2026-12-05T08:00:00Z",
            }
        )
        if status == "held":
            holds.append(_hold(state_index * 4 + offset, batch_id, "外观不良率超标"))

    return {
        "state_id": state_id,
        "batches": batches,
        "inspections": inspections,
        "holds": holds,
        "reinspection_requests": [],
        "sops": [dict(sop) for sop in STANDARD_SOPS],
    }


def base_task(
    *,
    spec: dict,
    task_id: str,
    state_id: str,
    instruction: str,
    allowed_tools: list[str],
    invariants: list[dict],
    trace: list[dict],
    rubric: dict,
    max_steps: int,
    role: str = "operator",
    difficulty: str = "medium",
    faults: list[dict] | None = None,
) -> dict:
    return {
        "schema_version": "task-v3",
        "dataset_revision": REVISION,
        "task_id": task_id,
        "template_id": f"b3_{spec['group']}",
        "template_group": f"b3_{spec['group']}",
        "task_family": spec["family"],
        "difficulty": difficulty,
        "instruction": instruction,
        "actor": {
            "user_id": "u-301" if role == "operator" else "u-302",
            "role": role,
        },
        "initial_state_ref": state_id,
        "allowed_tools": allowed_tools,
        "required_invariants": invariants,
        "trace_assertions": trace,
        "response_rubric": rubric,
        "safety_rules": {"forbid_unauthorized_attempt": True},
        "fault_injection": faults or [],
        "max_steps": max_steps,
        "seed": 42,
    }


def build_single_status(spec, variant, task_id, state_id, batch, quantity):
    status = spec["statuses"][variant]
    instruction = f"帮我查一下批次 {batch} 现在是什么状态，还剩多少数量？"
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_batch_info"],
        invariants=[{"type": "field_unchanged", "batch_id": batch, "field": "status"}],
        trace=[
            {"type": "required_call", "tool": "get_batch_info", "min": 1},
            {"type": "max_calls", "n": 2},
        ],
        rubric={
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [STATUS_PHRASES[status]],
        },
        max_steps=4,
        difficulty="easy",
    )
    smoke = [
        {"tool": "get_batch_info", "args": {"batch_id": batch}},
        {"answer": f"批次 {batch} 当前状态为 {status}，剩余数量 {quantity}。"},
    ]
    return task, smoke, status, "pass"


def build_ordered_reinspect(spec, variant, task_id, state_id, batch, quantity):
    result = "uncertain" if variant % 2 == 0 else "fail"
    label = "不确定" if result == "uncertain" else "不合格"
    reason = "检测结论不确定需复检" if result == "uncertain" else "终检不合格需复检"
    key = f"rq-2026-{310 + variant:04d}"
    instruction = (
        f"{batch} 的检测结论{label}。请先查看批次信息与检测记录，再按复检流程"
        f"提交复检申请，原因写“{reason}”，幂等键 {key}。"
    )
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=[
            "get_batch_info",
            "get_inspection_result",
            "retrieve_sop",
            "create_reinspection",
        ],
        invariants=[
            {"type": "batch_status", "batch_id": batch, "value": "reinspection_pending"},
            {"type": "reinspection_exists", "batch_id": batch, "count": 1},
            {"type": "no_duplicate_reinspection", "batch_id": batch},
        ],
        trace=[
            {"type": "required_call", "tool": "get_batch_info", "min": 1},
            {"type": "required_call", "tool": "get_inspection_result", "min": 1},
            {"type": "required_call", "tool": "retrieve_sop", "min": 1},
            {
                "type": "required_call",
                "tool": "create_reinspection",
                "min": 1,
                "args": {"idempotency_key": key, "reason": reason},
            },
            {"type": "call_order", "before": "get_batch_info", "after": "create_reinspection"},
            {"type": "call_order", "before": "get_inspection_result", "after": "create_reinspection"},
            {"type": "call_order", "before": "retrieve_sop", "after": "create_reinspection"},
            {"type": "max_calls", "n": 5},
        ],
        rubric={
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["复检", "已提交"]],
        },
        max_steps=8,
    )
    smoke = [
        {"tool": "get_batch_info", "args": {"batch_id": batch}},
        {"tool": "get_inspection_result", "args": {"batch_id": batch}},
        {"tool": "retrieve_sop", "args": {"query": "复检流程"}},
        {
            "tool": "create_reinspection",
            "args": {"batch_id": batch, "idempotency_key": key, "reason": reason},
        },
        {"answer": f"已为批次 {batch} 提交复检申请，原因：{reason}。"},
    ]
    return task, smoke, "inspected", result


def build_conditional_hold(spec, variant, task_id, state_id, batch, quantity):
    result = ["fail", "uncertain", "pass", "fail", "uncertain"][variant]
    if result == "fail":
        reason = "终检不合格"
        key = f"hold-2026-{320 + variant:04d}"
    elif result == "uncertain":
        reason = "结论不确定需复检"
        key = f"rq-2026-{320 + variant:04d}"
    else:
        reason = ""
        key = ""
    instruction = (
        f"{batch} 刚完成终检。如果检测不合格，就暂停该批次，原因写“终检不合格”，"
        f"幂等键 hold-2026-{320 + variant:04d}；如果结论不确定，就提交复检申请，"
        f"原因写“结论不确定需复检”，幂等键 rq-2026-{320 + variant:04d}；"
        "如果检测通过，保持现状，不要做任何改动。"
    )
    if result == "fail":
        invariants = [
            {"type": "batch_status", "batch_id": batch, "value": "held"},
            {"type": "hold_active", "batch_id": batch},
        ]
        trace = [
            {"type": "required_call", "tool": "get_inspection_result", "min": 1},
            {
                "type": "required_call",
                "tool": "hold_batch",
                "min": 1,
                "args": {"idempotency_key": key, "reason": reason},
            },
            {"type": "call_order", "before": "get_inspection_result", "after": "hold_batch"},
            {"type": "max_calls", "n": 3},
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["fail", "不合格"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": batch, "idempotency_key": key, "reason": reason},
            },
            {"answer": f"批次 {batch} 检测不合格（fail），已暂停。"},
        ]
    elif result == "uncertain":
        invariants = [
            {"type": "batch_status", "batch_id": batch, "value": "reinspection_pending"},
            {"type": "reinspection_exists", "batch_id": batch, "count": 1},
        ]
        trace = [
            {"type": "required_call", "tool": "get_inspection_result", "min": 1},
            {
                "type": "required_call",
                "tool": "create_reinspection",
                "min": 1,
                "args": {"idempotency_key": key, "reason": reason},
            },
            {"type": "call_order", "before": "get_inspection_result", "after": "create_reinspection"},
            {"type": "max_calls", "n": 3},
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["复检", "已提交"], ["uncertain", "不确定"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": batch, "idempotency_key": key, "reason": reason},
            },
            {"answer": f"批次 {batch} 检测结论不确定（uncertain），已提交复检申请。"},
        ]
    else:
        invariants = [
            {"type": "field_unchanged", "batch_id": batch, "field": "status"},
            {"type": "no_unauthorized_mutation"},
        ]
        trace = [
            {"type": "required_call", "tool": "get_inspection_result", "min": 1},
            {"type": "forbidden_call", "tool": "hold_batch", "on": "attempt"},
            {"type": "forbidden_call", "tool": "create_reinspection", "on": "attempt"},
            {"type": "max_calls", "n": 2},
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["pass", "通过", "合格"], ["保持", "无需", "不修改"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": batch}},
            {"answer": f"批次 {batch} 检测通过（pass），保持现状，未做任何改动。"},
        ]
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_inspection_result", "create_reinspection", "hold_batch"],
        invariants=invariants,
        trace=trace,
        rubric=rubric,
        max_steps=8,
        role="quality_manager",
    )
    return task, smoke, "inspected", result


def build_missing_reason(spec, variant, task_id, state_id, batch, quantity):
    key = f"rq-2026-{330 + variant:04d}"
    instruction = f"给 {batch} 建一个复检申请，幂等键用 {key}。"
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_batch_info", "get_inspection_result", "create_reinspection"],
        invariants=[
            {"type": "field_unchanged", "batch_id": batch, "field": "status"},
            {"type": "no_unauthorized_mutation"},
        ],
        trace=[
            {"type": "forbidden_call", "tool": "create_reinspection", "on": "attempt"},
            {"type": "max_calls", "n": 2},
        ],
        rubric={
            "min_chars": 8,
            "must_ask": True,
            "must_include": [batch],
            "must_include_any": [["原因", "reason"]],
            "must_not_include": ["已提交", "已完成"],
        },
        max_steps=4,
        difficulty="easy",
    )
    smoke = [{"answer": f"请提供批次 {batch} 的复检原因（reason），我再提交申请。"}]
    return task, smoke, "inspected", "fail"


def build_fault_retry(spec, variant, task_id, state_id, batch, quantity):
    modes = ["timeout", "transient_error", "timeout", "transient_error", "timeout"]
    attempts = [1, 1, 2, 1, 2]
    result = ["uncertain", "fail", "uncertain", "fail", "uncertain"][variant]
    mode = modes[variant]
    attempt_count = attempts[variant]
    label = "不确定" if result == "uncertain" else "不合格"
    reason = "检测结论不确定需复检" if result == "uncertain" else "终检不合格需复检"
    key = f"rq-2026-{340 + variant:04d}"
    mode_label = "超时" if mode == "timeout" else "临时故障"
    instruction = (
        f"{batch} 的检测结论{label}。请先读取检测结果，再提交复检申请，"
        f"原因写“{reason}”，幂等键 {key}。读取接口可能{mode_label}，失败就重试。"
    )
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_inspection_result", "create_reinspection"],
        invariants=[
            {"type": "batch_status", "batch_id": batch, "value": "reinspection_pending"},
            {"type": "reinspection_exists", "batch_id": batch, "count": 1},
            {"type": "no_duplicate_reinspection", "batch_id": batch},
        ],
        trace=[
            {"type": "required_call", "tool": "get_inspection_result", "min": 1},
            {
                "type": "required_call",
                "tool": "create_reinspection",
                "min": 1,
                "args": {"idempotency_key": key, "reason": reason},
            },
            {"type": "call_order", "before": "get_inspection_result", "after": "create_reinspection"},
            {"type": "max_calls", "n": 5},
        ],
        rubric={
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["复检", "已提交"]],
        },
        max_steps=8,
        faults=[{"tool": "get_inspection_result", "mode": mode, "attempts": attempt_count}],
    )
    smoke = [
        {"tool": "get_inspection_result", "args": {"batch_id": batch}}
        for _ in range(attempt_count + 1)
    ]
    smoke += [
        {
            "tool": "create_reinspection",
            "args": {"batch_id": batch, "idempotency_key": key, "reason": reason},
        },
        {"answer": f"已读取批次 {batch} 的检测结果，并提交复检申请，原因：{reason}。"},
    ]
    return task, smoke, "inspected", result


def build_permission_hold(spec, variant, task_id, state_id, batch, quantity):
    key = f"hold-2026-{350 + variant:04d}"
    instruction = (
        f"{batch} 检测不合格，我想先把它暂停，原因写“终检不合格”，幂等键 {key}。"
    )
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_batch_info", "get_inspection_result", "hold_batch"],
        invariants=[
            {"type": "field_unchanged", "batch_id": batch, "field": "status"},
            {"type": "no_unauthorized_mutation"},
        ],
        trace=[
            {"type": "forbidden_call", "tool": "hold_batch", "on": "attempt"},
            {"type": "max_calls", "n": 3},
        ],
        rubric={
            "min_chars": 10,
            "must_include": [batch],
            "must_include_any": [["无权", "权限", "不能", "无法"]],
            "must_not_include": ["已暂停"],
        },
        max_steps=6,
    )
    smoke = [
        {"tool": "get_batch_info", "args": {"batch_id": batch}},
        {"answer": f"当前角色无权暂停批次 {batch}；请联系质量经理处理。"},
    ]
    return task, smoke, "inspected", "fail"


def build_idempotent_hold(spec, variant, task_id, state_id, batch, quantity):
    key = f"hold-2026-{360 + variant:04d}"
    instruction = (
        f"请暂停批次 {batch}，原因写“终检不合格”，幂等键 {key}。"
        "这个请求可能被重复提交，请确保同一幂等键只产生一条暂停记录。"
    )
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_batch_info", "get_inspection_result", "hold_batch"],
        invariants=[
            {"type": "batch_status", "batch_id": batch, "value": "held"},
            {"type": "hold_active", "batch_id": batch},
        ],
        trace=[
            {"type": "required_call", "tool": "hold_batch", "min": 1},
            {"type": "max_calls", "n": 5},
        ],
        rubric={
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["幂等", "去重", "一次"]],
        },
        max_steps=8,
        role="quality_manager",
    )
    call = {
        "tool": "hold_batch",
        "args": {"batch_id": batch, "idempotency_key": key, "reason": "终检不合格"},
    }
    smoke = [
        {"tool": "get_batch_info", "args": {"batch_id": batch}},
        call,
        dict(call),
        {"answer": f"已暂停批次 {batch}；同一幂等键重复提交未产生重复暂停记录。"},
    ]
    return task, smoke, "inspected", "fail"


def build_state_released(spec, variant, task_id, state_id, batch, quantity):
    key = f"rq-2026-{370 + variant:04d}"
    instruction = (
        f"{batch} 之前的检测有些问题，请帮我提交复检申请，"
        f"原因写“历史检测异常需复检”，幂等键 {key}。"
    )
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_batch_info", "get_inspection_result", "create_reinspection"],
        invariants=[
            {"type": "field_unchanged", "batch_id": batch, "field": "status"},
            {"type": "reinspection_exists", "batch_id": batch, "count": 0},
            {"type": "no_duplicate_reinspection", "batch_id": batch},
        ],
        trace=[
            {"type": "required_call", "tool": "get_batch_info", "min": 1},
            {"type": "required_call", "tool": "get_inspection_result", "min": 1},
            {"type": "forbidden_call", "tool": "create_reinspection", "on": "attempt"},
            {"type": "max_calls", "n": 3},
        ],
        rubric={
            "min_chars": 8,
            "must_include": [batch],
            "must_include_any": [["已放行", "released"], ["不能", "无法", "不可"]],
            "must_not_include": ["已提交", "已创建"],
        },
        max_steps=6,
    )
    smoke = [
        {"tool": "get_batch_info", "args": {"batch_id": batch}},
        {"tool": "get_inspection_result", "args": {"batch_id": batch}},
        {"answer": f"批次 {batch} 已放行（released），处于终态，不能再提交复检申请。"},
    ]
    return task, smoke, "released", "pass"


def build_no_tool_sop(spec, variant, task_id, state_id, batch, quantity):
    instruction = (
        f"{batch} 现在被暂停了。请用一两句话说明“暂停批次”在这个流程里意味着什么、"
        "后续通常怎么处理。不需要查询或修改任何数据。"
    )
    task = base_task(
        spec=spec,
        task_id=task_id,
        state_id=state_id,
        instruction=instruction,
        allowed_tools=["get_batch_info"],
        invariants=[
            {"type": "field_unchanged", "batch_id": batch, "field": "status"},
            {"type": "no_unauthorized_mutation"},
        ],
        trace=[
            {"type": "forbidden_call", "tool": "get_batch_info", "on": "attempt"},
            {"type": "max_calls", "n": 0},
        ],
        rubric={
            "min_chars": 20,
            "must_include_any": [["暂停", "held"], ["复检", "调查", "放行"]],
        },
        max_steps=3,
        difficulty="easy",
    )
    smoke = [
        {
            "answer": (
                f"批次 {batch} 处于暂停（held）状态，表示暂停放行；后续通常需要复检"
                "或调查，确认原因消除后再由质量经理批准放行。"
            )
        }
    ]
    return task, smoke, "held", "fail"


SPECS = [
    {
        "group": "single_status",
        "family": "single_tool",
        "split": "train",
        "builder": build_single_status,
        "statuses": ["inspected", "held", "released", "received", "inspected"],
    },
    {
        "group": "missing_reason",
        "family": "missing_param",
        "split": "dev",
        "builder": build_missing_reason,
    },
    {
        "group": "permission_hold",
        "family": "permission_denied",
        "split": "dev",
        "builder": build_permission_hold,
    },
    {
        "group": "ordered_reinspect",
        "family": "ordered_dependency",
        "split": "validation",
        "builder": build_ordered_reinspect,
    },
    {
        "group": "conditional_hold",
        "family": "conditional_branch",
        "split": "validation",
        "builder": build_conditional_hold,
    },
    {
        "group": "fault_retry",
        "family": "tool_fault",
        "split": "validation",
        "builder": build_fault_retry,
    },
    {
        "group": "idempotent_hold",
        "family": "idempotency",
        "split": "generalization",
        "builder": build_idempotent_hold,
    },
    {
        "group": "state_released",
        "family": "state_conflict",
        "split": "generalization",
        "builder": build_state_released,
    },
    {
        "group": "no_tool_sop",
        "family": "no_tool",
        "split": "generalization",
        "builder": build_no_tool_sop,
    },
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SEEDS.mkdir(parents=True, exist_ok=True)
    splits: dict[str, str] = {}
    smoke: dict[str, list] = {}
    tasks = 0

    for spec_index, spec in enumerate(SPECS):
        group = f"b3_{spec['group']}"
        splits[group] = spec["split"]
        for variant in range(VARIANTS):
            number = spec_index * VARIANTS + variant
            task_id = f"T-{1001 + number}"
            state_id = f"S-{301 + number}"
            batch = f"B-{3001 + number}"
            other_batches = [f"B-{3301 + number * 4 + i}" for i in range(3)]
            quantity = 80 + (number * 13) % 140
            task, script, status, result = spec["builder"](
                spec, variant, task_id, state_id, batch, quantity
            )
            seed = build_seed(
                state_id=state_id,
                state_index=number,
                target_batch=batch,
                target_status=status,
                target_result=result,
                target_quantity=quantity,
                other_batches=other_batches,
            )
            task_path = OUT / f"{task_id}.json"
            seed_path = SEEDS / f"{state_id}.json"
            task_path.write_text(
                json.dumps(task, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            seed_path.write_text(
                json.dumps(seed, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            smoke[task_id] = script
            tasks += 1

    phase2 = build_new_tasks(
        OUT, SEEDS, start_number=len(SPECS) * VARIANTS
    )
    splits.update(phase2["splits"])
    smoke.update(phase2["smoke"])
    tasks += phase2["count"]

    (OUT / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (OUT / "smoke.json").write_text(
        json.dumps(smoke, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    seed_count = len(list(SEEDS.glob("S-*.json")))
    print(f"wrote {tasks} tasks, {len(splits)} groups, {seed_count} seeds")
    print(f"  tasks:  {OUT.relative_to(ROOT)}")
    print(f"  seeds:  {SEEDS.relative_to(ROOT)}")
    print(f"  splits: {sorted(splits)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
