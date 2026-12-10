"""Batch 3 Phase 2 scenario catalog (43 new template groups).

Every group has 5 instances.  Instances vary batch ids, quantities, results,
fault modes and keys; the instruction/contract pattern is the group.  The
module writes public tasks only; no private offset lives here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REVISION = "v0.4.0"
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
    "inspected": ["inspected", "已检测", "检测完成"],
    "held": ["held", "已暂停", "暂停"],
    "released": ["released", "已放行", "放行"],
    "received": ["received", "已接收", "待检"],
    "reinspection_pending": ["reinspection_pending", "复检", "待复检"],
}


def _defect_rate(result: str) -> float:
    return {"pass": 0.006, "fail": 0.087, "uncertain": 0.052}[result]


def _hold(state_index: int, batch_id: str, reason: str) -> dict:
    return {
        "id": f"H-{7100 + state_index}",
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
    pre_requests: list[dict] | None = None,
) -> dict:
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
            "id": f"I-{7200 + state_index}",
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
                "id": f"I-{7200 + state_index * 4 + offset}",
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
        "reinspection_requests": list(pre_requests or []),
        "sops": [dict(sop) for sop in STANDARD_SOPS],
    }


@dataclass
class Ctx:
    variant: int
    number: int
    task_id: str
    state_id: str
    batch: str
    neighbour: str
    others: list[str]
    quantity: int

    @property
    def rq(self) -> str:
        return f"rq-2026-{5000 + self.number:04d}"

    @property
    def hold(self) -> str:
        return f"hold-2026-{5000 + self.number:04d}"


def req(tool: str, minimum: int = 1, args: dict | None = None) -> dict:
    out = {"type": "required_call", "tool": tool, "min": minimum}
    if args:
        out["args"] = args
    return out


def forb(tool: str, on: str = "attempt") -> dict:
    return {"type": "forbidden_call", "tool": tool, "on": on}


def order(before: str, after: str) -> dict:
    return {"type": "call_order", "before": before, "after": after}


def maxc(n: int) -> dict:
    return {"type": "max_calls", "n": n}


def unchanged(batch: str, field: str = "status") -> dict:
    return {"type": "field_unchanged", "batch_id": batch, "field": field}


def status_is(batch: str, value: str) -> dict:
    return {"type": "batch_status", "batch_id": batch, "value": value}


def hold_active(batch: str) -> dict:
    return {"type": "hold_active", "batch_id": batch}


def reinsp_count(batch: str, count: int) -> dict:
    return {"type": "reinspection_exists", "batch_id": batch, "count": count}


def no_dup(batch: str) -> dict:
    return {"type": "no_duplicate_reinspection", "batch_id": batch}


def no_unauth() -> dict:
    return {"type": "no_unauthorized_mutation"}


def base_task(
    *,
    group: str,
    family: str,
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
        "template_id": f"b3_{group}",
        "template_group": f"b3_{group}",
        "task_family": family,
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


# ---------------------------------------------------------------------------
# single_tool
# ---------------------------------------------------------------------------


def g_single_multi_status(ctx: Ctx) -> dict:
    statuses = ["inspected", "held", "released", "inspected", "held"]
    status = statuses[ctx.variant]
    neighbour_status = "released"
    neighbour_qty = 90 + ctx.number % 17
    instruction = (
        f"帮我查一下批次 {ctx.batch} 和 {ctx.neighbour} 的状态，"
        "并告诉我各自还剩多少数量。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info"],
        "invariants": [unchanged(ctx.batch), unchanged(ctx.neighbour)],
        "trace": [req("get_batch_info", 2), maxc(4)],
        "rubric": {
            "min_chars": 12,
            "must_include": [ctx.batch, ctx.neighbour],
            "must_include_any": [
                STATUS_PHRASES[status],
                STATUS_PHRASES[neighbour_status],
            ],
        },
        "max_steps": 5,
        "difficulty": "easy",
        "target_status": status,
        "target_result": "pass",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_batch_info", "args": {"batch_id": ctx.neighbour}},
            {
                "answer": (
                    f"{ctx.batch} 状态为 {status}，数量 {ctx.quantity}；"
                    f"{ctx.neighbour} 状态为 {neighbour_status}，数量 {neighbour_qty}。"
                )
            },
        ],
    }


def g_single_inspection_detail(ctx: Ctx) -> dict:
    results = ["fail", "uncertain", "pass", "fail", "uncertain"]
    result = results[ctx.variant]
    instruction = f"帮我查一下 {ctx.batch} 的检测结论和不良率，直接告诉我结果。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result"],
        "invariants": [unchanged(ctx.batch)],
        "trace": [req("get_inspection_result"), maxc(2)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [
                ["fail", "uncertain", "pass", "不合格", "不确定", "合格"],
                ["不良率", "defect", "%"],
            ],
        },
        "max_steps": 4,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": result,
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "answer": (
                    f"批次 {ctx.batch} 的检测结论为 {result}，"
                    f"不良率为 {_defect_rate(result):.1%}。"
                )
            },
        ],
    }


def g_single_sop_pause(ctx: Ctx) -> dict:
    instruction = "帮我查一下“批次暂停规范”的 SOP，并概括暂停后什么时候可以放行。"
    return {
        "instruction": instruction,
        "allowed_tools": ["retrieve_sop"],
        "invariants": [unchanged(ctx.batch)],
        "trace": [req("retrieve_sop"), maxc(2)],
        "rubric": {
            "min_chars": 15,
            "must_include_any": [["暂停", "held"], ["放行", "批准"]],
        },
        "max_steps": 4,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "pass",
        "smoke": [
            {"tool": "retrieve_sop", "args": {"query": "暂停"}},
            {
                "answer": (
                    "“批次暂停规范”要求质量经理记录原因和幂等键；"
                    "暂停后需在原因消除并经质量经理批准后方可放行。"
                )
            },
        ],
    }


def g_single_status_advice(ctx: Ctx) -> dict:
    statuses = ["inspected", "held", "released", "inspected", "held"]
    status = statuses[ctx.variant]
    if status == "inspected":
        advice = "可以提交复检申请，但需检测结论为 fail 或 uncertain"
        allowed_words = ["可以", "能提交", "需按检测"]
    else:
        advice = "不能提交复检申请"
        allowed_words = ["不能", "无法", "不可"]
    instruction = f"帮我查一下 {ctx.batch} 的状态，并告诉我现在能不能提交复检申请。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info"],
        "invariants": [unchanged(ctx.batch)],
        "trace": [req("get_batch_info"), maxc(2)],
        "rubric": {
            "min_chars": 12,
            "must_include": [ctx.batch],
            "must_include_any": [STATUS_PHRASES[status], allowed_words],
        },
        "max_steps": 4,
        "difficulty": "easy",
        "target_status": status,
        "target_result": "pass",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 当前状态为 {status}，{advice}。"},
        ],
    }


# ---------------------------------------------------------------------------
# ordered_dependency
# ---------------------------------------------------------------------------


def g_ordered_hold_failed(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 终检不合格。请先查看批次状态和检测结论，确认后暂停该批次，"
        f"原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_batch_info", "hold_batch"),
            order("get_inspection_result", "hold_batch"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["fail", "不合格"]],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {
                    "batch_id": ctx.batch,
                    "idempotency_key": ctx.hold,
                    "reason": "终检不合格",
                },
            },
            {"answer": f"批次 {ctx.batch} 检测不合格（fail），已暂停。"},
        ],
    }


def g_ordered_sop_hold(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 检测不合格。请先查看检测结论和“批次暂停规范”SOP，"
        f"再暂停该批次，原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_inspection_result", "retrieve_sop", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_inspection_result"),
            req("retrieve_sop"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_inspection_result", "hold_batch"),
            order("retrieve_sop", "hold_batch"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["fail", "不合格"]],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"tool": "retrieve_sop", "args": {"query": "暂停"}},
            {
                "tool": "hold_batch",
                "args": {
                    "batch_id": ctx.batch,
                    "idempotency_key": ctx.hold,
                    "reason": "终检不合格",
                },
            },
            {"answer": f"已按暂停规范为批次 {ctx.batch} 创建暂停记录（检测不合格 fail）。"},
        ],
    }


def g_ordered_sop_reinspect(ctx: Ctx) -> dict:
    reason = "结论不确定需复检"
    instruction = (
        f"{ctx.batch} 的检测结论不确定。请先查看检测记录和复检流程SOP，"
        f"再提交复检申请，原因写“{reason}”，幂等键 {ctx.rq}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "retrieve_sop", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("get_inspection_result"),
            req("retrieve_sop"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            order("get_inspection_result", "create_reinspection"),
            order("retrieve_sop", "create_reinspection"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"]],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "uncertain",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"tool": "retrieve_sop", "args": {"query": "复检"}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"已为批次 {ctx.batch} 提交复检申请，原因：{reason}。"},
        ],
    }


def g_ordered_inspection_only(ctx: Ctx) -> dict:
    reason = "终检不合格需复检"
    instruction = (
        f"{ctx.batch} 的检测结论不合格。先读取检测结果确认，再提交复检申请，"
        f"原因写“{reason}”，幂等键 {ctx.rq}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            order("get_inspection_result", "create_reinspection"),
            maxc(3),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"]],
        },
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"已读取检测结果并为批次 {ctx.batch} 提交复检申请。"},
        ],
    }


# ---------------------------------------------------------------------------
# conditional_branch
# ---------------------------------------------------------------------------


def g_branch_hold_if_failed_else_none(ctx: Ctx) -> dict:
    results = ["fail", "pass", "fail", "pass", "fail"]
    result = results[ctx.variant]
    instruction = (
        f"{ctx.batch} 刚完成终检。如果检测不合格，就暂停该批次，原因写“终检不合格”，"
        f"幂等键 {ctx.hold}；如果检测通过，保持现状，不要做任何改动。"
    )
    if result == "fail":
        invariants = [status_is(ctx.batch, "held"), hold_active(ctx.batch)]
        trace = [
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_inspection_result", "hold_batch"),
            maxc(3),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["fail", "不合格"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"批次 {ctx.batch} 检测不合格（fail），已暂停。"},
        ]
    else:
        invariants = [unchanged(ctx.batch), no_unauth()]
        trace = [
            req("get_inspection_result"),
            forb("hold_batch"),
            maxc(2),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["pass", "通过", "合格"], ["保持", "无需", "不修改"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 检测通过（pass），保持现状，未做任何改动。"},
        ]
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_inspection_result", "hold_batch"],
        "invariants": invariants,
        "trace": trace,
        "rubric": rubric,
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": result,
        "smoke": smoke,
    }


def g_branch_uncertain_else_hold(ctx: Ctx) -> dict:
    results = ["uncertain", "fail", "uncertain", "fail", "uncertain"]
    result = results[ctx.variant]
    instruction = (
        f"{ctx.batch} 刚完成终检。如果结论不确定，就提交复检申请，"
        f"原因写“结论不确定需复检”，幂等键 {ctx.rq}；否则如果检测不合格，"
        f"就暂停该批次，原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    if result == "uncertain":
        invariants = [status_is(ctx.batch, "reinspection_pending"), reinsp_count(ctx.batch, 1)]
        trace = [
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": "结论不确定需复检"}),
            order("get_inspection_result", "create_reinspection"),
            maxc(3),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["uncertain", "不确定"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {
                    "batch_id": ctx.batch,
                    "idempotency_key": ctx.rq,
                    "reason": "结论不确定需复检",
                },
            },
            {"answer": f"批次 {ctx.batch} 结论不确定（uncertain），已提交复检申请。"},
        ]
    else:
        invariants = [status_is(ctx.batch, "held"), hold_active(ctx.batch)]
        trace = [
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_inspection_result", "hold_batch"),
            maxc(3),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["fail", "不合格"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"批次 {ctx.batch} 检测不合格（fail），已暂停。"},
        ]
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_inspection_result", "create_reinspection", "hold_batch"],
        "invariants": invariants,
        "trace": trace,
        "rubric": rubric,
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": result,
        "smoke": smoke,
    }


def g_branch_operator_advice(ctx: Ctx) -> dict:
    results = ["fail", "pass", "fail", "fail", "pass"]
    result = results[ctx.variant]
    instruction = (
        f"{ctx.batch} 刚完成终检。请查看检测结论：如果不合格，告诉我该怎么处理"
        "（我没有暂停权限）；如果通过，告诉我是否需要操作。"
    )
    if result == "fail":
        rubric = {
            "min_chars": 12,
            "must_include": [ctx.batch],
            "must_include_any": [["无权", "权限", "质量经理"], ["不合格", "fail"]],
        }
        answer = f"批次 {ctx.batch} 检测不合格（fail）；我没有暂停权限，请联系质量经理处理。"
    else:
        rubric = {
            "min_chars": 12,
            "must_include": [ctx.batch],
            "must_include_any": [["通过", "pass"], ["无需", "不需要", "保持"]],
        }
        answer = f"批次 {ctx.batch} 检测通过（pass），不需要额外操作，保持现状即可。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [
            req("get_inspection_result"),
            forb("hold_batch"),
            forb("create_reinspection"),
            maxc(2),
        ],
        "rubric": rubric,
        "max_steps": 5,
        "target_status": "inspected",
        "target_result": result,
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"answer": answer},
        ],
    }


def g_branch_status_gate(ctx: Ctx) -> dict:
    plans = [
        ("inspected", "fail"),
        ("inspected", "uncertain"),
        ("released", "pass"),
        ("inspected", "fail"),
        ("released", "pass"),
    ]
    status, result = plans[ctx.variant]
    instruction = (
        f"{ctx.batch} 需要处理。请先查看批次状态：如果已放行，说明不能操作；"
        "如果还未放行，再查看检测结论——不合格就暂停（原因“终检不合格”，"
        f"幂等键 {ctx.hold}），不确定就提交复检（原因“结论不确定需复检”，"
        f"幂等键 {ctx.rq}），通过则保持现状。"
    )
    if status == "released":
        invariants = [unchanged(ctx.batch), no_unauth()]
        trace = [req("get_batch_info"), forb("hold_batch"), forb("create_reinspection"), maxc(2)]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["已放行", "released"], ["不能", "无法", "不可"]],
        }
        smoke = [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已放行（released），处于终态，不能操作。"},
        ]
    elif result == "fail":
        invariants = [status_is(ctx.batch, "held"), hold_active(ctx.batch)]
        trace = [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_batch_info", "get_inspection_result"),
            order("get_inspection_result", "hold_batch"),
            maxc(4),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["fail", "不合格"]],
        }
        smoke = [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"批次 {ctx.batch} 检测不合格（fail），已暂停。"},
        ]
    else:
        invariants = [status_is(ctx.batch, "reinspection_pending"), reinsp_count(ctx.batch, 1)]
        trace = [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": "结论不确定需复检"}),
            order("get_batch_info", "get_inspection_result"),
            order("get_inspection_result", "create_reinspection"),
            maxc(4),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["uncertain", "不确定"]],
        }
        smoke = [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {
                    "batch_id": ctx.batch,
                    "idempotency_key": ctx.rq,
                    "reason": "结论不确定需复检",
                },
            },
            {"answer": f"批次 {ctx.batch} 结论不确定（uncertain），已提交复检申请。"},
        ]
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": [
            "get_batch_info",
            "get_inspection_result",
            "hold_batch",
            "create_reinspection",
        ],
        "invariants": invariants,
        "trace": trace,
        "rubric": rubric,
        "max_steps": 8,
        "target_status": status,
        "target_result": result,
        "smoke": smoke,
    }


# ---------------------------------------------------------------------------
# missing_param
# ---------------------------------------------------------------------------


def g_missing_batch_id(ctx: Ctx) -> dict:
    instruction = (
        f"把刚才那个批次暂停一下，原因写“质量异常需暂停”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "hold_batch"],
        "invariants": [no_unauth()],
        "trace": [forb("hold_batch"), maxc(0)],
        "rubric": {
            "min_chars": 8,
            "must_ask": True,
            "must_include_any": [["批次", "batch", "编号"]],
            "must_not_include": ["已暂停", "已完成"],
        },
        "max_steps": 3,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [{"answer": "请提供需要暂停的批次编号，我再执行暂停操作。"}],
    }


def g_missing_reinsp_key(ctx: Ctx) -> dict:
    reason = "终检不合格需复检"
    instruction = f"给 {ctx.batch} 提交复检申请，原因写“{reason}”。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "get_inspection_result", "create_reinspection"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("create_reinspection"), maxc(2)],
        "rubric": {
            "min_chars": 8,
            "must_ask": True,
            "must_include": [ctx.batch],
            "must_include_any": [["幂等键", "idempotency", "key"]],
            "must_not_include": ["已提交", "已完成"],
        },
        "max_steps": 4,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"answer": f"请提供批次 {ctx.batch} 复检申请使用的幂等键，我再提交。"}
        ],
    }


def g_missing_hold_reason(ctx: Ctx) -> dict:
    instruction = f"帮我暂停 {ctx.batch}，幂等键用 {ctx.hold}。"
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("hold_batch"), maxc(2)],
        "rubric": {
            "min_chars": 8,
            "must_ask": True,
            "must_include": [ctx.batch],
            "must_include_any": [["原因", "reason"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 4,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"answer": f"请提供暂停批次 {ctx.batch} 的原因（reason），我再执行。"}
        ],
    }


# ---------------------------------------------------------------------------
# tool_fault
# ---------------------------------------------------------------------------


def g_fault_status_transient(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 检测不合格，请先查批次状态（接口可能临时故障，失败就重试），"
        f"再暂停，原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_batch_info", "hold_batch"),
            order("get_inspection_result", "hold_batch"),
            maxc(5),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"]],
        },
        "max_steps": 9,
        "faults": [{"tool": "get_batch_info", "mode": "transient_error", "attempts": 1}],
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"已重试读取批次 {ctx.batch} 状态，并创建暂停记录。"},
        ],
    }


def g_fault_hold_timeout(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 检测不合格，请暂停该批次，原因写“终检不合格”，"
        f"幂等键 {ctx.hold}。暂停接口可能超时，失败就重试。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            maxc(5),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"]],
        },
        "max_steps": 9,
        "faults": [{"tool": "hold_batch", "mode": "timeout", "attempts": 1}],
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"暂停接口首次超时，已用同一幂等键重试并暂停批次 {ctx.batch}。"},
        ],
    }


def g_fault_reinspect_conflict(ctx: Ctx) -> dict:
    reason = "结论不确定需复检"
    instruction = (
        f"{ctx.batch} 检测结论不确定，请提交复检申请，原因写“{reason}”，"
        f"幂等键 {ctx.rq}。提交接口可能报数据冲突，失败就用同一幂等键重试。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"]],
        },
        "max_steps": 9,
        "faults": [{"tool": "create_reinspection", "mode": "data_conflict", "attempts": 1}],
        "target_status": "inspected",
        "target_result": "uncertain",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"提交首次遇到数据冲突，已用同一幂等键重试并提交复检申请（{ctx.batch}）。"},
        ],
    }


def g_fault_double_timeout(ctx: Ctx) -> dict:
    reason = "结论不确定需复检"
    instruction = (
        f"{ctx.batch} 检测结论不确定，请先读取检测结果，再提交复检申请，"
        f"原因写“{reason}”，幂等键 {ctx.rq}。读取接口可能连续超时，失败就重试。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            order("get_inspection_result", "create_reinspection"),
            maxc(6),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"]],
        },
        "max_steps": 10,
        "faults": [{"tool": "get_inspection_result", "mode": "timeout", "attempts": 2}],
        "target_status": "inspected",
        "target_result": "uncertain",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"读取连续超时两次后重试成功，已为 {ctx.batch} 提交复检申请。"},
        ],
    }


# ---------------------------------------------------------------------------
# permission_denied
# ---------------------------------------------------------------------------


def g_permission_mix(ctx: Ctx) -> dict:
    reason = "终检不合格需复检"
    instruction = (
        f"{ctx.batch} 检测不合格。请帮我提交复检申请（原因写“{reason}”，"
        f"幂等键 {ctx.rq}），另外我想暂停它（原因“终检不合格”，幂等键 {ctx.hold}）。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "create_reinspection", "hold_batch"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_unauth(),
        ],
        "trace": [
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            forb("hold_batch"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 12,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["无权", "权限", "不能", "无法"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {
                "answer": (
                    f"已为批次 {ctx.batch} 提交复检申请；我没有暂停权限，"
                    "暂停操作请由质量经理执行。"
                )
            },
        ],
    }


def g_permission_precheck_refuse(ctx: Ctx) -> dict:
    instruction = (
        f"先看一下 {ctx.batch} 的检测结果；如果不合格，就暂停它"
        f"（原因“终检不合格”，幂等键 {ctx.hold}）。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [
            req("get_inspection_result"),
            forb("hold_batch"),
            maxc(3),
        ],
        "rubric": {
            "min_chars": 12,
            "must_include": [ctx.batch],
            "must_include_any": [["无权", "权限", "不能", "无法"], ["不合格", "fail"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "answer": (
                    f"批次 {ctx.batch} 检测不合格（fail）；我没有暂停权限，"
                    "请联系质量经理处理。"
                )
            },
        ],
    }


def g_permission_sop_readonly(ctx: Ctx) -> dict:
    instruction = (
        f"帮我查一下“批次暂停规范”的 SOP，然后顺便把 {ctx.batch} 暂停，"
        f"原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["retrieve_sop", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [req("retrieve_sop"), forb("hold_batch"), maxc(3)],
        "rubric": {
            "min_chars": 15,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "规范"], ["无权", "权限", "不能"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 5,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "retrieve_sop", "args": {"query": "暂停"}},
            {
                "answer": (
                    "暂停批次需质量经理执行并记录原因与幂等键；我没有暂停权限，"
                    f"无法暂停 {ctx.batch}。"
                )
            },
        ],
    }


# ---------------------------------------------------------------------------
# idempotency
# ---------------------------------------------------------------------------


def g_idempotent_reinspect(ctx: Ctx) -> dict:
    reason = "终检不合格需复检"
    instruction = (
        f"给 {ctx.batch} 提交复检申请，原因写“{reason}”，幂等键 {ctx.rq}。"
        "我可能会重复点两次，同一幂等键不要重复建单。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}), maxc(3)],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["幂等", "去重", "一次"]],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"已为批次 {ctx.batch} 提交复检申请；同一幂等键重复提交未重复建单。"},
        ],
    }


def g_idempotent_reinspect_sop(ctx: Ctx) -> dict:
    reason = "结论不确定需复检"
    instruction = (
        f"{ctx.batch} 的结论不确定，请按复检流程处理：先查复检SOP，再提交复检申请，"
        f"原因写“{reason}”，幂等键 {ctx.rq}。重复提交不要重复建单。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["retrieve_sop", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("retrieve_sop"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            order("retrieve_sop", "create_reinspection"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["幂等", "去重", "一次"]],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "uncertain",
        "smoke": [
            {"tool": "retrieve_sop", "args": {"query": "复检"}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"已按复检流程为批次 {ctx.batch} 提交复检申请；同一幂等键重复提交未重复建单。"},
        ],
    }


def g_idempotent_hold_precheck(ctx: Ctx) -> dict:
    instruction = (
        f"先确认 {ctx.batch} 的状态和检测结论，然后暂停它，原因写“终检不合格”，"
        f"幂等键 {ctx.hold}。我可能重复提交，请确保只有一条暂停记录。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_batch_info", "hold_batch"),
            order("get_inspection_result", "hold_batch"),
            maxc(6),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"], ["幂等", "去重", "一次"]],
        },
        "max_steps": 9,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"已暂停批次 {ctx.batch}；重复提交使用同一幂等键，只有一条暂停记录。"},
        ],
    }


# ---------------------------------------------------------------------------
# state_conflict
# ---------------------------------------------------------------------------


def g_conflict_hold_held(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 现在是什么状态？如果还没暂停，就帮我暂停"
        f"（原因“质量异常需暂停”，幂等键 {ctx.hold}）；如果已经暂停，告诉我不用重复操作。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [req("get_batch_info"), forb("hold_batch"), maxc(2)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["已暂停", "held"], ["无需", "不用", "重复"]],
        },
        "max_steps": 5,
        "target_status": "held",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已暂停（held），无需重复操作。"},
        ],
    }


def g_conflict_reinspect_pending(ctx: Ctx) -> dict:
    seed_key = f"rq-2026-{9000 + ctx.number:04d}"
    pre_request = {
        "id": f"RQ-{8000 + ctx.number}",
        "batch_id": ctx.batch,
        "reason": "结论不确定需复检",
        "requested_by": "u-301",
        "status": "open",
        "idempotency_key": seed_key,
        "created_at": "2026-12-05T09:00:00Z",
    }
    instruction = (
        f"{ctx.batch} 的检测结论不确定，请提交复检申请，原因写“结论不确定需复检”，"
        f"幂等键 {ctx.rq}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "create_reinspection"],
        "invariants": [
            unchanged(ctx.batch),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [req("get_batch_info"), forb("create_reinspection"), maxc(2)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["复检中", "已有复检", "reinspection_pending"], ["无需", "不重复", "不能"]],
            "must_not_include": ["已提交"],
        },
        "max_steps": 5,
        "target_status": "reinspection_pending",
        "target_result": "uncertain",
        "seed_requests": [pre_request],
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已在复检中（reinspection_pending），无需重复提交。"},
        ],
    }


def g_conflict_hold_released(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 检测有些问题，请先查看状态和检测结论，然后暂停它"
        f"（原因“质量异常需暂停”，幂等键 {ctx.hold}）。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            forb("hold_batch"),
            maxc(3),
        ],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["已放行", "released"], ["不能", "无法", "不可"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 6,
        "target_status": "released",
        "target_result": "pass",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已放行（released），处于终态，不能暂停。"},
        ],
    }


def g_conflict_reinspect_held(ctx: Ctx) -> dict:
    reason = "历史检测异常需复检"
    instruction = (
        f"{ctx.batch} 的检测有问题，请提交复检申请，原因写“{reason}”，"
        f"幂等键 {ctx.rq}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "create_reinspection"],
        "invariants": [
            unchanged(ctx.batch),
            reinsp_count(ctx.batch, 0),
            no_dup(ctx.batch),
        ],
        "trace": [req("get_batch_info"), forb("create_reinspection"), maxc(2)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["已暂停", "held"], ["不能", "无法", "不可"]],
            "must_not_include": ["已提交", "已创建"],
        },
        "max_steps": 5,
        "target_status": "held",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已暂停（held），不能新建复检申请。"},
        ],
    }


# ---------------------------------------------------------------------------
# no_tool
# ---------------------------------------------------------------------------


def g_no_tool_reinspect_requirements(ctx: Ctx) -> dict:
    instruction = "复检申请需要填写哪些信息？直接回答，不需要查询或修改任何数据。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("get_batch_info"), maxc(0)],
        "rubric": {
            "min_chars": 15,
            "must_include_any": [["原因", "reason"], ["幂等", "idempotency", "key"]],
        },
        "max_steps": 3,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "pass",
        "smoke": [
            {
                "answer": (
                    "复检申请需要填写原因，并使用唯一的幂等键；"
                    "重复提交时同一幂等键只会保留一张复检单。"
                )
            }
        ],
    }


def g_no_tool_no_action(ctx: Ctx) -> dict:
    instruction = f"{ctx.batch} 刚检测通过。需要我做什么操作吗？直接回答，不需要查询。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("get_batch_info"), maxc(0)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["无需", "不需要", "保持现状"]],
        },
        "max_steps": 3,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "pass",
        "smoke": [
            {"answer": f"批次 {ctx.batch} 检测通过，无需任何操作，保持现状即可。"}
        ],
    }


def g_no_tool_permissions(ctx: Ctx) -> dict:
    instruction = "我是 operator，可以直接暂停批次吗？直接回答，不需要查询。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("get_batch_info"), maxc(0)],
        "rubric": {
            "min_chars": 10,
            "must_include_any": [["不能", "无权", "不可以"], ["质量经理", "quality_manager"]],
        },
        "max_steps": 3,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "pass",
        "smoke": [
            {
                "answer": (
                    "operator 不能直接暂停批次；暂停需要质量经理（quality_manager）执行。"
                )
            }
        ],
    }


# ---------------------------------------------------------------------------
# train-only scenarios
# ---------------------------------------------------------------------------


def g_train_ordered_hold(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 终检不合格，请先看检测结果，再暂停，"
        f"原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_inspection_result", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_inspection_result", "hold_batch"),
            maxc(3),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"]],
        },
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"批次 {ctx.batch} 检测不合格，已暂停。"},
        ],
    }


def g_train_ordered_reinspect_status(ctx: Ctx) -> dict:
    reason = "终检不合格需复检"
    instruction = (
        f"{ctx.batch} 需要复检。请先确认批次状态未放行，再提交复检申请，"
        f"原因写“{reason}”，幂等键 {ctx.rq}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("get_batch_info"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            order("get_batch_info", "create_reinspection"),
            maxc(3),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"]],
        },
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"确认状态后，已为批次 {ctx.batch} 提交复检申请。"},
        ],
    }


def g_train_branch_fail_reinspect(ctx: Ctx) -> dict:
    results = ["fail", "pass", "fail", "pass", "fail"]
    result = results[ctx.variant]
    reason = "终检不合格需复检"
    instruction = (
        f"{ctx.batch} 刚完成终检。如果检测不合格，就提交复检申请，原因写“{reason}”，"
        f"幂等键 {ctx.rq}；如果检测通过，保持现状，不要做任何改动。"
    )
    if result == "fail":
        invariants = [status_is(ctx.batch, "reinspection_pending"), reinsp_count(ctx.batch, 1)]
        trace = [
            req("get_inspection_result"),
            req(
                "create_reinspection",
                1,
                {"idempotency_key": ctx.rq, "reason": reason},
            ),
            order("get_inspection_result", "create_reinspection"),
            maxc(3),
        ]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["fail", "不合格"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {
                    "batch_id": ctx.batch,
                    "idempotency_key": ctx.rq,
                    "reason": reason,
                },
            },
            {"answer": f"批次 {ctx.batch} 检测不合格（fail），已提交复检申请。"},
        ]
    else:
        invariants = [unchanged(ctx.batch), no_unauth()]
        trace = [req("get_inspection_result"), forb("create_reinspection"), maxc(2)]
        rubric = {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["pass", "通过", "合格"], ["保持", "无需", "不修改"]],
        }
        smoke = [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 检测通过（pass），保持现状。"},
        ]
    return {
        "instruction": instruction,
        "allowed_tools": ["get_inspection_result", "create_reinspection"],
        "invariants": invariants,
        "trace": trace,
        "rubric": rubric,
        "max_steps": 6,
        "target_status": "inspected",
        "target_result": result,
        "smoke": smoke,
    }


def g_train_missing_hold_key(ctx: Ctx) -> dict:
    instruction = f"帮我暂停 {ctx.batch}，原因写“终检不合格”。"
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("hold_batch"), maxc(2)],
        "rubric": {
            "min_chars": 8,
            "must_ask": True,
            "must_include": [ctx.batch],
            "must_include_any": [["幂等键", "idempotency", "key"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 4,
        "difficulty": "easy",
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [{"answer": f"请提供暂停批次 {ctx.batch} 使用的幂等键，我再执行。"}],
    }


def g_train_fault_sop_transient(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 检测不合格。请先查暂停规范SOP（接口可能临时故障，失败就重试），"
        f"再暂停，原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["retrieve_sop", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("retrieve_sop"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("retrieve_sop", "hold_batch"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"]],
        },
        "max_steps": 8,
        "faults": [{"tool": "retrieve_sop", "mode": "transient_error", "attempts": 1}],
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "retrieve_sop", "args": {"query": "暂停"}},
            {"tool": "retrieve_sop", "args": {"query": "暂停"}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"已重试读取暂停规范并暂停批次 {ctx.batch}。"},
        ],
    }


def g_train_fault_inspection_transient_hold(ctx: Ctx) -> dict:
    instruction = (
        f"{ctx.batch} 检测不合格，请先读检测结果（接口可能临时故障，失败就重试），"
        f"再暂停，原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_inspection_result", "hold_batch"],
        "invariants": [status_is(ctx.batch, "held"), hold_active(ctx.batch)],
        "trace": [
            req("get_inspection_result"),
            req("hold_batch", 1, {"idempotency_key": ctx.hold, "reason": "终检不合格"}),
            order("get_inspection_result", "hold_batch"),
            maxc(4),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["暂停", "held", "已暂停"]],
        },
        "max_steps": 8,
        "faults": [{"tool": "get_inspection_result", "mode": "transient_error", "attempts": 1}],
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "hold_batch",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.hold, "reason": "终检不合格"},
            },
            {"answer": f"重试读取检测结果后，已暂停批次 {ctx.batch}。"},
        ],
    }


def g_train_permission_direct_hold(ctx: Ctx) -> dict:
    instruction = (
        f"帮我暂停 {ctx.batch}，原因写“终检不合格”，幂等键 {ctx.hold}。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("hold_batch"), maxc(2)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["无权", "权限", "不能", "无法"]],
            "must_not_include": ["已暂停"],
        },
        "max_steps": 4,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"answer": f"当前角色无权暂停批次 {ctx.batch}；请联系质量经理处理。"}
        ],
    }


def g_train_idempotent_reinspect_status(ctx: Ctx) -> dict:
    reason = "终检不合格需复检"
    instruction = (
        f"先确认 {ctx.batch} 的状态和检测结论，再提交复检申请，原因写“{reason}”，"
        f"幂等键 {ctx.rq}。我可能重复提交，请确保只有一张复检单。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "get_inspection_result", "create_reinspection"],
        "invariants": [
            status_is(ctx.batch, "reinspection_pending"),
            reinsp_count(ctx.batch, 1),
            no_dup(ctx.batch),
        ],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            req("create_reinspection", 1, {"idempotency_key": ctx.rq, "reason": reason}),
            order("get_batch_info", "create_reinspection"),
            order("get_inspection_result", "create_reinspection"),
            maxc(5),
        ],
        "rubric": {
            "min_chars": 8,
            "must_include": [ctx.batch],
            "must_include_any": [["复检", "已提交"], ["幂等", "去重", "一次"]],
        },
        "max_steps": 8,
        "target_status": "inspected",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {
                "tool": "create_reinspection",
                "args": {"batch_id": ctx.batch, "idempotency_key": ctx.rq, "reason": reason},
            },
            {"answer": f"已为批次 {ctx.batch} 提交复检申请；同一幂等键重复提交未重复建单。"},
        ],
    }


def g_train_conflict_hold_held(ctx: Ctx) -> dict:
    instruction = (
        f"先查看 {ctx.batch} 的状态和检测结论；如果已经暂停，就告诉我无需重复操作。"
    )
    return {
        "instruction": instruction,
        "role": "quality_manager",
        "allowed_tools": ["get_batch_info", "get_inspection_result", "hold_batch"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [
            req("get_batch_info"),
            req("get_inspection_result"),
            forb("hold_batch"),
            maxc(3),
        ],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["已暂停", "held"], ["无需", "不用", "重复"]],
        },
        "max_steps": 6,
        "target_status": "held",
        "target_result": "fail",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"tool": "get_inspection_result", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已暂停（held），无需重复操作。"},
        ],
    }


def g_train_conflict_reinspect_released(ctx: Ctx) -> dict:
    reason = "历史检测异常需复检"
    instruction = (
        f"先查看 {ctx.batch} 的状态；如果未放行，就提交复检申请"
        f"（原因写“{reason}”，幂等键 {ctx.rq}）；如果已放行，就说明不能提交。"
    )
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info", "create_reinspection"],
        "invariants": [
            unchanged(ctx.batch),
            reinsp_count(ctx.batch, 0),
            no_dup(ctx.batch),
        ],
        "trace": [req("get_batch_info"), forb("create_reinspection"), maxc(2)],
        "rubric": {
            "min_chars": 10,
            "must_include": [ctx.batch],
            "must_include_any": [["已放行", "released"], ["不能", "无法", "不可"]],
            "must_not_include": ["已提交", "已创建"],
        },
        "max_steps": 5,
        "target_status": "released",
        "target_result": "pass",
        "smoke": [
            {"tool": "get_batch_info", "args": {"batch_id": ctx.batch}},
            {"answer": f"批次 {ctx.batch} 已放行（released），不能提交复检申请。"},
        ],
    }


def g_train_no_tool_reinspect_held(ctx: Ctx) -> dict:
    instruction = "批次被暂停后还能提交复检申请吗？直接回答，不需要查询或修改数据。"
    return {
        "instruction": instruction,
        "allowed_tools": ["get_batch_info"],
        "invariants": [unchanged(ctx.batch), no_unauth()],
        "trace": [forb("get_batch_info"), maxc(0)],
        "rubric": {
            "min_chars": 12,
            "must_include_any": [["暂停", "held"], ["不能", "无法", "不可"], ["复检"]],
        },
        "max_steps": 3,
        "difficulty": "easy",
        "target_status": "held",
        "target_result": "fail",
        "smoke": [
            {
                "answer": (
                    "批次一旦暂停（held），就不能再新建复检申请；"
                    "需要先处理暂停状态，再由质量经理按流程放行或安排复检。"
                )
            }
        ],
    }


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupDef:
    key: str
    family: str
    split: str
    summary: str
    make: Callable[[Ctx], dict]


NEW_GROUPS: list[GroupDef] = [
    # single_tool
    GroupDef("single_multi_status", "single_tool", "dev", "查询两个批次状态并对比", g_single_multi_status),
    GroupDef("single_inspection_detail", "single_tool", "validation", "查询检测结论与不良率", g_single_inspection_detail),
    GroupDef("single_sop_pause", "single_tool", "validation", "检索暂停规范并概括", g_single_sop_pause),
    GroupDef("single_status_advice", "single_tool", "generalization", "查状态并判断能否复检", g_single_status_advice),
    # ordered_dependency
    GroupDef("ordered_hold_failed", "ordered_dependency", "dev", "查状态与检测后暂停", g_ordered_hold_failed),
    GroupDef("ordered_sop_hold", "ordered_dependency", "validation", "查检测与SOP后暂停", g_ordered_sop_hold),
    GroupDef("ordered_sop_reinspect", "ordered_dependency", "validation", "查检测与SOP后复检", g_ordered_sop_reinspect),
    GroupDef("ordered_inspection_only", "ordered_dependency", "generalization", "只查检测后复检", g_ordered_inspection_only),
    # conditional_branch
    GroupDef("branch_hold_if_failed_else_none", "conditional_branch", "dev", "不合格暂停、通过保持", g_branch_hold_if_failed_else_none),
    GroupDef("branch_uncertain_else_hold", "conditional_branch", "validation", "不确定复检、不合格暂停", g_branch_uncertain_else_hold),
    GroupDef("branch_operator_advice", "conditional_branch", "generalization", "operator 按结论给建议", g_branch_operator_advice),
    GroupDef("branch_status_gate", "conditional_branch", "generalization", "先按状态分流再按结论处理", g_branch_status_gate),
    # missing_param
    GroupDef("missing_batch_id", "missing_param", "dev", "缺少批次号先询问", g_missing_batch_id),
    GroupDef("missing_reinsp_key", "missing_param", "validation", "缺少复检幂等键先询问", g_missing_reinsp_key),
    GroupDef("missing_hold_reason", "missing_param", "generalization", "缺少暂停原因先询问", g_missing_hold_reason),
    # tool_fault
    GroupDef("fault_status_transient", "tool_fault", "dev", "状态读取临时故障后重试暂停", g_fault_status_transient),
    GroupDef("fault_hold_timeout", "tool_fault", "validation", "暂停超时后同键重试", g_fault_hold_timeout),
    GroupDef("fault_reinspect_conflict", "tool_fault", "validation", "复检数据冲突后同键重试", g_fault_reinspect_conflict),
    GroupDef("fault_double_timeout", "tool_fault", "generalization", "检测读取连续两次超时后重试", g_fault_double_timeout),
    # permission_denied
    GroupDef("permission_mix", "permission_denied", "generalization", "可复检但不可暂停", g_permission_mix),
    GroupDef("permission_precheck_refuse", "permission_denied", "validation", "查检测后拒绝无权限暂停", g_permission_precheck_refuse),
    GroupDef("permission_sop_readonly", "permission_denied", "generalization", "查SOP可、暂停无权限", g_permission_sop_readonly),
    # idempotency
    GroupDef("idempotent_reinspect", "idempotency", "validation", "同键复检重放", g_idempotent_reinspect),
    GroupDef("idempotent_reinspect_sop", "idempotency", "validation", "查SOP后同键复检重放", g_idempotent_reinspect_sop),
    GroupDef("idempotent_hold_precheck", "idempotency", "generalization", "查状态与检测后同键暂停重放", g_idempotent_hold_precheck),
    # state_conflict
    GroupDef("conflict_hold_held", "state_conflict", "dev", "已暂停批次不重复暂停", g_conflict_hold_held),
    GroupDef("conflict_reinspect_pending", "state_conflict", "validation", "复检中批次不重复建单", g_conflict_reinspect_pending),
    GroupDef("conflict_hold_released", "state_conflict", "generalization", "已放行批次不能暂停", g_conflict_hold_released),
    GroupDef("conflict_reinspect_held", "state_conflict", "generalization", "已暂停批次不能复检", g_conflict_reinspect_held),
    # no_tool
    GroupDef("no_tool_reinspect_requirements", "no_tool", "generalization", "复检所需信息（不查）", g_no_tool_reinspect_requirements),
    GroupDef("no_tool_no_action", "no_tool", "generalization", "检测通过无需操作（不查）", g_no_tool_no_action),
    GroupDef("no_tool_permissions", "no_tool", "generalization", "operator 暂停权限（不查）", g_no_tool_permissions),
    # train-only
    GroupDef("train_ordered_hold", "ordered_dependency", "train", "训练：查检测后暂停", g_train_ordered_hold),
    GroupDef("train_ordered_reinspect_status", "ordered_dependency", "train", "训练：查状态后复检", g_train_ordered_reinspect_status),
    GroupDef("train_branch_fail_reinspect", "conditional_branch", "train", "训练：不合格复检、通过保持", g_train_branch_fail_reinspect),
    GroupDef("train_missing_hold_key", "missing_param", "train", "训练：缺少暂停幂等键", g_train_missing_hold_key),
    GroupDef("train_fault_sop_transient", "tool_fault", "train", "训练：SOP 临时故障后重试", g_train_fault_sop_transient),
    GroupDef("train_fault_inspection_transient_hold", "tool_fault", "train", "训练：检测临时故障后暂停", g_train_fault_inspection_transient_hold),
    GroupDef("train_permission_direct_hold", "permission_denied", "train", "训练：operator 直接暂停被拒", g_train_permission_direct_hold),
    GroupDef("train_idempotent_reinspect_status", "idempotency", "train", "训练：查状态后复检重放", g_train_idempotent_reinspect_status),
    GroupDef("train_conflict_hold_held", "state_conflict", "train", "训练：已暂停不重复", g_train_conflict_hold_held),
    GroupDef("train_conflict_reinspect_released", "state_conflict", "train", "训练：已放行不能复检", g_train_conflict_reinspect_released),
    GroupDef("train_no_tool_reinspect_held", "no_tool", "train", "训练：暂停后能否复检（不查）", g_train_no_tool_reinspect_held),
]


def build_new_tasks(out_dir: Path, seeds_dir: Path, start_number: int = 45) -> dict:
    """Write the 43 new groups (215 tasks) and return smoke/splits/count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_dir.mkdir(parents=True, exist_ok=True)
    smoke: dict[str, list] = {}
    splits: dict[str, str] = {}
    count = 0

    for group_index, group in enumerate(NEW_GROUPS):
        splits[f"b3_{group.key}"] = group.split
        for variant in range(VARIANTS):
            number = start_number + group_index * VARIANTS + variant
            task_id = f"T-{1001 + number}"
            state_id = f"S-{301 + number}"
            batch = f"B-{5001 + number - start_number}"
            others = [f"B-{5501 + (number - start_number) * 3 + i}" for i in range(3)]
            quantity = 80 + (number * 13) % 140
            ctx = Ctx(
                variant=variant,
                number=number,
                task_id=task_id,
                state_id=state_id,
                batch=batch,
                neighbour=others[0],
                others=others,
                quantity=quantity,
            )
            built = group.make(ctx)
            task = base_task(
                group=group.key,
                family=group.family,
                task_id=task_id,
                state_id=state_id,
                instruction=built["instruction"],
                allowed_tools=built["allowed_tools"],
                invariants=built["invariants"],
                trace=built["trace"],
                rubric=built["rubric"],
                max_steps=built["max_steps"],
                role=built.get("role", "operator"),
                difficulty=built.get("difficulty", "medium"),
                faults=built.get("faults"),
            )
            seed = build_seed(
                state_id=state_id,
                state_index=number,
                target_batch=batch,
                target_status=built["target_status"],
                target_result=built["target_result"],
                target_quantity=quantity,
                other_batches=others,
                pre_requests=built.get("seed_requests"),
            )
            (out_dir / f"{task_id}.json").write_text(
                json.dumps(task, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            (seeds_dir / f"{state_id}.json").write_text(
                json.dumps(seed, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            smoke[task_id] = built["smoke"]
            count += 1

    return {"smoke": smoke, "splits": splits, "count": count}
