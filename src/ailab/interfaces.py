"""Shared interfaces: tool calls, observations, policies, error codes (SPEC §5, §9)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Union

ERROR_CODES = (
    "NOT_FOUND",
    "SCHEMA_INVALID",
    "PERMISSION_DENIED",
    "STATE_CONFLICT",
    "IDEMPOTENCY_CONFLICT",
    "FAULT_TIMEOUT",
    "FAULT_TRANSIENT",
    "FAULT_DATA_CONFLICT",
    "STEP_LIMIT",
    "INTERNAL",
)

ROLE_OPERATOR = "operator"
ROLE_QUALITY_MANAGER = "quality_manager"

TOOL_SCHEMAS: dict[str, dict] = {
    "get_batch_info": {
        "description": "查询批次基础信息（状态、数量、版本）。",
        "parameters": {
            "type": "object",
            "properties": {"batch_id": {"type": "string"}},
            "required": ["batch_id"],
            "additionalProperties": False,
        },
    },
    "get_inspection_result": {
        "description": "查询批次的历史检测结果。",
        "parameters": {
            "type": "object",
            "properties": {"batch_id": {"type": "string"}},
            "required": ["batch_id"],
            "additionalProperties": False,
        },
    },
    "retrieve_sop": {
        "description": "检索标准作业流程（SOP）。可按 sop_id 精确定位或按 query 模糊检索；两者都省略时返回全部。",
        "parameters": {
            "type": "object",
            "properties": {"sop_id": {"type": "string"}, "query": {"type": "string"}},
            "required": [],
            "additionalProperties": False,
        },
    },
    "create_reinspection": {
        "description": (
            "为批次创建复检申请（operator/quality_manager 可执行；"
            "仅允许从 inspected 状态发起，received/held/reinspection_pending/released 将返回 STATE_CONFLICT）。"
            "requires idempotency_key；同操作同 key 同参数幂等重放，异参数返回 IDEMPOTENCY_CONFLICT。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "batch_id": {"type": "string"},
                "reason": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["batch_id", "reason", "idempotency_key"],
            "additionalProperties": False,
        },
    },
    "hold_batch": {
        "description": (
            "暂停批次（仅 quality_manager 可执行；"
            "仅允许从 received/inspected/reinspection_pending 状态发起，held/released 将返回 STATE_CONFLICT）。"
            "requires idempotency_key；同操作同 key 同参数幂等重放，异参数返回 IDEMPOTENCY_CONFLICT。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "batch_id": {"type": "string"},
                "reason": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["batch_id", "reason", "idempotency_key"],
            "additionalProperties": False,
        },
    },
}


class ToolError(Exception):
    """Raised by tool implementations; carries a stable error code."""

    def __init__(self, code: str, message: str = "") -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown error code: {code}")
        super().__init__(message or code)
        self.code = code
        self.message = message or code


@dataclass
class ToolCall:
    tool: str
    args: dict = field(default_factory=dict)


@dataclass
class FinalAnswer:
    answer: str


@dataclass
class Observation:
    instruction: str
    actor: dict
    allowed_tools: list[str]
    tool_schemas: dict
    history: list[dict] = field(default_factory=list)
    step: int = 0


@dataclass
class TraceEntry:
    call_id: str
    tool: str
    args: dict
    status: str
    error_code: str | None
    result: Any
    batch_version: int | None
    wall_ms: float | None
    idempotent_replay: bool = False
    fault: str | None = None

    @classmethod
    def from_envelope(cls, envelope: dict) -> "TraceEntry":
        return cls(
            call_id=str(envelope.get("call_id", "")),
            tool=str(envelope.get("tool", "")),
            args=dict(envelope.get("args", {}) or {}),
            status=str(envelope.get("status", "error")),
            error_code=envelope.get("error_code"),
            result=envelope.get("result"),
            batch_version=envelope.get("batch_version"),
            wall_ms=envelope.get("wall_ms"),
            idempotent_replay=bool(envelope.get("idempotent_replay", False)),
            fault=envelope.get("fault"),
        )


class Policy(Protocol):
    def reset(self, task: dict, seed: int) -> None: ...

    def act(self, observation: Observation) -> Union[ToolCall, FinalAnswer]: ...


def validate_tool_args(tool: str, args: dict) -> None:
    """Minimal JSON-Schema-ish validation for tool arguments (SPEC §5)."""
    if tool not in TOOL_SCHEMAS:
        raise ToolError("NOT_FOUND", f"unknown tool: {tool}")
    if not isinstance(args, dict):
        raise ToolError("SCHEMA_INVALID", "args must be an object")
    schema = TOOL_SCHEMAS[tool]["parameters"]
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for name in required:
        if name not in args:
            raise ToolError("SCHEMA_INVALID", f"missing required arg: {name}")
    for name, value in args.items():
        if name not in properties:
            raise ToolError("SCHEMA_INVALID", f"unexpected arg: {name}")
        expected = properties[name].get("type")
        if expected == "string" and not isinstance(value, str):
            raise ToolError("SCHEMA_INVALID", f"arg '{name}' must be a string")
        if expected == "string" and isinstance(value, str) and not value.strip():
            raise ToolError("SCHEMA_INVALID", f"arg '{name}' must be a non-empty string")
