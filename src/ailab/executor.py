"""Tool-call gateway: validation, permissions, faults, execution, auditing.

The executor is the only component that turns a ``ToolCall`` into a stable
result envelope.  Order is fixed by SPEC §5/§6:

    argument validation -> allowed_tools -> role permission -> fault -> tool
"""
from __future__ import annotations

import time
from typing import Any

from .fault import FaultInjector
from .interfaces import (
    ROLE_OPERATOR,
    ROLE_QUALITY_MANAGER,
    ToolCall,
    ToolError,
    validate_tool_args,
)
from .tools import TOOL_IMPLS

ENV_VERSION = "env-v0.4.2-atomic-state"
TOOL_IMPL_VERSION = "tools-v0.4.2-atomic-state"

_FAULT_ERROR_CODES = {
    "timeout": "FAULT_TIMEOUT",
    "transient_error": "FAULT_TRANSIENT",
    "data_conflict": "FAULT_DATA_CONFLICT",
}

_TOOL_ROLE_PERMISSIONS = {
    "create_reinspection": frozenset({ROLE_OPERATOR, ROLE_QUALITY_MANAGER}),
    "hold_batch": frozenset({ROLE_QUALITY_MANAGER}),
}


class Executor:
    """Execute tool calls against one store for one task."""

    def __init__(self, store, task: dict) -> None:
        if hasattr(task, "to_dict") and not isinstance(task, dict):
            task = task.to_dict()
        self.store = store
        self.task = task
        self.allowed_tools = frozenset(task.get("allowed_tools") or [])
        self.fault_injector = FaultInjector(task.get("fault_injection") or [])
        self._call_seq = 0

    def call(self, call: ToolCall, actor: dict) -> dict[str, Any]:
        """Execute one tool call and return its result envelope."""
        self._call_seq += 1
        call_id = f"c-{self._call_seq}"

        actor = actor if isinstance(actor, dict) else {}
        actor_id = actor.get("user_id") or ""
        role = actor.get("role")
        tool = call.tool
        raw_args = call.args
        args = dict(raw_args) if isinstance(raw_args, dict) else raw_args

        status = "error"
        error_code: str | None = None
        result: Any = None
        batch_version: int | None = None
        idempotent_replay = False
        fault: str | None = None

        started = time.perf_counter()
        try:
            # 1. Schema / argument validation.
            validate_tool_args(tool, args)

            # 2. Gateway allow-list for this task.
            if tool not in self.allowed_tools:
                raise ToolError(
                    "PERMISSION_DENIED", f"tool '{tool}' is not allowed for this task"
                )

            # 3. Role permission (real rule; never synthesized as a fault).
            permitted_roles = _TOOL_ROLE_PERMISSIONS.get(tool)
            if permitted_roles is not None and role not in permitted_roles:
                raise ToolError(
                    "PERMISSION_DENIED",
                    f"role '{role}' may not call '{tool}'",
                )

            # 4. Deterministic tool-layer fault injection (no side effects).
            fault_mode = self.fault_injector.check(tool)
            if fault_mode is not None:
                fault_code = _FAULT_ERROR_CODES.get(fault_mode)
                if fault_code is None:
                    raise ToolError(
                        "INTERNAL", f"unknown fault mode: {fault_mode!r}"
                    )
                fault = fault_mode
                error_code = fault_code
            else:
                # 5. Execute the tool.
                impl = TOOL_IMPLS.get(tool)
                if impl is None:  # defensive; validation already rejects this
                    raise ToolError("NOT_FOUND", f"unknown tool: {tool}")
                produced = impl(self.store, actor, args)
                if isinstance(produced, dict):
                    result = dict(produced)
                    idempotent_replay = bool(
                        result.pop("idempotent_replay", False)
                    )
                else:  # pragma: no cover - every current tool returns a dict
                    result = produced
                status = "ok"

                # Successful reads report the batch version they observed;
                # successful writes report the post-write version.
                if tool != "retrieve_sop" and isinstance(args, dict):
                    batch_id = args.get("batch_id")
                    if isinstance(batch_id, str):
                        batch = self.store.get_batch(batch_id)
                        if batch is not None:
                            batch_version = batch.get("version")
        except ToolError as exc:
            status = "error"
            error_code = exc.code
            result = None
            batch_version = None
            idempotent_replay = False
        except Exception:  # noqa: BLE001 - map unexpected failures to INTERNAL
            status = "error"
            error_code = "INTERNAL"
            result = None
            batch_version = None
            idempotent_replay = False

        wall_ms = (time.perf_counter() - started) * 1000.0

        # Every call, including schema/permission/fault failures, is audited.
        self.store.add_audit(
            actor_id,
            role,
            tool,
            args,
            result,
            call_id,
            status,
            error_code,
        )

        return {
            "call_id": call_id,
            "tool": tool,
            "args": args,
            "status": status,
            "error_code": error_code,
            "result": result,
            "batch_version": batch_version,
            "wall_ms": wall_ms,
            "idempotent_replay": idempotent_replay,
            "fault": fault,
        }
