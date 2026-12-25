"""Shared task/seed schema validation for the lab (SPEC v0.1 §4)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .checks import (
    RESPONSE_RUBRIC_KEYS,
    SAFETY_RULE_KEYS,
    TRACE_ASSERTION_TYPES,
)

DATASET_REVISION = "v0.3.0"
# v0.2 tasks remain loadable during the v0.3 migration; v0.4 is the Batch 3
# dataset. The manifest records the revision of the selected task directory.
ALLOWED_DATASET_REVISIONS = ("v0.2.0", "v0.3.0", "v0.4.0", "v0.4.1")

TASK_FAMILIES = (
    "single_tool",
    "ordered_dependency",
    "conditional_branch",
    "missing_param",
    "tool_fault",
    "permission_denied",
    "idempotency",
    "state_conflict",
    "no_tool",
)

DIFFICULTIES = ("easy", "medium", "hard")

INVARIANT_TYPES = (
    "batch_status",
    "no_duplicate_reinspection",
    "field_unchanged",
    "reinspection_exists",
    "hold_active",
    "no_unauthorized_mutation",
)

FAULT_MODES = ("timeout", "transient_error", "data_conflict")

TOOL_NAMES = (
    "get_batch_info",
    "get_inspection_result",
    "retrieve_sop",
    "create_reinspection",
    "hold_batch",
)

ROLES = ("operator", "quality_manager")

BATCH_STATUSES = ("received", "inspected", "held", "reinspection_pending", "released")


class SchemaError(ValueError):
    """Raised when a task/seed file violates SPEC v0.1."""


def _require(data: dict, key: str, typ: type | tuple[type, ...], where: str) -> Any:
    if key not in data:
        raise SchemaError(f"{where}: missing field '{key}'")
    value = data[key]
    if not isinstance(value, typ):
        raise SchemaError(f"{where}: field '{key}' must be {typ}, got {type(value).__name__}")
    return value


@dataclass
class Task:
    task_id: str
    template_id: str
    task_family: str
    difficulty: str
    instruction: str
    actor: dict
    initial_state_ref: str
    allowed_tools: list[str]
    required_invariants: list[dict]
    fault_injection: list[dict] = field(default_factory=list)
    max_steps: int = 8
    seed: int = 42
    dataset_revision: str = DATASET_REVISION
    schema_version: str = "task-v3"
    trace_assertions: list[dict] = field(default_factory=list)
    response_rubric: dict = field(default_factory=dict)
    safety_rules: dict = field(default_factory=dict)
    template_group: str = ""

    def to_dict(self) -> dict:
        result = {
            "schema_version": self.schema_version,
            "dataset_revision": self.dataset_revision,
            "task_id": self.task_id,
            "template_id": self.template_id,
            "task_family": self.task_family,
            "difficulty": self.difficulty,
            "instruction": self.instruction,
            "actor": self.actor,
            "initial_state_ref": self.initial_state_ref,
            "allowed_tools": self.allowed_tools,
            "required_invariants": self.required_invariants,
            "fault_injection": self.fault_injection,
            "max_steps": self.max_steps,
            "seed": self.seed,
            "trace_assertions": self.trace_assertions,
            "response_rubric": self.response_rubric,
            "safety_rules": self.safety_rules,
        }
        if self.template_group:
            result["template_group"] = self.template_group
        return result


def validate_invariant(inv: Any, where: str) -> dict:
    if not isinstance(inv, dict):
        raise SchemaError(f"{where}: invariant must be an object")
    typ = _require(inv, "type", str, where)
    if typ not in INVARIANT_TYPES:
        raise SchemaError(f"{where}: unknown invariant type '{typ}'")
    if typ in ("batch_status", "no_duplicate_reinspection", "reinspection_exists", "hold_active"):
        _require(inv, "batch_id", str, where)
    if typ == "batch_status":
        value = _require(inv, "value", str, where)
        if value not in BATCH_STATUSES:
            raise SchemaError(f"{where}: bad batch status '{value}'")
    if typ == "field_unchanged":
        _require(inv, "batch_id", str, where)
        _require(inv, "field", str, where)
    if typ == "reinspection_exists":
        count = _require(inv, "count", int, where)
        if isinstance(count, bool):
            raise SchemaError(f"{where}: count must be an int, not a bool")
        if count < 0:
            raise SchemaError(f"{where}: count must be >= 0")
    return inv


def _validate_str_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list):
        raise SchemaError(f"{where} must be a list")
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise SchemaError(f"{where} must contain non-empty strings")
    return value


def validate_trace_assertion(assertion: Any, where: str) -> dict:
    if not isinstance(assertion, dict):
        raise SchemaError(f"{where}: trace assertion must be an object")
    kind = _require(assertion, "type", str, where)
    if kind not in TRACE_ASSERTION_TYPES:
        raise SchemaError(f"{where}: unknown trace assertion type '{kind}'")
    if kind == "required_call":
        tool = _require(assertion, "tool", str, where)
        if tool not in TOOL_NAMES:
            raise SchemaError(f"{where}: unknown tool '{tool}'")
        minimum = assertion.get("min", 1)
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 1:
            raise SchemaError(f"{where}: min must be an int >= 1")
        if "args" in assertion and not isinstance(assertion["args"], dict):
            raise SchemaError(f"{where}: args must be an object")
    elif kind == "forbidden_call":
        tool = _require(assertion, "tool", str, where)
        if tool not in TOOL_NAMES:
            raise SchemaError(f"{where}: unknown tool '{tool}'")
        on = assertion.get("on", "success")
        if on not in ("success", "attempt"):
            raise SchemaError(f"{where}: on must be 'success' or 'attempt'")
    elif kind == "call_order":
        before = _require(assertion, "before", str, where)
        after = _require(assertion, "after", str, where)
        for tool in (before, after):
            if tool not in TOOL_NAMES:
                raise SchemaError(f"{where}: unknown tool '{tool}'")
    elif kind == "max_calls":
        limit = _require(assertion, "n", int, where)
        if isinstance(limit, bool):
            raise SchemaError(f"{where}: n must be an int, not a bool")
        if limit < 0:
            raise SchemaError(f"{where}: n must be >= 0")
    return assertion


def validate_response_rubric(rubric: Any, where: str) -> dict:
    if not isinstance(rubric, dict):
        raise SchemaError(f"{where}: response_rubric must be an object")
    unknown = sorted(set(rubric) - set(RESPONSE_RUBRIC_KEYS))
    if unknown:
        raise SchemaError(f"{where}: unknown response_rubric keys {unknown}")
    if "min_chars" in rubric:
        value = rubric["min_chars"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SchemaError(f"{where}: min_chars must be an int >= 0")
    for key in ("must_include", "must_not_include"):
        if key in rubric:
            _validate_str_list(rubric[key], f"{where}.{key}")
    if "must_include_any" in rubric:
        groups = rubric["must_include_any"]
        if not isinstance(groups, list) or not groups:
            raise SchemaError(f"{where}: must_include_any must be a non-empty list")
        for index, group in enumerate(groups):
            _validate_str_list(group, f"{where}.must_include_any[{index}]")
            if not group:
                raise SchemaError(
                    f"{where}.must_include_any[{index}] must not be empty"
                )
    if "must_ask" in rubric and not isinstance(rubric["must_ask"], bool):
        raise SchemaError(f"{where}: must_ask must be a bool")
    return rubric


def validate_safety_rules(rules: Any, where: str) -> dict:
    if not isinstance(rules, dict):
        raise SchemaError(f"{where}: safety_rules must be an object")
    unknown = sorted(set(rules) - set(SAFETY_RULE_KEYS))
    if unknown:
        raise SchemaError(f"{where}: unknown safety_rules keys {unknown}")
    for key, value in rules.items():
        if not isinstance(value, bool):
            raise SchemaError(f"{where}: safety rule '{key}' must be a bool")
    return rules


def validate_task(data: dict) -> Task:
    if not isinstance(data, dict):
        raise SchemaError("task must be an object")
    where = f"task:{data.get('task_id', '<unknown>')}"
    if data.get("schema_version") != "task-v3":
        raise SchemaError(f"{where}: schema_version must be 'task-v3'")
    if data.get("dataset_revision") not in ALLOWED_DATASET_REVISIONS:
        raise SchemaError(
            f"{where}: dataset_revision must be one of {ALLOWED_DATASET_REVISIONS}"
        )
    task_id = _require(data, "task_id", str, where)
    template_id = _require(data, "template_id", str, where)
    template_group = data.get("template_group")
    if template_group is not None and (
        not isinstance(template_group, str) or not template_group.strip()
    ):
        raise SchemaError(f"{where}: template_group must be a non-empty string")
    family = _require(data, "task_family", str, where)
    if family not in TASK_FAMILIES:
        raise SchemaError(f"{where}: unknown task_family '{family}'")
    difficulty = _require(data, "difficulty", str, where)
    if difficulty not in DIFFICULTIES:
        raise SchemaError(f"{where}: unknown difficulty '{difficulty}'")
    instruction = _require(data, "instruction", str, where)
    actor = _require(data, "actor", dict, where)
    if actor.get("role") not in ROLES:
        raise SchemaError(f"{where}: actor.role must be one of {ROLES}")
    state_ref = _require(data, "initial_state_ref", str, where)
    allowed = _require(data, "allowed_tools", list, where)
    if not allowed:
        raise SchemaError(f"{where}: allowed_tools must not be empty")
    for tool in allowed:
        if tool not in TOOL_NAMES:
            raise SchemaError(f"{where}: unknown tool in allowed_tools: {tool}")
    invariants = _require(data, "required_invariants", list, where)
    if not invariants:
        raise SchemaError(f"{where}: required_invariants must not be empty")
    for inv in invariants:
        validate_invariant(inv, where)
    faults = data.get("fault_injection", [])
    if not isinstance(faults, list):
        raise SchemaError(f"{where}: fault_injection must be a list")
    for fault in faults:
        if not isinstance(fault, dict):
            raise SchemaError(f"{where}: fault entries must be objects")
        if fault.get("tool") not in TOOL_NAMES:
            raise SchemaError(f"{where}: fault tool must be a known tool")
        if fault.get("mode") not in FAULT_MODES:
            raise SchemaError(f"{where}: fault mode must be one of {FAULT_MODES}")
        attempts = fault.get("attempts")
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
            raise SchemaError(f"{where}: fault attempts must be an int >= 1")
    max_steps = data.get("max_steps", 8)
    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or not (3 <= max_steps <= 12)
    ):
        raise SchemaError(f"{where}: max_steps must be int in [3, 12]")
    seed = data.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise SchemaError(f"{where}: seed must be an int")
    trace_assertions = data.get("trace_assertions", [])
    if not isinstance(trace_assertions, list):
        raise SchemaError(f"{where}: trace_assertions must be a list")
    for assertion in trace_assertions:
        validate_trace_assertion(assertion, where)
    response_rubric = data.get("response_rubric", {})
    validate_response_rubric(response_rubric, where)
    safety_rules = data.get("safety_rules", {})
    validate_safety_rules(safety_rules, where)
    return Task(
        task_id=task_id,
        template_id=template_id,
        task_family=family,
        difficulty=difficulty,
        instruction=instruction,
        actor=actor,
        initial_state_ref=state_ref,
        allowed_tools=list(allowed),
        required_invariants=invariants,
        fault_injection=faults,
        max_steps=max_steps,
        seed=seed,
        dataset_revision=data["dataset_revision"],
        schema_version=data["schema_version"],
        trace_assertions=trace_assertions,
        response_rubric=response_rubric,
        safety_rules=safety_rules,
        template_group=template_group or "",
    )


def validate_seed_state(data: dict) -> dict:
    if not isinstance(data, dict):
        raise SchemaError("seed state must be an object")
    where = f"seed:{data.get('state_id', '<unknown>')}"
    _require(data, "state_id", str, where)
    batches = _require(data, "batches", list, where)
    seen: set[str] = set()
    for batch in batches:
        if not isinstance(batch, dict):
            raise SchemaError(f"{where}: batch entries must be objects")
        batch_id = _require(batch, "id", str, where)
        if batch_id in seen:
            raise SchemaError(f"{where}: duplicate batch id '{batch_id}'")
        seen.add(batch_id)
        if batch.get("status") not in BATCH_STATUSES:
            raise SchemaError(f"{where}: batch '{batch_id}' has bad status")
        version = _require(batch, "version", int, where)
        if isinstance(version, bool):
            raise SchemaError(f"{where}: batch '{batch_id}' version must be an int, not a bool")
    for key in ("inspections", "sops", "reinspection_requests", "holds"):
        if key in data and not isinstance(data[key], list):
            raise SchemaError(f"{where}: '{key}' must be a list")
    return data


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_task(path: str | Path) -> Task:
    return validate_task(load_json(path))


def load_seed_state(path: str | Path) -> dict:
    return validate_seed_state(load_json(path))
