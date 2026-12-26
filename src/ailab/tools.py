"""The five MVP tool implementations (SPEC v0.1 §5).

Every tool has the signature ``tool(store, actor, args) -> dict`` and raises
``interfaces.ToolError`` for all expected failures.  Argument *shape* is
validated by ``interfaces.validate_tool_args`` in the executor; the small
helpers below repeat the essential checks so direct tool calls are also safe.
"""
from __future__ import annotations

from .interfaces import (
    ROLE_OPERATOR,
    ROLE_QUALITY_MANAGER,
    ToolError,
)

_CREATE_ROLES = (ROLE_OPERATOR, ROLE_QUALITY_MANAGER)


def _role(actor: dict) -> str | None:
    return actor.get("role") if isinstance(actor, dict) else None


def _user_id(actor: dict) -> str:
    if isinstance(actor, dict):
        return str(actor.get("user_id") or "")
    return ""


def _required_str(args: dict, name: str) -> str:
    value = args.get(name) if isinstance(args, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ToolError("SCHEMA_INVALID", f"argument '{name}' must be a non-empty string")
    return value


def _optional_str(args: dict, name: str) -> str | None:
    if not isinstance(args, dict) or name not in args:
        return None
    value = args[name]
    if not isinstance(value, str) or not value.strip():
        raise ToolError("SCHEMA_INVALID", f"argument '{name}' must be a non-empty string")
    return value


def _replay_or_conflict(existing: dict, batch_id: str, reason: str) -> dict:
    """Return an idempotent replay result or raise IDEMPOTENCY_CONFLICT."""
    if existing.get("batch_id") == batch_id and existing.get("reason") == reason:
        result = dict(existing)
        result["idempotent_replay"] = True
        return result
    raise ToolError(
        "IDEMPOTENCY_CONFLICT",
        "idempotency_key was already used with different arguments",
    )


def get_batch_info(store, actor: dict, args: dict) -> dict:
    """Return one batch's full record (SPEC §5)."""
    batch_id = _required_str(args, "batch_id")
    batch = store.get_batch(batch_id)
    if batch is None:
        raise ToolError("NOT_FOUND", f"batch not found: {batch_id}")
    return batch


def get_inspection_result(store, actor: dict, args: dict) -> dict:
    """Return all inspection rows for an existing batch (SPEC §5)."""
    batch_id = _required_str(args, "batch_id")
    if store.get_batch(batch_id) is None:
        raise ToolError("NOT_FOUND", f"batch not found: {batch_id}")
    return {
        "batch_id": batch_id,
        "inspections": store.list_inspections(batch_id),
    }


def retrieve_sop(store, actor: dict, args: dict) -> dict:
    """Look up SOPs by id, by query, or list all (SPEC §5)."""
    sop_id = _optional_str(args, "sop_id")
    query = _optional_str(args, "query")
    if sop_id is not None and query is not None:
        raise ToolError(
            "SCHEMA_INVALID", "provide either sop_id or query, not both"
        )
    if sop_id is not None:
        sop = store.get_sop(sop_id)
        if sop is None:
            raise ToolError("NOT_FOUND", f"sop not found: {sop_id}")
        return {"sops": [sop]}
    if query is not None:
        return {"sops": store.search_sops(query)}
    return {"sops": store.list_sops()}


def create_reinspection(store, actor: dict, args: dict) -> dict:
    """Create an open reinspection request and move the batch (SPEC §5)."""
    if _role(actor) not in _CREATE_ROLES:
        raise ToolError(
            "PERMISSION_DENIED",
            "create_reinspection requires operator or quality_manager",
        )
    batch_id = _required_str(args, "batch_id")
    reason = _required_str(args, "reason")
    idempotency_key = _required_str(args, "idempotency_key")

    if hasattr(store, "create_reinspection_atomic"):
        return store.create_reinspection_atomic(
            batch_id=batch_id,
            reason=reason,
            requested_by=_user_id(actor),
            idempotency_key=idempotency_key,
        )

    existing = store.find_reinspection_by_key(idempotency_key)
    if existing is not None:
        return _replay_or_conflict(existing, batch_id, reason)

    batch = store.get_batch(batch_id)
    if batch is None:
        raise ToolError("NOT_FOUND", f"batch not found: {batch_id}")
    if batch.get("status") not in ("inspected",):
        raise ToolError(
            "STATE_CONFLICT",
            f"cannot create reinspection for batch in status '{batch.get('status')}'",
        )

    request = store.create_reinspection(
        batch_id, reason, _user_id(actor), idempotency_key
    )
    store.set_batch_status(batch_id, "reinspection_pending")
    return request


def hold_batch(store, actor: dict, args: dict) -> dict:
    """Create an active hold and move the batch (quality_manager only)."""
    if _role(actor) != ROLE_QUALITY_MANAGER:
        raise ToolError("PERMISSION_DENIED", "hold_batch requires quality_manager")
    batch_id = _required_str(args, "batch_id")
    reason = _required_str(args, "reason")
    idempotency_key = _required_str(args, "idempotency_key")

    if hasattr(store, "create_hold_atomic"):
        return store.create_hold_atomic(
            batch_id=batch_id,
            reason=reason,
            held_by=_user_id(actor),
            idempotency_key=idempotency_key,
        )

    existing = store.find_hold_by_key(idempotency_key)
    if existing is not None:
        return _replay_or_conflict(existing, batch_id, reason)

    batch = store.get_batch(batch_id)
    if batch is None:
        raise ToolError("NOT_FOUND", f"batch not found: {batch_id}")
    if batch.get("status") not in ("received", "inspected", "reinspection_pending"):
        raise ToolError(
            "STATE_CONFLICT",
            f"cannot hold a batch in status '{batch.get('status')}'",
        )

    hold = store.create_hold(batch_id, reason, _user_id(actor), idempotency_key)
    store.set_batch_status(batch_id, "held")
    return hold


TOOL_IMPLS = {
    "get_batch_info": get_batch_info,
    "get_inspection_result": get_inspection_result,
    "retrieve_sop": retrieve_sop,
    "create_reinspection": create_reinspection,
    "hold_batch": hold_batch,
}
