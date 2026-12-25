"""Canonical trace schema, legacy conversion and SFT message conversion.

Standard library only.  The sampler historically wrote a slim trajectory
record (``messages`` + ``final_answer``); this module upgrades that record to a
canonical event trace, validates it, and converts it into the OpenAI-style
messages used by SFT.

Canonical trace (v2) shape::

    {
      "trace_schema_version": "1.0",
      "trace_id": "...",
      "task_id": "T-1001",
      "template_group": "b3_single_status",
      "split": "train",
      "model": "...",
      "model_revision": "...",
      "sampling_config": {...},
      "events": [
        {"seq": 1, "type": "tool_call", "call_id": "call_1",
         "tool": "get_batch_info", "arguments": {...}, "raw_arguments": "..."},
        {"seq": 2, "type": "tool_result", "call_id": "call_1",
         "status": "ok", "result": {...}, "error_code": null}
      ],
      "final_answer": "...",
      "final_state": {...},
      "verifier": {"version": "v0.4.0", "passed": true, "layers": {...}},
      "trace_hash": "<sha256>"
    }
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .hermes import parse_tool_call

TRACE_SCHEMA_VERSION = "1.0"
EVENT_TYPES = {
    "assistant_text",
    "tool_call",
    "tool_result",
    "fault",
    "permission_denied",
    "final_answer",
}


class TraceValidationError(ValueError):
    """Raised when a trajectory cannot be upgraded to a canonical trace."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashes and dataset ids."""
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def _parse_arguments(value: Any) -> tuple[dict | None, str | None]:
    """Return (parsed, raw_string).  Accepts dict or JSON string."""
    if isinstance(value, dict):
        return dict(value), canonical_json(value)
    if isinstance(value, str):
        raw = value
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None, raw
        if isinstance(parsed, dict):
            return dict(parsed), raw
        return None, raw
    return None, None


def _extract_calls(message: dict) -> list[dict]:
    """Extract structured tool calls, or one Hermes call embedded in content."""
    calls: list[dict] = []
    for item in message.get("tool_calls") or []:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = fn.get("name") or item.get("name")
        args, raw = _parse_arguments(fn.get("arguments", item.get("arguments")))
        if isinstance(name, str) and name and args is not None:
            calls.append(
                {
                    "id": str(item.get("id") or ""),
                    "name": name,
                    "arguments": args,
                    "raw_arguments": raw,
                }
            )
    if calls:
        return calls
    text = message.get("content")
    if isinstance(text, str):
        parsed = parse_tool_call(text)
        if parsed is not None:
            return [
                {
                    "id": "",
                    "name": parsed["name"],
                    "arguments": dict(parsed["arguments"]),
                    "raw_arguments": canonical_json(parsed["arguments"]),
                }
            ]
    return []


def _following_tool_call_ids(messages: list[dict], start: int, count: int) -> list[str]:
    """Return the next ``count`` tool_call_ids after an assistant message."""
    ids: list[str] = []
    for message in messages[start + 1 :]:
        if message.get("role") == "tool":
            ids.append(str(message.get("tool_call_id") or ""))
            if len(ids) >= count:
                break
        elif message.get("role") == "assistant":
            break
    return ids


def legacy_messages_to_trace(record: dict) -> dict:
    """Upgrade a slim ``messages`` trajectory to canonical events."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise TraceValidationError(["messages must be a non-empty list"])

    events: list[dict] = []
    pending: list[str] = []
    call_seq = 0

    final_answer = record.get("final_answer")
    final_index = None
    for idx, message in enumerate(messages):
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            text = str(message.get("content") or "")
            if text and parse_tool_call(text) is None:
                final_index = idx
                if not final_answer:
                    final_answer = text

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TraceValidationError([f"messages[{index}] is not an object"])
        role = message.get("role")
        if role == "assistant":
            calls = _extract_calls(message)
            if calls:
                following_ids = _following_tool_call_ids(messages, index, len(calls))
                for call_index, call in enumerate(calls):
                    call_seq += 1
                    inferred = following_ids[call_index] if call_index < len(following_ids) else ""
                    cid = call["id"] or inferred
                    cid = cid or f"call_{call_seq}"
                    events.append(
                        {
                            "seq": len(events) + 1,
                            "type": "tool_call",
                            "call_id": cid,
                            "tool": call["name"],
                            "arguments": call["arguments"],
                            "raw_arguments": call["raw_arguments"],
                        }
                    )
                    pending.append(cid)
            else:
                text = str(message.get("content") or "")
                if index != final_index:
                    events.append(
                        {"seq": len(events) + 1, "type": "assistant_text", "content": text}
                    )
        elif role == "tool":
            cid = str(message.get("tool_call_id") or "")
            if not cid and pending:
                cid = pending[0]
            if cid and cid in pending:
                pending.remove(cid)
            payload: Any
            content = message.get("content")
            try:
                payload = json.loads(content) if isinstance(content, str) else content
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                status = str(payload.get("status") or "ok")
                error_code = payload.get("error_code")
                result = payload.get("result")
            else:
                status = "ok" if content is not None else "unknown"
                error_code = None
                result = content
            events.append(
                {
                    "seq": len(events) + 1,
                    "type": "tool_result",
                    "call_id": cid,
                    "status": status,
                    "result": result,
                    "error_code": error_code,
                }
            )

    if pending:
        raise TraceValidationError(
            [f"tool_call(s) without tool_result: {', '.join(pending)}"]
        )

    trace = {
        "trace_schema_version": TRACE_SCHEMA_VERSION,
        "trace_id": record.get("trace_id") or "",
        "task_id": str(record.get("task_id") or ""),
        "template_group": record.get("template_group") or record.get("template_id"),
        "split": record.get("split"),
        "model": record.get("model"),
        "model_revision": record.get("model_revision"),
        "sampling_config": record.get("sampling_config") or {},
        "events": events,
        "final_answer": final_answer,
        "final_state": record.get("final_state"),
        "verifier": record.get("verifier") or record.get("verdict"),
    }
    if trace["final_answer"]:
        trace["events"].append(
            {
                "seq": len(trace["events"]) + 1,
                "type": "final_answer",
                "content": str(trace["final_answer"]),
            }
        )
    return trace


def _normalise_v2_events(events: list[dict]) -> list[dict]:
    normalised: list[dict] = []
    for index, event in enumerate(events, start=1):
        if not isinstance(event, dict):
            raise TraceValidationError([f"events[{index - 1}] is not an object"])
        item = dict(event)
        item.setdefault("seq", index)
        event_type = item.get("type")
        if event_type not in EVENT_TYPES:
            raise TraceValidationError([f"unknown event type at seq {item.get('seq')}: {event_type!r}"])
        if event_type == "tool_call":
            args, raw = _parse_arguments(item.get("arguments", item.get("raw_arguments")))
            if not item.get("call_id"):
                raise TraceValidationError([f"tool_call at seq {item['seq']} missing call_id"])
            if not item.get("tool"):
                raise TraceValidationError([f"tool_call at seq {item['seq']} missing tool"])
            if args is None:
                raise TraceValidationError([f"tool_call at seq {item['seq']} has invalid arguments"])
            item["arguments"] = args
            item["raw_arguments"] = item.get("raw_arguments") or raw
        normalised.append(item)
    return normalised


def canonicalize_trace(record: dict) -> dict:
    """Return a validated canonical trace with a recomputed ``trace_hash``."""
    if not isinstance(record, dict):
        raise TraceValidationError(["trace record must be an object"])
    if "events" in record:
        events = _normalise_v2_events(list(record.get("events") or []))
        trace = {
            "trace_schema_version": record.get("trace_schema_version") or TRACE_SCHEMA_VERSION,
            "trace_id": record.get("trace_id") or "",
            "task_id": str(record.get("task_id") or ""),
            "template_group": record.get("template_group") or record.get("template_id"),
            "split": record.get("split"),
            "model": record.get("model"),
            "model_revision": record.get("model_revision"),
            "sampling_config": record.get("sampling_config") or {},
            "events": events,
            "final_answer": record.get("final_answer"),
            "final_state": record.get("final_state"),
            "verifier": record.get("verifier"),
        }
    else:
        trace = legacy_messages_to_trace(record)

    errors = validate_trace(trace)
    if errors:
        raise TraceValidationError(errors)
    trace["trace_hash"] = trace_hash(trace)
    return trace


def validate_trace(trace: dict) -> list[str]:
    errors: list[str] = []
    if not trace.get("task_id"):
        errors.append("task_id is required")
    events = trace.get("events")
    if not isinstance(events, list) or not events:
        return errors + ["events must be a non-empty list"]

    seqs: list[int] = []
    calls: dict[str, dict] = {}
    results: dict[str, dict] = {}
    for event in events:
        if not isinstance(event, dict):
            errors.append("event is not an object")
            continue
        seq = event.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool):
            errors.append("event.seq must be an integer")
        else:
            seqs.append(seq)
        event_type = event.get("type")
        if event_type not in EVENT_TYPES:
            errors.append(f"unknown event type: {event_type!r}")
        if event_type == "tool_call":
            cid = event.get("call_id")
            if not cid:
                errors.append(f"tool_call seq={seq} missing call_id")
                continue
            if cid in calls:
                errors.append(f"duplicate call_id: {cid}")
            calls[cid] = event
            if not isinstance(event.get("arguments"), dict):
                errors.append(f"tool_call {cid} arguments must be an object")
        elif event_type == "tool_result":
            cid = event.get("call_id")
            if not cid:
                errors.append(f"tool_result seq={seq} missing call_id")
                continue
            results[cid] = event
            if event.get("status") not in {"ok", "error", "unknown"}:
                errors.append(f"tool_result {cid} has invalid status: {event.get('status')!r}")

    if seqs != list(range(1, len(seqs) + 1)):
        errors.append("event.seq must be 1..N in order")
    for cid in calls:
        if cid not in results:
            errors.append(f"tool_call {cid} has no tool_result")
    for cid in results:
        if cid not in calls:
            errors.append(f"tool_result {cid} has no tool_call")
    return errors


def trace_hash(trace: dict) -> str:
    payload = {
        "trace_schema_version": trace.get("trace_schema_version") or TRACE_SCHEMA_VERSION,
        "task_id": trace.get("task_id"),
        "template_group": trace.get("template_group"),
        "split": trace.get("split"),
        "model": trace.get("model"),
        "model_revision": trace.get("model_revision"),
        "sampling_config": trace.get("sampling_config") or {},
        "events": trace.get("events") or [],
        "final_answer": trace.get("final_answer"),
        "final_state": trace.get("final_state"),
        "verifier": trace.get("verifier"),
    }
    return sha256_obj(payload)


def _tool_call_id_for_message(messages: list[dict], index: int) -> str:
    for message in messages[index + 1 :]:
        if message.get("role") == "tool" and message.get("tool_call_id"):
            return str(message["tool_call_id"])
        if message.get("role") == "assistant":
            break
    return ""


def messages_to_sft(messages: list[dict]) -> list[dict]:
    """Convert a sampler message list into strict OpenAI tool-call messages.

    - every assistant tool call gets an ``id``;
    - every tool message has the matching ``tool_call_id``;
    - arguments are serialized as a JSON string (the chat-template contract);
    - Hermes text blocks are replaced by structured ``tool_calls``.
    """
    if not isinstance(messages, list) or not messages:
        raise TraceValidationError(["messages must be a non-empty list"])

    out: list[dict] = []
    pending: list[str] = []
    call_seq = 0

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TraceValidationError([f"messages[{index}] is not an object"])
        role = message.get("role")
        if role == "assistant":
            calls = _extract_calls(message)
            if calls:
                structured: list[dict] = []
                following_ids = _following_tool_call_ids(messages, index, len(calls))
                for call_index, call in enumerate(calls):
                    call_seq += 1
                    inferred = (
                        following_ids[call_index]
                        if call_index < len(following_ids)
                        else ""
                    )
                    cid = call["id"] or inferred
                    cid = cid or f"call_{call_seq}"
                    structured.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": canonical_json(call["arguments"]),
                            },
                        }
                    )
                    pending.append(cid)
                out.append({"role": "assistant", "content": "", "tool_calls": structured})
            else:
                out.append(
                    {"role": "assistant", "content": str(message.get("content") or "")}
                )
        elif role == "tool":
            cid = str(message.get("tool_call_id") or "")
            if not cid and pending:
                cid = pending[0]
            if cid in pending:
                pending.remove(cid)
            content = message.get("content")
            out.append(
                {
                    "role": "tool",
                    "content": content if isinstance(content, str) else canonical_json(content),
                    "tool_call_id": cid,
                }
            )
        elif role in {"system", "user"}:
            out.append({"role": role, "content": str(message.get("content") or "")})
        else:
            raise TraceValidationError([f"unsupported role: {role!r}"])

    if pending:
        raise TraceValidationError(
            [f"tool_call(s) without tool message: {', '.join(pending)}"]
        )
    return out
