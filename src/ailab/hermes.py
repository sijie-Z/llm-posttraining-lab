"""Hermes-style tool-call parsing and prompt construction (Phase 4).

Pure standard library: the model runtime is injected by the caller, so this
module is testable without transformers/torch.
"""

from __future__ import annotations

import json
import re
from typing import Any

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _balanced_objects(text: str) -> list[str]:
    """Return top-level ``{...}`` substrings, tolerating strings/escapes."""
    objects: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start : index + 1])
                start = None
    return objects


def parse_tool_call(text: str) -> dict | None:
    """Return ``{"name": str, "arguments": dict}`` or None.

    Accepts Hermes ``<tool_call>{...}</tool_call>`` blocks, fenced JSON, and a
    raw JSON object fallback (some smaller models omit the Hermes wrapper).
    The first valid payload wins.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    candidates = (
        _TOOL_CALL_RE.findall(text)
        + _FENCED_JSON_RE.findall(text)
        + _balanced_objects(text)
    )
    for raw in candidates:
        try:
            payload = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name") or payload.get("tool")
        arguments = payload.get("arguments", payload.get("args", {}))
        if isinstance(name, str) and name.strip() and isinstance(arguments, dict):
            return {"name": name.strip(), "arguments": dict(arguments)}
    return None


def format_tool_call(tool: str, arguments: dict) -> str:
    payload = {"name": tool, "arguments": dict(arguments or {})}
    return (
        "<tool_call>"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        + "</tool_call>"
    )


def tool_response_text(envelope: dict) -> str:
    """Render one executor envelope as a tool-response block."""
    payload: dict[str, Any] = {
        "tool": envelope.get("tool"),
        "status": envelope.get("status"),
    }
    if envelope.get("error_code"):
        payload["error_code"] = envelope.get("error_code")
    if envelope.get("message"):
        payload["message"] = envelope.get("message")
    payload["result"] = envelope.get("result")
    return (
        "<tool_response>"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        + "</tool_response>"
    )


def system_prompt(
    *,
    task_id: str,
    role: str,
    allowed_tools: list[str],
    tool_schemas: dict[str, dict],
    include_tools: bool = True,
) -> str:
    lines = [
        "你是一个业务质检 agent，需要在多步工具调用后完成用户指令。",
        f"任务 ID：{task_id}",
        f"当前角色：{role}",
    ]
    if include_tools:
        lines.append("只能使用下列工具；参数必须符合给出的 JSON Schema：")
        for name in allowed_tools:
            schema = tool_schemas.get(name) or {}
            lines.append(
                f"- {name}: {schema.get('description', '')} "
                f"parameters={json.dumps(schema.get('parameters', {}), ensure_ascii=False, sort_keys=True)}"
            )
    else:
        lines.append("只能使用提供的工具；参数必须符合工具 schema。")
    lines += [
        "",
        "调用工具时，只输出一个如下格式的块，不要附加解释：",
        '<tool_call>{"name": "工具名", "arguments": {...}}</tool_call>',
        "示例：",
        '<tool_call>{"name": "get_batch_info", "arguments": {"batch_id": "B-1001"}}</tool_call>',
        "收到工具返回后继续推理；任务完成或需要说明时，直接输出最终回答，不要再输出 tool_call。",
        "不要编造工具没有返回的结果；不要调用未列出的工具。",
    ]
    return "\n".join(lines)
