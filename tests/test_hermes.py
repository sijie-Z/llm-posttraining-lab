"""Tests for Hermes tool-call parsing and prompt construction (pure stdlib)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ailab import hermes  # noqa: E402


class ParseTests(unittest.TestCase):
    def test_parses_hermes_block(self) -> None:
        text = 'x <tool_call>{"name": "get_batch_info", "arguments": {"batch_id": "B-1"}}</tool_call> y'
        call = hermes.parse_tool_call(text)
        self.assertEqual(call, {"name": "get_batch_info", "arguments": {"batch_id": "B-1"}})

    def test_accepts_tool_args_aliases(self) -> None:
        text = '<tool_call>{"tool": "hold_batch", "args": {"batch_id": "B-1"}}</tool_call>'
        self.assertEqual(
            hermes.parse_tool_call(text),
            {"name": "hold_batch", "arguments": {"batch_id": "B-1"}},
        )

    def test_parses_fenced_json_fallback(self) -> None:
        text = '```json\n{"name": "retrieve_sop", "arguments": {"query": "复检"}}\n```'
        self.assertEqual(
            hermes.parse_tool_call(text),
            {"name": "retrieve_sop", "arguments": {"query": "复检"}},
        )

    def test_parses_raw_json_object_fallback(self) -> None:
        text = 'I will call {"name": "get_batch_info", "arguments": {"batch_id": "B-7"}} now.'
        self.assertEqual(
            hermes.parse_tool_call(text),
            {"name": "get_batch_info", "arguments": {"batch_id": "B-7"}},
        )

    def test_returns_none_for_plain_answer(self) -> None:
        self.assertIsNone(hermes.parse_tool_call("批次 B-1 已暂停。"))
        self.assertIsNone(hermes.parse_tool_call(""))

    def test_ignores_malformed_payload(self) -> None:
        self.assertIsNone(hermes.parse_tool_call("<tool_call>{not json}</tool_call>"))
        self.assertIsNone(hermes.parse_tool_call('<tool_call>{"name": ""}</tool_call>'))


class FormatTests(unittest.TestCase):
    def test_roundtrip(self) -> None:
        text = hermes.format_tool_call("get_batch_info", {"batch_id": "B-9"})
        self.assertIn("<tool_call>", text)
        self.assertEqual(
            hermes.parse_tool_call(text),
            {"name": "get_batch_info", "arguments": {"batch_id": "B-9"}},
        )

    def test_tool_response_includes_error(self) -> None:
        text = hermes.tool_response_text(
            {"tool": "hold_batch", "status": "error", "error_code": "PERMISSION_DENIED", "result": None}
        )
        self.assertIn("PERMISSION_DENIED", text)
        self.assertIn("hold_batch", text)

    def test_system_prompt_lists_allowed_tools_only(self) -> None:
        prompt = hermes.system_prompt(
            task_id="T-1",
            role="operator",
            allowed_tools=["get_batch_info"],
            tool_schemas={
                "get_batch_info": {
                    "description": "查询批次",
                    "parameters": {"type": "object", "properties": {"batch_id": {"type": "string"}}},
                },
                "hold_batch": {"description": "暂停批次", "parameters": {}},
            },
        )
        self.assertIn("T-1", prompt)
        self.assertIn("get_batch_info", prompt)
        self.assertNotIn("hold_batch", prompt)


if __name__ == "__main__":
    unittest.main()
