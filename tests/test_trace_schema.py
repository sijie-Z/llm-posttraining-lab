from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.trace_schema import (  # noqa: E402
    TraceValidationError,
    canonicalize_trace,
    messages_to_sft,
    trace_hash,
)


def sample_messages():
    return [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "check B-1"},
        {
            "role": "assistant",
            "content": '<tool_call>{"name": "get_batch_info", "arguments": {"batch_id": "B-1"}}</tool_call>',
        },
        {
            "role": "tool",
            "content": json.dumps({"status": "ok", "result": {"batch_id": "B-1"}}),
            "tool_call_id": "call_1",
        },
        {"role": "assistant", "content": "B-1 is inspected."},
    ]


class TraceSchemaTests(unittest.TestCase):
    def test_legacy_conversion_pairs_call_and_result(self):
        trace = canonicalize_trace(
            {"task_id": "T-1", "messages": sample_messages(), "final_answer": "B-1 is inspected."}
        )
        self.assertEqual(trace["task_id"], "T-1")
        self.assertEqual(len(trace["events"]), 3)
        self.assertEqual(trace["events"][0]["call_id"], "call_1")
        self.assertEqual(trace["events"][1]["status"], "ok")
        self.assertEqual(len(trace["trace_hash"]), 64)
        self.assertEqual(trace["trace_hash"], trace_hash(trace))

    def test_final_answer_is_not_duplicated_as_assistant_text(self):
        trace = canonicalize_trace(
            {"task_id": "T-1", "messages": sample_messages(), "final_answer": "B-1 is inspected."}
        )
        types = [event["type"] for event in trace["events"]]
        self.assertEqual(types.count("final_answer"), 1)
        self.assertEqual(types.count("assistant_text"), 0)

    def test_parallel_calls_without_ids_get_distinct_ids(self):
        messages = [
            {"role": "user", "content": "check"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_batch_info", "arguments": {"batch_id": "B-1"}}},
                    {"type": "function", "function": {"name": "get_batch_info", "arguments": {"batch_id": "B-2"}}},
                ],
            },
            {"role": "tool", "content": json.dumps({"status": "ok", "result": {}}), "tool_call_id": "c1"},
            {"role": "tool", "content": json.dumps({"status": "ok", "result": {}}), "tool_call_id": "c2"},
            {"role": "assistant", "content": "done"},
        ]
        trace = canonicalize_trace({"task_id": "T-1", "messages": messages, "final_answer": "done"})
        ids = [event["call_id"] for event in trace["events"] if event["type"] == "tool_call"]
        self.assertEqual(ids, ["c1", "c2"])

    def test_missing_tool_result_is_rejected(self):
        messages = sample_messages()
        messages.pop(3)
        with self.assertRaises(TraceValidationError):
            canonicalize_trace({"task_id": "T-1", "messages": messages})

    def test_messages_to_sft_adds_id_and_string_arguments(self):
        converted = messages_to_sft(sample_messages())
        assistant = converted[2]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        args = assistant["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(args, str)
        self.assertEqual(json.loads(args), {"batch_id": "B-1"})
        self.assertEqual(converted[3]["tool_call_id"], "call_1")

    def test_structured_call_without_id_uses_tool_message_id(self):
        messages = sample_messages()
        messages[2] = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "get_batch_info", "arguments": {"batch_id": "B-1"}},
                }
            ],
        }
        converted = messages_to_sft(messages)
        self.assertEqual(converted[2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(converted[3]["tool_call_id"], "call_1")


if __name__ == "__main__":
    unittest.main()
