"""Tests for ModelPolicy with an injected fake model (no torch)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ailab.interfaces import FinalAnswer, Observation, ToolCall  # noqa: E402
from ailab.model_policy import ModelPolicy  # noqa: E402


class FakeModel:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[dict]] = []
        self.last_tools: list[dict] = []

    def generate(self, messages, *, max_new_tokens, temperature, top_p, seed, tools=None):
        self.calls.append(messages)
        self.last_tools = list(tools or [])
        text = self.outputs.pop(0)
        return text, {"tokens_in": 10, "tokens_out": 5}


def observation(history=None, step=0) -> Observation:
    return Observation(
        instruction="查一下 B-1 的状态",
        actor={"role": "operator"},
        allowed_tools=["get_batch_info"],
        tool_schemas={},
        history=list(history or []),
        step=step,
    )


class ModelPolicyTests(unittest.TestCase):
    def test_tool_call_then_final_answer(self) -> None:
        model = FakeModel(
            [
                '<tool_call>{"name": "get_batch_info", "arguments": {"batch_id": "B-1"}}</tool_call>',
                "批次 B-1 当前状态为 inspected。",
            ]
        )
        policy = ModelPolicy(model, max_new_tokens=64)
        policy.reset({"task_id": "T-1", "template_id": "t", "task_family": "single_tool"}, 42)
        first = policy.act(observation())
        self.assertIsInstance(first, ToolCall)
        self.assertEqual(first.tool, "get_batch_info")
        history = [
            {
                "tool": "get_batch_info",
                "args": {"batch_id": "B-1"},
                "status": "ok",
                "result": {"id": "B-1", "status": "inspected"},
            }
        ]
        second = policy.act(observation(history=history, step=1))
        self.assertIsInstance(second, FinalAnswer)
        self.assertIn("inspected", second.answer)
        self.assertEqual(policy.get_usage(), {"tokens_in": 20, "tokens_out": 10})
        record = policy.trajectories[0]
        self.assertEqual(record["task_id"], "T-1")
        self.assertEqual(record["final_answer"], second.answer)
        self.assertEqual(len(record["tool_calls"]), 1)
        self.assertEqual(model.last_tools[0]["function"]["name"], "get_batch_info")
        self.assertTrue(
            any(
                message.get("role") == "tool" and "get_batch_info" in message["content"]
                for message in model.calls[1]
            )
        )

    def test_empty_output_becomes_a_final_answer(self) -> None:
        policy = ModelPolicy(FakeModel([""]))
        policy.reset({"task_id": "T-2"}, 7)
        action = policy.act(observation())
        self.assertIsInstance(action, FinalAnswer)
        self.assertEqual(action.answer, "(empty answer)")

    def test_fenced_json_is_parsed(self) -> None:
        policy = ModelPolicy(
            FakeModel(['```json\n{"name": "get_batch_info", "arguments": {"batch_id": "B-2"}}\n```'])
        )
        policy.reset({"task_id": "T-3"}, 7)
        action = policy.act(observation())
        self.assertIsInstance(action, ToolCall)
        self.assertEqual(action.args, {"batch_id": "B-2"})


if __name__ == "__main__":
    unittest.main()
