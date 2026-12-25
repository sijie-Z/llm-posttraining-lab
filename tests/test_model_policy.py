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
        assistant_calls = [
            message
            for message in model.calls[1]
            if message.get("role") == "assistant" and message.get("tool_calls")
        ]
        self.assertTrue(assistant_calls)
        tool_messages = [
            message for message in model.calls[1] if message.get("role") == "tool"
        ]
        self.assertEqual(
            assistant_calls[0]["tool_calls"][0]["id"],
            tool_messages[0]["tool_call_id"],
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

    def test_qwen3_xml_tool_call_and_dict_arguments_in_history(self) -> None:
        model = FakeModel(
            [
                "<tool_call>\n<function=get_batch_info>\n<parameter=batch_id>\nB-9\n</parameter>\n</function>\n</tool_call>",
                "<think>\n\n</think>\n\n批次 B-9 正常。",
            ]
        )
        policy = ModelPolicy(model, protocol="qwen3_xml")
        policy.reset({"task_id": "T-9"}, 42, trial_index=0)
        first = policy.act(observation())
        self.assertIsInstance(first, ToolCall)
        self.assertEqual(first.tool, "get_batch_info")
        self.assertEqual(first.args, {"batch_id": "B-9"})
        history = [
            {
                "tool": "get_batch_info",
                "args": {"batch_id": "B-9"},
                "status": "ok",
                "result": {"id": "B-9", "status": "inspected"},
            }
        ]
        second = policy.act(observation(history=history, step=1))
        self.assertIsInstance(second, FinalAnswer)
        self.assertEqual(second.answer, "批次 B-9 正常。")
        # History tool_calls arguments must stay a dict for Qwen3.5 |items Jinja template.
        assistant_call_msg = [m for m in model.calls[1] if m.get("tool_calls")][0]
        self.assertIsInstance(
            assistant_call_msg["tool_calls"][0]["function"]["arguments"], dict
        )
        # System prompt under qwen3_xml must not emit contradictory JSON example.
        self.assertNotIn('{"name":', model.calls[0][0]["content"])

    def test_deterministic_task_seed_pairing_independent_of_task_order(self) -> None:
        class SeedCaptureModel:
            def __init__(self) -> None:
                self.seeds: list[int] = []

            def generate(self, messages, *, max_new_tokens, temperature, top_p, seed, tools=None):
                del messages, max_new_tokens, temperature, top_p, tools
                self.seeds.append(seed)
                return "done", {"tokens_in": 1, "tokens_out": 1}

        m1 = SeedCaptureModel()
        p1 = ModelPolicy(m1)
        p1.reset({"task_id": "T-A"}, 42, trial_index=0)
        p1.act(observation(step=0))
        p1.reset({"task_id": "T-B"}, 42, trial_index=0)
        p1.act(observation(step=0))
        p1.reset({"task_id": "T-B"}, 42, trial_index=1)
        p1.act(observation(step=0))

        # Run T-B alone (simulating --resume or subset eval): seeds for T-B must match identically!
        m2 = SeedCaptureModel()
        p2 = ModelPolicy(m2)
        p2.reset({"task_id": "T-B"}, 42, trial_index=0)
        p2.act(observation(step=0))
        p2.reset({"task_id": "T-B"}, 42, trial_index=1)
        p2.act(observation(step=0))

        self.assertEqual(m1.seeds[1:], m2.seeds)


if __name__ == "__main__":
    unittest.main()
