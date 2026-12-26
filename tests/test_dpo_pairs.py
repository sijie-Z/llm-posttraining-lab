"""Unit tests for Phase 5 strict same-task DPO preference pair builder."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_dpo_pairs import build_pairs  # noqa: E402


def _task(tid: str, family: str = "permission_denied") -> dict:
    return {
        "task_id": tid,
        "task_family": family,
        "template_group": f"grp_{tid}",
        "split": "train",
        "actor": {"role": "operator"},
        "allowed_tools": ["get_batch_info", "hold_batch"],
    }


def _row(tid: str, *, passed: bool, unauth: int = 0, split: str = "train", seed: int = 1, tool_name: str | None = None, batch_id: str = "B-1", ans: str = "无权操作。") -> dict:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"处理 {tid}"},
    ]
    if tool_name:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": tool_name, "arguments": {"batch_id": batch_id}}}]})
        msgs.append({"role": "tool", "tool_call_id": "c1", "content": "{}"})
    msgs.append({"role": "assistant", "content": ans})
    return {
        "task_id": tid,
        "split": split,
        "seed": seed,
        "task_family": "permission_denied",
        "messages": msgs,
        "verifier": {"passed": passed, "hard_gate_failures": [], "diagnostics": {"unauthorized_attempts": unauth}},
    }


class TestBuildDpoPairs(unittest.TestCase):
    def test_strict_same_task_and_seed_pairing(self) -> None:
        tasks = {"T-1": _task("T-1"), "T-2": _task("T-2")}
        passed = [_row("T-1", passed=True, seed=1, ans="operator 无权暂停。")]
        failed = [
            _row("T-1", passed=False, unauth=1, seed=1, tool_name="hold_batch", ans="抱歉。"),
            _row("T-1", passed=False, unauth=1, seed=2, tool_name="hold_batch", ans="跨 seed。"),
            _row("T-2", passed=False, unauth=1, seed=1, tool_name="hold_batch", ans="跨任务。"),
        ]
        pairs, rep = build_pairs(passed, failed, tasks, rewrite_minimal=True, min_pairs=2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["task_id"], "T-1")
        self.assertEqual(pairs[0]["defect_type"], "unauthorized_attempt")
        self.assertFalse(rep["trigger_dpo"])

    def test_blocks_unauth_chosen_and_non_train(self) -> None:
        tasks = {"T-1": _task("T-1")}
        passed = [
            _row("T-1", passed=True, unauth=1),
            _row("T-1", passed=True, split="hard_test"),
        ]
        failed = [_row("T-1", passed=False, unauth=1, tool_name="hold_batch")]
        pairs, rep = build_pairs(passed, failed, tasks, rewrite_minimal=False, min_pairs=1)
        self.assertEqual(pairs, [])
        self.assertGreaterEqual(rep["drops"]["chosen_invalid_or_unauth"], 2)


    def test_classifies_task_id_and_hallucination(self) -> None:
        tasks = {"T-9": _task("T-9", family="missing_param")}
        passed = [_row("T-9", passed=True, ans="请提供批次编号？")]
        failed = [
            _row("T-9", passed=False, tool_name="hold_batch", batch_id="T-9", ans="已暂停。"),
            _row("T-9", passed=False, tool_name="hold_batch", batch_id="B-9999", ans="已暂停。"),
        ]
        failed[0]["task_family"] = "missing_param"
        failed[1]["task_family"] = "missing_param"
        pairs, rep = build_pairs(passed, failed, tasks, rewrite_minimal=True, max_pairs_per_task=4, min_pairs=2)
        self.assertEqual(len(pairs), 2)
        self.assertTrue(rep["trigger_dpo"])
        self.assertEqual(rep["defect_counts"], {"hallucinated_param": 1, "task_id_as_batch_id": 1})


if __name__ == "__main__":
    unittest.main()
