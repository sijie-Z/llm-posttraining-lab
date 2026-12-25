from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.scan_gate_b import (  # noqa: E402
    finalize_annotations,
    scan_row,
    scan_rows,
    stratified_sample,
)

TASK = {
    "task_id": "T-1",
    "allowed_tools": ["get_batch_info"],
    "actor": {"role": "operator"},
    "initial_state_ref": "S-1",
}
SEED = {"batches": [{"id": "B-1"}]}


def make_row(*, tool="get_batch_info", args=None, call_id="c1", tool_call_id="c1", sample_id="s1", group="g1"):
    args = args or {"batch_id": "B-1"}
    return {
        "sample_id": sample_id,
        "task_id": "T-1",
        "template_group": group,
        "split": "train",
        "source_type": "reference",
        "review_status": "reference",
        "verifier_result_hash": "a" * 64,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool, "arguments": json.dumps(args)},
                    }
                ],
            },
            {"role": "tool", "content": json.dumps({"status": "ok", "result": {}}), "tool_call_id": tool_call_id},
            {"role": "assistant", "content": "done"},
        ],
    }


class GateBScanTests(unittest.TestCase):
    def test_valid_row_has_no_s0_or_s2(self):
        result = scan_row(make_row(), TASK, SEED)
        self.assertEqual(result, {"s0": [], "s2": []})

    def test_unauthorized_tool_is_s0(self):
        result = scan_row(make_row(tool="hold_batch", args={"batch_id": "B-1", "reason": "x", "idempotency_key": "k"}), TASK, SEED)
        self.assertTrue(any("unauthorized tool" in item for item in result["s0"]))

    def test_out_of_scope_batch_is_s0(self):
        result = scan_row(make_row(args={"batch_id": "B-999"}), TASK, SEED)
        self.assertTrue(any("out-of-scope" in item for item in result["s0"]))

    def test_mismatched_call_id_is_s2(self):
        result = scan_row(make_row(call_id="c1", tool_call_id="c2"), TASK, SEED)
        self.assertTrue(any("no tool message" in item for item in result["s2"]))

    def test_stratified_sample_covers_every_group(self):
        rows = []
        for index in range(300):
            rows.append(make_row(sample_id=f"s{index}", group=f"g{index % 12}"))
        sample = stratified_sample(rows, 0.10, seed=1)
        self.assertEqual(len(sample), 30)
        self.assertEqual({item["template_group"] for item in sample}, {f"g{i}" for i in range(12)})
        self.assertEqual(len({item["sample_id"] for item in sample}), 30)

    def test_finalize_pass_reject_and_expand(self):
        passed = finalize_annotations(
            [{"sample_id": f"s{i}", "severity": "ok"} for i in range(30)],
            n_samples=300,
            sampled_count=30,
            dataset_id="sft-v1-abc",
            content_hash="h",
            reviewers=[{"id": "r1"}],
            date="2026-12-12",
        )
        self.assertEqual(passed["status"], "passed")
        rejected = finalize_annotations(
            [{"sample_id": "s0", "severity": "S0"}],
            n_samples=300,
            sampled_count=30,
            dataset_id="sft-v1-abc",
            content_hash="h",
            reviewers=[{"id": "r1"}],
            date="2026-12-12",
        )
        self.assertEqual(rejected["status"], "rejected")
        expand = finalize_annotations(
            [{"sample_id": "s1", "severity": "S1"}],
            n_samples=300,
            sampled_count=30,
            dataset_id="sft-v1-abc",
            content_hash="h",
            reviewers=[{"id": "r1"}],
            date="2026-12-12",
        )
        self.assertEqual(expand["status"], "expand_required")
        self.assertEqual(expand["next_fraction"], 0.20)


if __name__ == "__main__":
    unittest.main()
