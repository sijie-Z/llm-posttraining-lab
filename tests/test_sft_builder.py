from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.build_sft_dataset import build_rows  # noqa: E402


def record(task_id="T-1", trial=0, answer="ok"):
    return {
        "task_id": task_id,
        "trial": trial,
        "split": "train",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "check"},
            {
                "role": "assistant",
                "content": '<tool_call>{"name": "get_batch_info", "arguments": {"batch_id": "B-1"}}</tool_call>',
            },
            {
                "role": "tool",
                "content": json.dumps({"status": "ok", "result": {"batch_id": "B-1"}}),
                "tool_call_id": "call_1",
            },
            {"role": "assistant", "content": answer},
        ],
        "final_answer": answer,
        "tokens_in": 10,
        "tokens_out": 5,
    }


ENTRIES = {
    "T-1": {"split": "train", "template_group": "g1"},
    "T-2": {"split": "dev", "template_group": "g2"},
}
TASKS = {
    "T-1": {"allowed_tools": ["get_batch_info"]},
    "T-2": {"allowed_tools": ["get_batch_info"]},
}


class SftBuilderTests(unittest.TestCase):
    def test_builds_train_row_with_hashes_and_ids(self):
        rows, report = build_rows(
            [record()],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["source_type"], "reference")
        self.assertEqual(row["messages"][2]["tool_calls"][0]["id"], "call_1")
        self.assertTrue(row["dataset_id"].startswith("sft-v1-"))
        self.assertEqual(report["n_tasks"], 1)
        self.assertEqual(report["n_groups"], 1)
        self.assertTrue(report["content_hash"])

    def test_rejects_non_train_and_caps_per_task(self):
        rows, report = build_rows(
            [record(), record(trial=1), record(task_id="T-2")],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=1,
            max_chars=20000,
            require_tool_call=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["dropped"].get("max_per_task"), 1)
        self.assertEqual(report["dropped"].get("not_train"), 1)

    def test_deduplicates_identical_trace(self):
        rows, report = build_rows(
            [record(), record(trial=1)],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["dropped"].get("duplicate_trace"), 1)

    def test_rejects_unaudited_reviewed_status_on_model_generated(self):
        with self.assertRaises(ValueError):
            build_rows(
                [record()],
                entries=ENTRIES,
                tasks_by_id=TASKS,
                source_type="model_generated",
                review_status="reviewed",
                max_per_task=5,
                max_chars=20000,
                require_tool_call=False,
            )

    def test_tokenizer_max_seq_len_drops_overlong_without_truncating(self):
        from tests.test_chat_protocol import FakeChatMLTokenizer

        tok = FakeChatMLTokenizer()
        rows, report = build_rows(
            [record()],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
            tokenizer=tok,
            profile="Qwen/Qwen3.5-9B",
            max_seq_len=50,
        )
        self.assertEqual(len(rows), 0)
        self.assertEqual(report["dropped"].get("too_long_tokens"), 1)


if __name__ == "__main__":
    unittest.main()
