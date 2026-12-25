from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.build_sft_dataset import build_rows  # noqa: E402
from scripts.validate_sft_dataset import check_dataset, check_tokenizer  # noqa: E402
from tests.test_chat_protocol import FakeChatMLTokenizer  # noqa: E402
from tests.test_sft_builder import ENTRIES, TASKS, record  # noqa: E402


class SftValidatorTests(unittest.TestCase):
    def test_built_row_passes(self):
        rows, _ = build_rows(
            [record()],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
        )
        report = check_dataset(rows, None, None)
        self.assertEqual(report["errors"], [])

    def test_mismatched_tool_call_id_is_rejected(self):
        rows, _ = build_rows(
            [record()],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
        )
        rows[0]["messages"][2]["tool_calls"][0]["id"] = "wrong"
        report = check_dataset(rows, None, None)
        self.assertTrue(any("no tool message" in error for error in report["errors"]))

    def test_truncated_row_ending_with_tool_message_is_rejected(self):
        rows, _ = build_rows(
            [record()],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
        )
        rows[0]["messages"].pop()  # drop final assistant answer
        report = check_dataset(rows, None, None)
        self.assertTrue(any("final message" in error for error in report["errors"]))

    def test_check_tokenizer_runs_protocol_replay_and_stats(self):
        rows, _ = build_rows(
            [record()],
            entries=ENTRIES,
            tasks_by_id=TASKS,
            source_type="reference",
            review_status="reference",
            max_per_task=5,
            max_chars=20000,
            require_tool_call=False,
        )
        tok_report = check_tokenizer(
            rows,
            "Qwen/Qwen3.5-9B",
            profile="Qwen/Qwen3.5-9B",
            tokenizer_obj=FakeChatMLTokenizer(),
        )
        self.assertEqual(tok_report["errors"], [])
        self.assertEqual(tok_report["checked"], 1)
        self.assertEqual(tok_report["mask_sources"].get("chatml_offset_mapping"), 1)
        self.assertIsNotNone(tok_report["token_length_stats"])


if __name__ == "__main__":
    unittest.main()
