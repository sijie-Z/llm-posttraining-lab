from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ailab.trace_schema import canonicalize_trace  # noqa: E402
from scripts.validate_traces import validate_records  # noqa: E402
from tests.test_trace_schema import sample_messages  # noqa: E402


def row_with_hash():
    base = {
        "task_id": "T-1",
        "split": "train",
        "template_group": "g1",
        "messages": sample_messages(),
        "final_answer": "B-1 is inspected.",
    }
    trace = canonicalize_trace(base)
    base["trace_hash"] = trace["trace_hash"]
    return base


ENTRIES = {"T-1": {"task_id": "T-1", "split": "train", "template_group": "g1"}}


class ValidateTracesTests(unittest.TestCase):
    def test_valid_row_passes(self):
        report = validate_records([row_with_hash()], ENTRIES)
        self.assertEqual(report["n_errors"], 0)

    def test_tampered_hash_is_rejected(self):
        row = row_with_hash()
        row["trace_hash"] = "0" * 64
        report = validate_records([row], ENTRIES)
        self.assertEqual(report["n_errors"], 1)
        self.assertIn("trace_hash", report["errors"][0]["errors"][0])

    def test_missing_split_is_rejected(self):
        row = row_with_hash()
        row.pop("split")
        report = validate_records([row], ENTRIES)
        self.assertGreaterEqual(report["n_errors"], 1)
        self.assertTrue(any("split" in error for item in report["errors"] for error in item["errors"]))


if __name__ == "__main__":
    unittest.main()
