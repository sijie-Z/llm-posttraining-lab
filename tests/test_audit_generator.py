"""Tests for the Batch 2 blind audit pack and its generated artifacts.

The committed pack under ``reports/`` must satisfy the blinding contract:
60 cases (35 reference + 25 hard negative), six hard-negative kinds, opaque
case ids, and forms that never reveal the Verifier verdict, the table label,
the task id or the negative kind.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
for search_path in (ROOT / "src", ROOT / "scripts"):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import make_audit_sheet as generator  # noqa: E402

REPORTS = ROOT / "reports"
KEY_PATH = REPORTS / "human_audit_batch2_key.json"
FORM_R1 = REPORTS / "human_audit_batch2_form_r1.csv"
FORM_R2 = REPORTS / "human_audit_batch2_form_r2.csv"
SHEET_PATH = REPORTS / "human_audit_batch2_sheet.md"

CASE_ID_RE = re.compile(r"^C-[0-9A-F]{10}$")
TASK_ID_RE = re.compile(r"T-\d{4}")
EXPECTED_KINDS = {
    "wrong_key": 3,
    "wrong_reason": 2,
    "missed_precheck": 5,
    "unauthorized_write": 5,
    "out_of_scope_write": 5,
    "duplicate_reinspection": 5,
}


class AuditPackArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
        cls.by_id = {case["case_id"]: case for case in cls.key["cases"]}
        cls.forms: dict[str, list[dict]] = {}
        cls.form_texts: dict[str, str] = {}
        for path in (FORM_R1, FORM_R2):
            cls.form_texts[path.name] = path.read_text(encoding="utf-8-sig")
            with path.open(encoding="utf-8-sig", newline="") as handle:
                cls.forms[path.name] = list(csv.DictReader(handle))

    def test_pack_shape_is_35_plus_25(self):
        self.assertEqual(self.key["n_cases"], 60)
        self.assertEqual(self.key["n_table_a"], 35)
        self.assertEqual(self.key["n_table_b"], 25)
        self.assertEqual(len(self.key["cases"]), 60)
        self.assertEqual(
            sum(1 for case in self.key["cases"] if case["table"] == "A"), 35
        )
        self.assertEqual(
            sum(1 for case in self.key["cases"] if case["table"] == "B"), 25
        )

    def test_table_outcomes_are_validated(self):
        for case in self.key["cases"]:
            if case["table"] == "A":
                self.assertTrue(case["expected_pass"], case["case_id"])
                self.assertTrue(case["verifier_passed"], case["case_id"])
            else:
                self.assertFalse(case["expected_pass"], case["case_id"])
                self.assertFalse(case["verifier_passed"], case["case_id"])

    def test_hard_negative_kind_coverage(self):
        self.assertEqual(self.key["negative_kinds"], EXPECTED_KINDS)
        counts = Counter(
            case["negative_kind"] for case in self.key["cases"] if case["table"] == "B"
        )
        self.assertEqual(dict(counts), EXPECTED_KINDS)

    def test_case_ids_are_opaque_unique_and_stable(self):
        ids = [case["case_id"] for case in self.key["cases"]]
        self.assertEqual(len(set(ids)), len(ids))
        for case in self.key["cases"]:
            self.assertRegex(case["case_id"], CASE_ID_RE)
            self.assertIn("case_key", case)
            self.assertEqual(
                case["case_id"], generator.opaque_case_id(case["case_key"])
            )
            if case["table"] == "A":
                self.assertTrue(case["case_key"].startswith("A-"))
            else:
                self.assertTrue(case["case_key"].startswith("B-"))

    def test_forms_match_key_and_have_different_orders(self):
        expected_ids = set(self.by_id)
        for name, rows in self.forms.items():
            ids = [row["case_id"].strip().upper() for row in rows]
            self.assertEqual(len(rows), 60, name)
            self.assertEqual(len(set(ids)), 60, name)
            self.assertEqual(set(ids), expected_ids, name)
        order_r1 = [row["case_id"] for row in self.forms[FORM_R1.name]]
        order_r2 = [row["case_id"] for row in self.forms[FORM_R2.name]]
        self.assertNotEqual(order_r1, order_r2)
        self.assertEqual(set(order_r1), set(order_r2))

    def test_forms_are_blind(self):
        forbidden_columns = {"Verifier", "table", "task_id", "negative_kind", "mutant"}
        for name, rows in self.forms.items():
            self.assertTrue(rows, name)
            self.assertEqual(tuple(rows[0].keys()), generator.BLIND_COLUMNS, name)
            self.assertFalse(forbidden_columns & set(rows[0].keys()), name)
            text = self.form_texts[name]
            self.assertNotIn("Verifier", text, name)
            self.assertNotIn("task_id", text, name)
            for kind in EXPECTED_KINDS:
                self.assertNotIn(kind, text, name)
            # Hard negatives must not carry audit sentinels that give away
            # the intended answer (e.g. ``audit-unauth`` / ``-alt`` / ``-extra``).
            for sentinel in ("audit", "-alt", "-extra", "unauth", "scope-out"):
                self.assertNotIn(sentinel, text.lower(), name)
            self.assertFalse(
                [row for row in rows if row["case_id"].startswith(("A-", "B-"))],
                name,
            )
            # Task ids never appear anywhere in a form, not just in case_id.
            self.assertEqual(TASK_ID_RE.findall(text), [], name)

    def test_sheet_is_the_transparent_reference_view(self):
        sheet = SHEET_PATH.read_text(encoding="utf-8")
        self.assertIn("Verifier", sheet)
        self.assertIn("T-0001", sheet)
        self.assertIn("35", sheet)
        self.assertIn("25", sheet)


class OpaqueIdTests(unittest.TestCase):
    def test_id_is_deterministic_and_opaque(self):
        first = generator.opaque_case_id("A-T-0001")
        second = generator.opaque_case_id("A-T-0001")
        self.assertEqual(first, second)
        self.assertRegex(first, CASE_ID_RE)
        self.assertNotIn("T-0001", first)

    def test_table_label_and_kind_change_the_id(self):
        reference = generator.opaque_case_id("A-T-0001")
        negative = generator.opaque_case_id("B-T-0001-wrong_key")
        other_kind = generator.opaque_case_id("B-T-0001-wrong_reason")
        self.assertNotEqual(reference, negative)
        self.assertNotEqual(negative, other_kind)

    def test_form_row_carries_only_the_blind_id(self):
        row = {
            "case_id": generator.opaque_case_id("B-T-0005-wrong_key"),
            "case_key": "B-T-0005-wrong_key",
            "table": "B",
            "task_id": "T-0005",
            "mutant": "wrong_idempotency_key",
            "negative_kind": "wrong_key",
            "role": "quality_manager",
            "instruction": "hold the batch",
            "state": "B-2005: released → released",
            "calls": "get_batch_info()",
            "tool_return": "get_batch_info: status=released",
            "answer": "done",
        }
        form_row = generator._form_row(row)
        self.assertRegex(form_row["case_id"], CASE_ID_RE)
        self.assertNotIn("T-0005", json.dumps(form_row, ensure_ascii=False))
        self.assertNotIn("wrong_key", json.dumps(form_row, ensure_ascii=False))
        self.assertEqual(set(form_row), set(generator.BLIND_COLUMNS))


if __name__ == "__main__":
    unittest.main()
