"""Tests for dual human review: Cohen's kappa, adjudication and the dual gate.

The tests drive the real Batch 2 key and blind forms through
``score_dual_audit`` with synthetic filled copies.  Every temporary file stays
inside the repository's ``.scratch/`` folder and is removed afterwards.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
for search_path in (ROOT / "src", ROOT / "scripts"):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import score_human_audit as scorer  # noqa: E402

KEY_PATH = ROOT / "reports" / "human_audit_batch2_key.json"
FORM_R1 = ROOT / "reports" / "human_audit_batch2_form_r1.csv"
FORM_R2 = ROOT / "reports" / "human_audit_batch2_form_r2.csv"


class DualReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
        cls.by_id = {case["case_id"]: case for case in cls.key["cases"]}
        cls.a_ids = [
            case["case_id"] for case in cls.key["cases"] if case["table"] == "A"
        ]
        cls.b_ids = [
            case["case_id"] for case in cls.key["cases"] if case["table"] == "B"
        ]
        scratch = ROOT / ".scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        cls.tmp_obj = tempfile.TemporaryDirectory(
            prefix="dual_review_", dir=str(scratch)
        )
        cls.tmp = pathlib.Path(cls.tmp_obj.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_obj.cleanup()

    # -- helpers ---------------------------------------------------------

    def _filled_rows(
        self,
        source: pathlib.Path,
        overrides: dict[str, bool] | None = None,
        blanks: set[str] | None = None,
        drop: str | None = None,
    ) -> tuple[list[str], list[dict]]:
        overrides = overrides or {}
        blanks = blanks or set()
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        if drop is not None:
            rows = [row for row in rows if row["case_id"].strip().upper() != drop]
        for row in rows:
            case_id = row["case_id"].strip().upper()
            value = overrides.get(case_id, self.by_id[case_id]["expected_pass"])
            row["你的判定"] = "" if case_id in blanks else ("对" if value else "错")
        return fields, rows

    def _write_form(
        self,
        name: str,
        source: pathlib.Path = FORM_R1,
        overrides: dict[str, bool] | None = None,
        blanks: set[str] | None = None,
        drop: str | None = None,
    ) -> pathlib.Path:
        fields, rows = self._filled_rows(source, overrides, blanks, drop)
        path = self.tmp / name
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _score(self, form_a: pathlib.Path, form_b: pathlib.Path, **kwargs):
        return scorer.score_dual_audit(
            form_a,
            form_b,
            KEY_PATH,
            "reviewer-a",
            "reviewer-b",
            **kwargs,
        )

    # -- passing scenarios ----------------------------------------------

    def test_perfect_agreement_passes_the_dual_gate(self):
        form_a = self._write_form("perfect_a.csv", FORM_R1)
        form_b = self._write_form("perfect_b.csv", FORM_R2)
        result, code = self._score(form_a, form_b)
        self.assertEqual(code, 0)
        self.assertTrue(result["complete"])
        self.assertTrue(result["dual_gate"]["passed"])
        self.assertTrue(result["eligible_for_human_gate"])
        self.assertEqual(result["kappa"]["kappa"], 1.0)
        self.assertEqual(result["kappa"]["n"], 60)
        for reviewer in ("a", "b"):
            stats = result["per_reviewer"][reviewer]["stats"]
            self.assertEqual(stats["table_a_expected"]["agree"], 35)
            self.assertEqual(stats["table_a_expected"]["n"], 35)
            self.assertEqual(stats["table_b_expected"]["agree"], 25)
            self.assertEqual(stats["table_b_expected"]["n"], 25)
            self.assertTrue(result["per_reviewer"][reviewer]["gate"]["passed"])

    def test_all_yes_cannot_pass_with_zero_hard_negatives(self):
        # Both reviewers mark every case 对: table A is 35/35, but every hard
        # negative is wrong.  The old gate only checked table A and passed.
        all_yes = {case_id: True for case_id in self.by_id}
        form_a = self._write_form("all_yes_a.csv", FORM_R1, overrides=all_yes)
        form_b = self._write_form("all_yes_b.csv", FORM_R2, overrides=all_yes)
        result, code = self._score(form_a, form_b)
        self.assertEqual(code, 1)
        self.assertFalse(result["dual_gate"]["passed"])
        self.assertFalse(result["eligible_for_human_gate"])
        self.assertFalse(result["dual_gate"]["checks"]["table_b"])
        self.assertEqual(
            result["tables"]["B"]["human_a_vs_expected"]["agree"], 0
        )
        self.assertTrue(
            any("table B" in failure for failure in result["dual_gate"]["failures"])
        )

    def test_ai_preaudit_never_satisfies_the_human_gate(self):
        form_a = self._write_form("preaudit_a.csv", FORM_R1)
        form_b = self._write_form("preaudit_b.csv", FORM_R2)
        result, code = self._score(form_a, form_b, kind="ai-preaudit")
        self.assertEqual(code, 0)
        self.assertTrue(result["dual_gate"]["passed"])
        self.assertFalse(result["eligible_for_human_gate"])

    # -- disagreement and adjudication ----------------------------------

    def test_disagreement_requires_adjudication(self):
        flip = self.b_ids[0]
        form_a = self._write_form("disagree_a.csv", FORM_R1)
        form_b = self._write_form(
            "disagree_b.csv",
            FORM_R2,
            overrides={flip: not self.by_id[flip]["expected_pass"]},
        )
        result, code = self._score(form_a, form_b)
        self.assertEqual(code, 1)
        self.assertFalse(result["dual_gate"]["passed"])
        self.assertTrue(result["dual_gate"]["unadjudicated"])
        self.assertEqual(
            [row["case_id"] for row in result["human_human_disagreements"]], [flip]
        )
        self.assertFalse(result["eligible_for_human_gate"])

    def test_adjudication_of_the_disagreement_completes_the_gate(self):
        flip = self.b_ids[0]
        form_a = self._write_form("adj_a.csv", FORM_R1)
        form_b = self._write_form(
            "adj_b.csv",
            FORM_R2,
            overrides={flip: not self.by_id[flip]["expected_pass"]},
        )
        label = "对" if self.by_id[flip]["expected_pass"] else "错"
        adjudication = self.tmp / "adjudication.csv"
        adjudication.write_text(
            f"case_id,判定\n{flip},{label}\n", encoding="utf-8-sig"
        )
        result, code = self._score(
            form_a, form_b, adjudication_path=adjudication
        )
        self.assertEqual(code, 0)
        self.assertTrue(result["dual_gate"]["passed"])
        self.assertTrue(result["eligible_for_human_gate"])
        self.assertEqual(result["adjudicated"]["n"], 1)
        self.assertEqual(result["adjudicated"]["case_ids"], [flip])
        self.assertEqual(
            result["adjudicated"]["table_b_expected"]["agree"], 25
        )

    def test_adjudication_must_cover_exactly_the_disagreements(self):
        flip = self.b_ids[0]
        other = self.b_ids[1]
        form_a = self._write_form("adj_mismatch_a.csv", FORM_R1)
        form_b = self._write_form(
            "adj_mismatch_b.csv",
            FORM_R2,
            overrides={flip: not self.by_id[flip]["expected_pass"]},
        )
        adjudication = self.tmp / "adjudication_mismatch.csv"
        adjudication.write_text(
            f"case_id,判定\n{other},对\n", encoding="utf-8-sig"
        )
        result, code = self._score(
            form_a, form_b, adjudication_path=adjudication
        )
        self.assertEqual(code, 2)
        self.assertFalse(result["complete"])
        self.assertFalse(result["dual_gate"]["passed"])

    # -- invalid or failing scenarios -----------------------------------

    def test_incomplete_form_returns_two(self):
        blank = self.a_ids[0]
        form_a = self._write_form("incomplete_a.csv", FORM_R1, blanks={blank})
        form_b = self._write_form("incomplete_b.csv", FORM_R2)
        result, code = self._score(form_a, form_b)
        self.assertEqual(code, 2)
        self.assertFalse(result["complete"])
        self.assertIn(blank, result["missing_case_ids"])
        self.assertFalse(result["dual_gate"]["passed"])

    def test_mismatched_case_sets_return_two(self):
        form_a = self._write_form("mismatch_a.csv", FORM_R1)
        form_b = self._write_form(
            "mismatch_b.csv", FORM_R2, drop=self.a_ids[0]
        )
        result, code = self._score(form_a, form_b)
        self.assertEqual(code, 2)
        self.assertFalse(result["complete"])
        self.assertFalse(result["validation"]["ok"])
        self.assertFalse(result["dual_gate"]["passed"])

    def test_low_accuracy_fails_the_per_reviewer_gate(self):
        wrong = {case_id: not self.by_id[case_id]["expected_pass"] for case_id in self.a_ids[:4]}
        form_a = self._write_form("low_a.csv", FORM_R1)
        form_b = self._write_form("low_b.csv", FORM_R2, overrides=wrong)
        result, code = self._score(form_a, form_b)
        self.assertEqual(code, 1)
        self.assertFalse(result["dual_gate"]["passed"])
        self.assertFalse(result["per_reviewer"]["b"]["gate"]["passed"])
        self.assertTrue(result["per_reviewer"]["a"]["gate"]["passed"])
        self.assertEqual(
            result["per_reviewer"]["b"]["stats"]["table_a_expected"]["agree"], 31
        )

    def test_invalid_thresholds_are_rejected(self):
        form_a = self._write_form("threshold_a.csv", FORM_R1)
        form_b = self._write_form("threshold_b.csv", FORM_R2)
        with self.assertRaises(scorer.AuditError):
            self._score(form_a, form_b, min_kappa=1.5)
        with self.assertRaises(scorer.AuditError):
            self._score(form_a, form_b, min_agreement=-0.1)


if __name__ == "__main__":
    unittest.main()
