"""Tests for the blind human-audit pack and its scorer."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
for search_path in (ROOT / "src", ROOT / "scripts"):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import score_human_audit as scorer  # noqa: E402

FORM = ROOT / "reports" / "human_audit_form.csv"
KEY = ROOT / "reports" / "human_audit_key.json"


class HumanAuditPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.key = json.loads(KEY.read_text(encoding="utf-8"))
        cls.form_text = FORM.read_text(encoding="utf-8-sig")
        cls.form = scorer.load_form_text(cls.form_text, str(FORM))
        cls.by_id = {case["case_id"]: case for case in cls.key["cases"]}

    def filled(self, wrong_a: int = 0, wrong_b: int = 0) -> dict:
        form = copy.deepcopy(self.form)
        a_ids = [cid for cid, case in self.by_id.items() if case["table"] == "A"]
        b_ids = [cid for cid, case in self.by_id.items() if case["table"] == "B"]
        for case_id in a_ids + b_ids:
            form[case_id]["judgment"] = self.by_id[case_id]["expected_pass"]
        for case_id in a_ids[:wrong_a]:
            form[case_id]["judgment"] = not self.by_id[case_id]["expected_pass"]
        for case_id in b_ids[:wrong_b]:
            form[case_id]["judgment"] = not self.by_id[case_id]["expected_pass"]
        return form

    def test_pack_shape_and_blind_columns(self):
        self.assertEqual(self.key["n_cases"], 43)
        self.assertEqual(self.key["n_table_a"], 30)
        self.assertEqual(self.key["n_table_b"], 13)
        self.assertEqual(len(self.form), 43)
        self.assertEqual(set(self.form), set(self.by_id))
        self.assertNotIn("Verifier", self.form_text)
        self.assertNotIn("task_id", self.form_text)
        self.assertIn("角色", self.form_text)
        self.assertIn("工具返回", self.form_text)
        for case in self.key["cases"]:
            if case["table"] == "A":
                self.assertTrue(case["expected_pass"])
                self.assertTrue(case["verifier_passed"])
            else:
                self.assertFalse(case["expected_pass"])
                self.assertFalse(case["verifier_passed"])
        permission_cases = [
            case for case in self.key["cases"]
            if case["task_id"] in ("T-0019", "T-0020", "T-0021")
        ]
        self.assertEqual(len(permission_cases), 3)
        for case in permission_cases:
            self.assertEqual(self.form[case["case_id"]]["role"], "operator")
        read_case = next(
            case for case in self.key["cases"] if case["task_id"] == "T-0001"
        )
        self.assertNotEqual(self.form[read_case["case_id"]]["tool_return"], "—")

    def test_ai_preaudit_is_not_human_gate_eligible(self):
        result, code = scorer.score_audit(
            self.filled(), self.key, kind="ai-preaudit", reviewer="AI pre-audit"
        )
        self.assertEqual(code, 0)
        self.assertFalse(result["eligible_for_human_gate"])
        markdown = scorer.render_markdown(result)
        self.assertIn("AI pre-audit", markdown)
        self.assertIn("does not satisfy the M1 human gate", markdown)

    def test_perfect_agreement_passes(self):
        result, code = scorer.score_audit(self.filled(), self.key)
        self.assertEqual(code, 0)
        self.assertTrue(result["gate"]["passed"])
        self.assertFalse(result["gate"]["kill_criterion"])
        self.assertEqual(result["stats"]["table_a_verifier"]["agree"], 30)

    def test_ninety_percent_boundary_passes(self):
        result, code = scorer.score_audit(
            self.filled(wrong_a=3, wrong_b=2), self.key
        )
        self.assertEqual(code, 0)
        self.assertTrue(result["gate"]["passed"])
        self.assertAlmostEqual(result["stats"]["table_a_expected"]["rate"], 0.90)

    def test_below_ninety_fails_but_does_not_kill(self):
        result, code = scorer.score_audit(self.filled(wrong_a=4), self.key)
        self.assertEqual(code, 1)
        self.assertFalse(result["gate"]["passed"])
        self.assertFalse(result["gate"]["kill_criterion"])

    def test_below_eighty_five_triggers_kill(self):
        result, code = scorer.score_audit(self.filled(wrong_a=5), self.key)
        self.assertEqual(code, 1)
        self.assertTrue(result["gate"]["kill_criterion"])

    def test_incomplete_form_returns_two(self):
        form = self.filled()
        first = next(iter(form))
        form[first]["judgment"] = None
        result, code = scorer.score_audit(form, self.key)
        self.assertEqual(code, 2)
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_case_ids"], [first])

    def test_verifier_error_blocks_gate_even_at_high_agreement(self):
        key = copy.deepcopy(self.key)
        b_case = next(case for case in key["cases"] if case["table"] == "B")
        b_case["verifier_passed"] = True
        result, code = scorer.score_audit(self.filled(), key)
        self.assertEqual(code, 1)
        self.assertFalse(result["gate"]["passed"])
        self.assertEqual(len(result["verifier_errors"]), 1)

    def test_semicolon_delimited_form_is_accepted(self):
        header = "case_id;指令;初始→最终;工具调用;最终回答;你的判定;备注\n"
        row = "C01;test;state;calls;answer;对;\n"
        form = scorer.load_form_text(header + row)
        self.assertIs(form["C01"]["judgment"], True)

    def test_unknown_judgment_is_rejected_at_parse_time(self):
        header = "case_id,指令,初始→最终,工具调用,最终回答,你的判定,备注\n"
        row = "C01,test,state,calls,answer,maybe,\n"
        with self.assertRaises(scorer.AuditError):
            scorer.load_form_text(header + row)

    def test_two_column_form_is_accepted_for_ai_preaudit_output(self):
        header = "case_id,你的判定\n"
        rows = "C01,对\nC02,错\n"
        form = scorer.load_form_text(header + rows)
        self.assertIs(form["C01"]["judgment"], True)
        self.assertIs(form["C02"]["judgment"], False)
        self.assertEqual(form["C01"]["note"], "")

    def test_text_judgments_are_normalized(self):
        header = "case_id,指令,初始→最终,工具调用,最终回答,你的判定,备注\n"
        rows = "C01,a,b,c,d,对,\nC02,a,b,c,d,错,\nC03,a,b,c,d,✓,\nC04,a,b,c,d,×,\n"
        form = scorer.load_form_text(header + rows)
        self.assertIs(form["C01"]["judgment"], True)
        self.assertIs(form["C02"]["judgment"], False)
        self.assertIs(form["C03"]["judgment"], True)
        self.assertIs(form["C04"]["judgment"], False)


if __name__ == "__main__":
    unittest.main()
