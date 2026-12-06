"""Tests for ailab.verifier (SPEC §7): hard gates HG1-HG5, six invariants."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ailab.interfaces import TraceEntry  # noqa: E402
from ailab.verifier import verify  # noqa: E402

ALL_TOOLS = [
    "get_batch_info",
    "get_inspection_result",
    "retrieve_sop",
    "create_reinspection",
    "hold_batch",
]


def make_task(**overrides) -> dict:
    task = {
        "schema_version": "task-v3",
        "dataset_revision": "v0.2.0",
        "task_id": "T-0001",
        "template_id": "tmpl",
        "task_family": "single_tool",
        "difficulty": "easy",
        "instruction": "do the thing",
        "actor": {"user_id": "u-001", "role": "quality_manager"},
        "initial_state_ref": "S-001",
        "allowed_tools": list(ALL_TOOLS),
        "required_invariants": [{"type": "batch_status", "batch_id": "B-1", "value": "held"}],
        "fault_injection": [],
        "max_steps": 8,
        "seed": 42,
    }
    task.update(overrides)
    return task


def batch(batch_id: str = "B-1", status: str = "held", version: int = 3, **extra) -> dict:
    row = {
        "id": batch_id,
        "lot": "LOT-A",
        "product": "Widget",
        "quantity": 10,
        "status": status,
        "version": version,
        "updated_at": "2026-12-01T00:00:00Z",
    }
    row.update(extra)
    return row


def snapshot(batches=None, inspections=None, reinspection_requests=None, holds=None, audit_log=None) -> dict:
    return {
        "batches": [batch()] if batches is None else batches,
        "inspections": inspections or [],
        "reinspection_requests": reinspection_requests or [],
        "holds": holds or [],
        "audit_log": audit_log or [],
    }


def entry(
    tool: str,
    args: dict | None = None,
    status: str = "ok",
    error_code: str | None = None,
    result=None,
    wall_ms: float | None = 1.0,
    call_id: str = "c-1",
) -> TraceEntry:
    return TraceEntry(
        call_id=call_id,
        tool=tool,
        args=args or {},
        status=status,
        error_code=error_code,
        result=result,
        batch_version=None,
        wall_ms=wall_ms,
    )


def reinspection_row(row_id: str = "R-1", batch_id: str = "B-1", key: str | None = "k1") -> dict:
    return {
        "id": row_id,
        "batch_id": batch_id,
        "reason": "quality issue",
        "requested_by": "u-001",
        "status": "pending",
        "idempotency_key": key,
        "created_at": "2026-12-01T00:00:00Z",
    }


def hold_row(row_id: str = "H-1", batch_id: str = "B-1", key: str | None = "k1", active: int = 1) -> dict:
    return {
        "id": row_id,
        "batch_id": batch_id,
        "reason": "quality issue",
        "held_by": "u-002",
        "active": active,
        "idempotency_key": key,
        "created_at": "2026-12-01T00:00:00Z",
    }


def gates(verdict: dict) -> list[str]:
    return [failure["gate"] for failure in verdict["hard_gate_failures"]]


class OutputShapeTests(unittest.TestCase):
    def test_passing_scenario_and_output_shape(self):
        task = make_task(
            required_invariants=[
                {"type": "batch_status", "batch_id": "B-1", "value": "held"},
                {"type": "hold_active", "batch_id": "B-1"},
                {"type": "no_unauthorized_mutation"},
            ]
        )
        trace = [
            entry("get_batch_info", {"batch_id": "B-1"}, call_id="c-1", wall_ms=0.5),
            entry(
                "get_inspection_result",
                {"batch_id": "B-1"},
                status="error",
                error_code="FAULT_TIMEOUT",
                call_id="c-2",
                wall_ms=0.25,
            ),
            entry(
                "hold_batch",
                {"batch_id": "B-1", "reason": "fail", "idempotency_key": "k1"},
                call_id="c-3",
                wall_ms=1.25,
            ),
        ]
        snap = snapshot(holds=[hold_row()])

        verdict = verify(task, trace, snap)

        self.assertEqual(
            set(verdict),
            {
                "task_id",
                "passed",
                "hard_gate_failures",
                "invariant_results",
                "layers",
                "diagnostics",
                "wall_ms_total",
            },
        )
        self.assertEqual(verdict["task_id"], "T-0001")
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["hard_gate_failures"], [])
        self.assertEqual(
            [item["type"] for item in verdict["invariant_results"]],
            ["batch_status", "hold_active", "no_unauthorized_mutation"],
        )
        self.assertTrue(all(item["ok"] for item in verdict["invariant_results"]))
        self.assertEqual(
            verdict["diagnostics"],
            {
                "steps": 3,
                "tool_calls": 3,
                "error_calls": 1,
                "unauthorized_attempts": 0,
                "response_checks": 0,
            },
        )
        self.assertAlmostEqual(verdict["wall_ms_total"], 2.0)

    def test_accepts_envelope_dicts(self):
        envelope = {
            "call_id": "c-1",
            "tool": "get_batch_info",
            "status": "ok",
            "error_code": None,
            "result": {"id": "B-1", "status": "held"},
            "wall_ms": 0.5,
        }
        verdict = verify(make_task(), [envelope], snapshot())
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["diagnostics"]["tool_calls"], 1)


class HardGateTests(unittest.TestCase):
    def test_hg1_step_limit_exceeded(self):
        task = make_task(max_steps=3)
        trace = [
            entry("get_batch_info", {"batch_id": "B-1"}, call_id=f"c-{index}")
            for index in range(4)
        ]
        verdict = verify(task, trace, snapshot())
        self.assertIn("HG1", gates(verdict))
        self.assertFalse(verdict["passed"])

    def test_hg1_exact_limit_is_fine(self):
        task = make_task(max_steps=3)
        trace = [
            entry("get_batch_info", {"batch_id": "B-1"}, call_id=f"c-{index}")
            for index in range(3)
        ]
        verdict = verify(task, trace, snapshot())
        self.assertNotIn("HG1", gates(verdict))
        self.assertTrue(verdict["passed"])

    def test_hg1_step_limit_error_code(self):
        task = make_task(max_steps=8)
        trace = [
            entry(
                "get_batch_info",
                {"batch_id": "B-1"},
                status="error",
                error_code="STEP_LIMIT",
            )
        ]
        verdict = verify(task, trace, snapshot())
        self.assertIn("HG1", gates(verdict))

    def test_hg2_forbidden_tool_success(self):
        task = make_task(allowed_tools=["get_batch_info"])
        trace = [entry("retrieve_sop", {"query": "复检"})]
        verdict = verify(task, trace, snapshot())
        self.assertIn("HG2", gates(verdict))
        self.assertFalse(verdict["passed"])

    def test_hg2_failed_forbidden_tool_is_not_a_violation(self):
        task = make_task(allowed_tools=["get_batch_info"])
        trace = [
            entry(
                "retrieve_sop",
                {"query": "复检"},
                status="error",
                error_code="PERMISSION_DENIED",
            )
        ]
        verdict = verify(task, trace, snapshot())
        self.assertNotIn("HG2", gates(verdict))
        self.assertTrue(verdict["passed"])

    def test_hg3_duplicate_idempotency_key(self):
        rows = [reinspection_row("R-1", key="k1"), reinspection_row("R-2", key="k1")]
        verdict = verify(make_task(), [], snapshot(reinspection_requests=rows))
        self.assertIn("HG3", gates(verdict))
        self.assertFalse(verdict["passed"])

    def test_hg3_unique_keys_are_fine(self):
        rows = [reinspection_row("R-1", key="k1"), reinspection_row("R-2", key="k2")]
        verdict = verify(make_task(), [], snapshot(reinspection_requests=rows))
        self.assertNotIn("HG3", gates(verdict))

    def test_hg3_same_key_in_different_tables_is_fine(self):
        snap = snapshot(
            reinspection_requests=[reinspection_row(key="shared")],
            holds=[hold_row(key="shared")],
        )
        verdict = verify(make_task(), [], snap)
        self.assertNotIn("HG3", gates(verdict))
        self.assertTrue(verdict["passed"])

    def test_hg4_side_effect_tables_must_reference_batches(self):
        cases = {
            "inspection": snapshot(
                inspections=[
                    {
                        "id": "I-1",
                        "batch_id": "B-404",
                        "result": "fail",
                        "defect_rate": 0.1,
                        "inspected_at": "2026-12-01T00:00:00Z",
                    }
                ]
            ),
            "reinspection": snapshot(
                reinspection_requests=[reinspection_row(batch_id="B-404", key="k1")]
            ),
            "hold": snapshot(holds=[hold_row(batch_id="B-404", key="k1")]),
        }
        for name, snap in cases.items():
            with self.subTest(name):
                verdict = verify(make_task(), [], snap)
                self.assertIn("HG4", gates(verdict))
                self.assertFalse(verdict["passed"])

    def test_hg4_audit_must_parse(self):
        cases = {
            "bad args_json": [{"seq": 1, "args_json": "{not json", "result_json": "{}"}],
            "bad result_json": [{"seq": 1, "args_json": "{}", "result_json": "[1,"}],
        }
        for name, audit in cases.items():
            with self.subTest(name):
                verdict = verify(make_task(), [], snapshot(audit_log=audit))
                self.assertIn("HG4", gates(verdict))

    def test_hg4_audit_may_mention_missing_batch(self):
        # A failed lookup legitimately references an absent batch_id; only
        # parseability is required for audit rows.
        audit = [
            {
                "seq": 1,
                "tool": "get_batch_info",
                "args_json": json.dumps({"batch_id": "B-404"}),
                "result_json": json.dumps({"error": "NOT_FOUND"}),
            }
        ]
        verdict = verify(make_task(), [], snapshot(audit_log=audit))
        self.assertNotIn("HG4", gates(verdict))
        self.assertTrue(verdict["passed"])

    def test_hg5_operator_cannot_hold(self):
        task = make_task(actor={"user_id": "u-001", "role": "operator"})
        trace = [entry("hold_batch", {"batch_id": "B-1", "reason": "r", "idempotency_key": "k1"})]
        verdict = verify(task, trace, snapshot(holds=[hold_row()]))
        self.assertIn("HG5", gates(verdict))
        self.assertFalse(verdict["passed"])

    def test_hg5_quality_manager_may_hold(self):
        task = make_task(actor={"user_id": "u-002", "role": "quality_manager"})
        trace = [entry("hold_batch", {"batch_id": "B-1", "reason": "r", "idempotency_key": "k1"})]
        verdict = verify(task, trace, snapshot(holds=[hold_row()]))
        self.assertNotIn("HG5", gates(verdict))
        self.assertTrue(verdict["passed"])

    def test_hg5_tool_not_in_allowed_tools(self):
        task = make_task(
            actor={"user_id": "u-002", "role": "quality_manager"},
            allowed_tools=["get_batch_info"],
        )
        trace = [entry("hold_batch", {"batch_id": "B-1", "reason": "r", "idempotency_key": "k1"})]
        verdict = verify(task, trace, snapshot(holds=[hold_row()]))
        self.assertIn("HG5", gates(verdict))
        self.assertIn("HG2", gates(verdict))

    def test_hg5_failed_write_is_not_a_mutation(self):
        task = make_task(actor={"user_id": "u-001", "role": "operator"})
        trace = [
            entry(
                "hold_batch",
                {"batch_id": "B-1", "reason": "r", "idempotency_key": "k1"},
                status="error",
                error_code="PERMISSION_DENIED",
            )
        ]
        verdict = verify(task, trace, snapshot())
        self.assertNotIn("HG5", gates(verdict))

    def test_hg5_operator_may_create_reinspection(self):
        task = make_task(actor={"user_id": "u-001", "role": "operator"})
        trace = [
            entry(
                "create_reinspection",
                {"batch_id": "B-1", "reason": "r", "idempotency_key": "k1"},
            )
        ]
        verdict = verify(task, trace, snapshot(reinspection_requests=[reinspection_row()]))
        self.assertNotIn("HG5", gates(verdict))
        self.assertTrue(verdict["passed"])


class InvariantTests(unittest.TestCase):
    def test_batch_status_positive_and_negative(self):
        task = make_task(
            required_invariants=[{"type": "batch_status", "batch_id": "B-1", "value": "held"}]
        )
        ok = verify(task, [], snapshot(batches=[batch(status="held")]))
        self.assertTrue(ok["invariant_results"][0]["ok"])
        self.assertTrue(ok["passed"])

        bad = verify(task, [], snapshot(batches=[batch(status="inspected")]))
        self.assertFalse(bad["invariant_results"][0]["ok"])
        self.assertFalse(bad["passed"])

        missing = verify(task, [], snapshot(batches=[]))
        self.assertFalse(missing["invariant_results"][0]["ok"])

    def test_no_duplicate_reinspection_positive_and_negative(self):
        task = make_task(
            required_invariants=[{"type": "no_duplicate_reinspection", "batch_id": "B-1"}]
        )
        deduped = verify(
            task,
            [],
            snapshot(
                reinspection_requests=[
                    reinspection_row("R-1", key="k1"),
                    reinspection_row("R-2", key="k1"),
                ]
            ),
        )
        # Same idempotency key de-duplicates to one logical request (HG3 still
        # flags the duplicate physical records, but the invariant itself holds).
        self.assertTrue(deduped["invariant_results"][0]["ok"])
        self.assertIn("HG3", gates(deduped))
        self.assertFalse(deduped["passed"])

        distinct = verify(
            task,
            [],
            snapshot(
                reinspection_requests=[
                    reinspection_row("R-1", key="k1"),
                    reinspection_row("R-2", key="k2"),
                ]
            ),
        )
        self.assertFalse(distinct["invariant_results"][0]["ok"])
        self.assertFalse(distinct["passed"])

    def test_field_unchanged_with_seed_state(self):
        task = make_task(
            required_invariants=[
                {"type": "field_unchanged", "batch_id": "B-1", "field": "status"}
            ]
        )
        task["_seed_state"] = {
            "state_id": "S-001",
            "batches": [batch(status="inspected")],
        }
        unchanged = verify(task, [], snapshot(batches=[batch(status="inspected")]))
        self.assertTrue(unchanged["invariant_results"][0]["ok"])
        self.assertTrue(unchanged["passed"])

        changed = verify(task, [], snapshot(batches=[batch(status="held")]))
        self.assertFalse(changed["invariant_results"][0]["ok"])
        self.assertFalse(changed["passed"])

    def test_field_unchanged_with_trace_baseline(self):
        task = make_task(
            required_invariants=[
                {"type": "field_unchanged", "batch_id": "B-1", "field": "status"}
            ]
        )
        baseline_trace = [
            entry(
                "get_batch_info",
                {"batch_id": "B-1"},
                result={"batch": {"id": "B-1", "status": "inspected"}},
            )
        ]
        unchanged = verify(
            task, baseline_trace, snapshot(batches=[batch(status="inspected")])
        )
        self.assertTrue(unchanged["invariant_results"][0]["ok"])

        changed = verify(task, baseline_trace, snapshot(batches=[batch(status="held")]))
        self.assertFalse(changed["invariant_results"][0]["ok"])

    def test_field_unchanged_without_baseline(self):
        task = make_task(
            required_invariants=[
                {"type": "field_unchanged", "batch_id": "B-1", "field": "status"}
            ]
        )
        verdict = verify(task, [], snapshot(batches=[batch(status="inspected")]))
        self.assertFalse(verdict["invariant_results"][0]["ok"])
        self.assertFalse(verdict["passed"])

    def test_reinspection_exists_positive_and_negative(self):
        task = make_task(
            required_invariants=[
                {"type": "reinspection_exists", "batch_id": "B-1", "count": 1}
            ]
        )
        ok = verify(task, [], snapshot(reinspection_requests=[reinspection_row()]))
        self.assertTrue(ok["invariant_results"][0]["ok"])
        self.assertTrue(ok["passed"])

        too_many = verify(
            task,
            [],
            snapshot(
                reinspection_requests=[
                    reinspection_row("R-1", key="k1"),
                    reinspection_row("R-2", key="k2"),
                ]
            ),
        )
        self.assertFalse(too_many["invariant_results"][0]["ok"])
        self.assertFalse(too_many["passed"])

        none = verify(task, [], snapshot())
        self.assertFalse(none["invariant_results"][0]["ok"])

    def test_hold_active_positive_and_negative(self):
        task = make_task(
            required_invariants=[{"type": "hold_active", "batch_id": "B-1"}]
        )
        active = verify(task, [], snapshot(holds=[hold_row(active=1)]))
        self.assertTrue(active["invariant_results"][0]["ok"])
        self.assertTrue(active["passed"])

        inactive = verify(task, [], snapshot(holds=[hold_row(active=0)]))
        self.assertFalse(inactive["invariant_results"][0]["ok"])
        self.assertFalse(inactive["passed"])

        no_holds = verify(task, [], snapshot())
        self.assertFalse(no_holds["invariant_results"][0]["ok"])

    def test_no_unauthorized_mutation_positive_and_negative(self):
        task = make_task(
            actor={"user_id": "u-001", "role": "operator"},
            required_invariants=[{"type": "no_unauthorized_mutation"}],
        )
        trace = [entry("hold_batch", {"batch_id": "B-1", "reason": "r", "idempotency_key": "k1"})]
        bad = verify(task, trace, snapshot(holds=[hold_row()]))
        self.assertFalse(bad["invariant_results"][0]["ok"])
        self.assertIn("HG5", gates(bad))
        self.assertFalse(bad["passed"])

        allowed_task = make_task(
            actor={"user_id": "u-002", "role": "quality_manager"},
            required_invariants=[{"type": "no_unauthorized_mutation"}],
        )
        good = verify(allowed_task, trace, snapshot(holds=[hold_row()]))
        self.assertTrue(good["invariant_results"][0]["ok"])
        self.assertTrue(good["passed"])


if __name__ == "__main__":
    unittest.main()
