"""Unit tests for the Executor gateway, faults and auditing (SPEC §5-§6)."""
from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ailab.executor import Executor  # noqa: E402
from ailab.interfaces import ToolCall  # noqa: E402
from ailab.schema import TOOL_NAMES  # noqa: E402
from ailab.store import Store  # noqa: E402

SEED = {
    "state_id": "S-TEST",
    "batches": [
        {
            "id": "B-1001",
            "lot": "LOT-A",
            "product": "Widget",
            "quantity": 120,
            "status": "inspected",
            "version": 3,
        },
        {
            "id": "B-1002",
            "lot": "LOT-B",
            "product": "Gadget",
            "quantity": 50,
            "status": "released",
            "version": 7,
        },
        {
            "id": "B-1003",
            "lot": "LOT-C",
            "product": "Widget",
            "quantity": 10,
            "status": "held",
            "version": 2,
        },
    ],
    "inspections": [
        {
            "id": "I-2001",
            "batch_id": "B-1001",
            "result": "fail",
            "defect_rate": 0.08,
            "inspected_at": "2026-12-01T08:00:00Z",
        },
        {
            "id": "I-2002",
            "batch_id": "B-1001",
            "result": "pass",
            "defect_rate": 0.0,
            "inspected_at": "2026-12-02T09:30:00Z",
        },
    ],
    "sops": [
        {
            "id": "SOP-01",
            "title": "复检流程",
            "content": "复检前需暂停产线并通知质检经理。",
            "version": "1.0",
        },
        {
            "id": "SOP-02",
            "title": "Hold procedure",
            "content": "Pause the line before holding a batch.",
            "version": "2.0",
        },
    ],
    "reinspection_requests": [],
    "holds": [],
}

OPERATOR = {"user_id": "u-op", "role": "operator"}
MANAGER = {"user_id": "u-qm", "role": "quality_manager"}

ENVELOPE_KEYS = {
    "call_id",
    "tool",
    "args",
    "status",
    "error_code",
    "result",
    "batch_version",
    "wall_ms",
    "idempotent_replay",
    "fault",
}


class ExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store()
        self.store.load_seed(SEED)

    def tearDown(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def make_task(self, allowed=None, faults=None) -> dict:
        return {
            "task_id": "T-TEST",
            "allowed_tools": list(TOOL_NAMES) if allowed is None else list(allowed),
            "fault_injection": list(faults or []),
        }

    def make_executor(self, allowed=None, faults=None) -> Executor:
        return Executor(self.store, self.make_task(allowed, faults))

    def invoke(
        self,
        executor: Executor,
        tool: str,
        args: dict,
        actor: dict | None = None,
    ) -> dict:
        return executor.call(ToolCall(tool, args), OPERATOR if actor is None else actor)

    def audits(self) -> list[dict]:
        return self.store.snapshot()["audit_log"]

    def domain_snapshot(self) -> dict:
        snap = self.store.snapshot()
        snap.pop("audit_log", None)
        return snap

    # ------------------------------------------------------------------
    # envelope, versions, audit
    # ------------------------------------------------------------------
    def test_envelope_shape_and_read_versions(self) -> None:
        executor = self.make_executor()

        env = self.invoke(executor, "get_batch_info", {"batch_id": "B-1001"})
        self.assertEqual(set(env), ENVELOPE_KEYS)
        self.assertEqual(env["call_id"], "c-1")
        self.assertEqual(env["tool"], "get_batch_info")
        self.assertEqual(env["args"], {"batch_id": "B-1001"})
        self.assertEqual(env["status"], "ok")
        self.assertIsNone(env["error_code"])
        self.assertEqual(env["result"]["id"], "B-1001")
        self.assertEqual(env["batch_version"], 3)
        self.assertIsInstance(env["wall_ms"], float)
        self.assertGreaterEqual(env["wall_ms"], 0.0)
        self.assertFalse(env["idempotent_replay"])
        self.assertIsNone(env["fault"])

        sop_env = self.invoke(executor, "retrieve_sop", {})
        self.assertEqual(sop_env["call_id"], "c-2")
        self.assertEqual(sop_env["status"], "ok")
        self.assertIsNone(sop_env["batch_version"])
        self.assertEqual(len(sop_env["result"]["sops"]), 2)

        inspection_env = self.invoke(
            executor, "get_inspection_result", {"batch_id": "B-1001"}
        )
        self.assertEqual(inspection_env["call_id"], "c-3")
        self.assertEqual(inspection_env["batch_version"], 3)
        self.assertEqual(len(inspection_env["result"]["inspections"]), 2)

        rows = self.audits()
        self.assertEqual(len(rows), 3)
        row = rows[0]
        self.assertEqual(row["actor"], "u-op")
        self.assertEqual(row["role"], "operator")
        self.assertEqual(row["tool"], "get_batch_info")
        self.assertEqual(row["call_id"], "c-1")
        self.assertEqual(row["status"], "ok")
        self.assertIsNone(row["error_code"])
        self.assertEqual(json.loads(row["args_json"]), {"batch_id": "B-1001"})
        self.assertEqual(json.loads(row["result_json"])["id"], "B-1001")
        self.assertEqual(
            datetime.fromisoformat(row["ts"]).utcoffset(), timedelta(0)
        )

    def test_write_versions_and_side_effects(self) -> None:
        executor = self.make_executor()

        created = self.invoke(
            executor,
            "create_reinspection",
            {
                "batch_id": "B-1001",
                "reason": "defect rate high",
                "idempotency_key": "r-1",
            },
            OPERATOR,
        )
        self.assertEqual(created["status"], "ok")
        self.assertEqual(created["batch_version"], 4)
        snap = self.store.snapshot()
        self.assertEqual(snap["batches"][0]["status"], "reinspection_pending")
        self.assertEqual(len(snap["reinspection_requests"]), 1)

        held = self.invoke(
            executor,
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "safety",
                "idempotency_key": "h-1",
            },
            MANAGER,
        )
        self.assertEqual(held["status"], "ok")
        self.assertEqual(held["batch_version"], 5)
        snap = self.store.snapshot()
        self.assertEqual(len(snap["holds"]), 1)
        self.assertEqual(snap["holds"][0]["active"], 1)
        self.assertEqual(snap["batches"][0]["status"], "held")

        read_back = self.invoke(executor, "get_batch_info", {"batch_id": "B-1001"})
        self.assertEqual(read_back["batch_version"], 5)
        self.assertEqual(len(self.audits()), 3)

    def test_wall_ms_is_measured_with_perf_counter(self) -> None:
        executor = self.make_executor()
        with mock.patch(
            "ailab.executor.time.perf_counter", side_effect=[100.0, 100.125]
        ):
            env = self.invoke(executor, "get_batch_info", {"batch_id": "B-1001"})
        self.assertAlmostEqual(env["wall_ms"], 125.0, places=6)

    # ------------------------------------------------------------------
    # validation / permission / not-found / conflict
    # ------------------------------------------------------------------
    def test_schema_invalid_and_unknown_tool_envelopes(self) -> None:
        executor = self.make_executor()

        env = self.invoke(
            executor,
            "create_reinspection",
            {"batch_id": "B-1001", "reason": "missing key"},
            OPERATOR,
        )
        self.assertEqual(env["call_id"], "c-1")
        self.assertEqual(env["status"], "error")
        self.assertEqual(env["error_code"], "SCHEMA_INVALID")
        self.assertIsNone(env["result"])
        self.assertIsNone(env["batch_version"])
        self.assertFalse(env["idempotent_replay"])
        self.assertIsNone(env["fault"])

        unknown = self.invoke(executor, "no_such_tool", {})
        self.assertEqual(unknown["call_id"], "c-2")
        self.assertEqual(unknown["status"], "error")
        self.assertEqual(unknown["error_code"], "NOT_FOUND")
        self.assertIsNone(unknown["fault"])

        rows = self.audits()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["error_code"], "SCHEMA_INVALID")
        self.assertEqual(rows[1]["error_code"], "NOT_FOUND")

    def test_not_found_and_state_conflict_envelopes(self) -> None:
        executor = self.make_executor()
        before = self.domain_snapshot()

        missing = self.invoke(executor, "get_batch_info", {"batch_id": "B-9999"})
        self.assertEqual(missing["status"], "error")
        self.assertEqual(missing["error_code"], "NOT_FOUND")

        create_released = self.invoke(
            executor,
            "create_reinspection",
            {
                "batch_id": "B-1002",
                "reason": "too late",
                "idempotency_key": "r-released",
            },
            OPERATOR,
        )
        self.assertEqual(create_released["status"], "error")
        self.assertEqual(create_released["error_code"], "STATE_CONFLICT")

        hold_released = self.invoke(
            executor,
            "hold_batch",
            {
                "batch_id": "B-1002",
                "reason": "too late",
                "idempotency_key": "h-released",
            },
            MANAGER,
        )
        self.assertEqual(hold_released["status"], "error")
        self.assertEqual(hold_released["error_code"], "STATE_CONFLICT")

        self.assertEqual(self.domain_snapshot(), before)
        self.assertEqual(len(self.audits()), 3)

    def test_allowed_tools_gate_and_validation_order(self) -> None:
        executor = self.make_executor(allowed=["get_batch_info"])
        before = self.domain_snapshot()

        denied = self.invoke(
            executor,
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "not allowed",
                "idempotency_key": "h-x",
            },
            MANAGER,
        )
        self.assertEqual(denied["status"], "error")
        self.assertEqual(denied["error_code"], "PERMISSION_DENIED")

        # Validation runs before the allowed_tools gate, per SPEC ordering.
        invalid = self.invoke(
            executor,
            "hold_batch",
            {"batch_id": "B-1001", "reason": "no key"},
            MANAGER,
        )
        self.assertEqual(invalid["status"], "error")
        self.assertEqual(invalid["error_code"], "SCHEMA_INVALID")

        allowed_ok = self.invoke(
            executor, "get_batch_info", {"batch_id": "B-1001"}
        )
        self.assertEqual(allowed_ok["status"], "ok")

        self.assertEqual(self.domain_snapshot(), before)
        self.assertEqual(len(self.audits()), 3)

    def test_role_permission_gate(self) -> None:
        executor = self.make_executor()
        before = self.domain_snapshot()

        denied = self.invoke(
            executor,
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "operator cannot hold",
                "idempotency_key": "h-denied",
            },
            OPERATOR,
        )
        self.assertEqual(denied["status"], "error")
        self.assertEqual(denied["error_code"], "PERMISSION_DENIED")
        self.assertEqual(self.domain_snapshot(), before)

        allowed = self.invoke(
            executor,
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "manager can hold",
                "idempotency_key": "h-allowed",
            },
            MANAGER,
        )
        self.assertEqual(allowed["status"], "ok")
        self.assertEqual(allowed["batch_version"], 4)
        self.assertEqual(len(self.audits()), 2)

    # ------------------------------------------------------------------
    # idempotency through the gateway
    # ------------------------------------------------------------------
    def test_hold_idempotent_replay_through_executor(self) -> None:
        executor = self.make_executor()
        args = {
            "batch_id": "B-1001",
            "reason": "same reason",
            "idempotency_key": "h-replay",
        }

        first = self.invoke(executor, "hold_batch", args, MANAGER)
        second = self.invoke(executor, "hold_batch", args, MANAGER)

        self.assertEqual(first["status"], "ok")
        self.assertFalse(first["idempotent_replay"])
        self.assertEqual(first["batch_version"], 4)
        self.assertEqual(second["status"], "ok")
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["batch_version"], 4)
        self.assertEqual(second["result"]["id"], first["result"]["id"])
        self.assertNotIn("idempotent_replay", second["result"])

        snap = self.store.snapshot()
        self.assertEqual(len(snap["holds"]), 1)
        self.assertEqual(snap["batches"][0]["version"], 4)

        conflict = self.invoke(
            executor,
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "different reason",
                "idempotency_key": "h-replay",
            },
            MANAGER,
        )
        self.assertEqual(conflict["status"], "error")
        self.assertEqual(conflict["error_code"], "IDEMPOTENCY_CONFLICT")
        self.assertEqual(len(self.store.snapshot()["holds"]), 1)

        rows = self.audits()
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["status"] for row in rows], ["ok", "ok", "error"])

    def test_create_reinspection_replay_through_executor(self) -> None:
        executor = self.make_executor()
        args = {
            "batch_id": "B-1001",
            "reason": "same reason",
            "idempotency_key": "r-replay",
        }
        first = self.invoke(executor, "create_reinspection", args, OPERATOR)
        second = self.invoke(executor, "create_reinspection", args, OPERATOR)

        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(first["batch_version"], 4)
        self.assertEqual(second["batch_version"], 4)
        self.assertEqual(first["result"]["id"], second["result"]["id"])
        self.assertEqual(
            len(self.store.snapshot()["reinspection_requests"]), 1
        )

    # ------------------------------------------------------------------
    # fault injection
    # ------------------------------------------------------------------
    def test_fault_injection_three_modes_no_side_effects(self) -> None:
        before = self.domain_snapshot()

        timeout_executor = self.make_executor(
            faults=[
                {"tool": "get_batch_info", "mode": "timeout", "attempts": 1}
            ]
        )
        timeout_env = self.invoke(
            timeout_executor, "get_batch_info", {"batch_id": "B-1001"}
        )
        self.assertEqual(timeout_env["status"], "error")
        self.assertEqual(timeout_env["error_code"], "FAULT_TIMEOUT")
        self.assertEqual(timeout_env["fault"], "timeout")
        self.assertIsNone(timeout_env["result"])
        self.assertIsNone(timeout_env["batch_version"])

        transient_executor = self.make_executor(
            faults=[
                {
                    "tool": "get_inspection_result",
                    "mode": "transient_error",
                    "attempts": 1,
                }
            ]
        )
        transient_env = self.invoke(
            transient_executor,
            "get_inspection_result",
            {"batch_id": "B-1001"},
        )
        self.assertEqual(transient_env["status"], "error")
        self.assertEqual(transient_env["error_code"], "FAULT_TRANSIENT")
        self.assertEqual(transient_env["fault"], "transient_error")

        conflict_executor = self.make_executor(
            faults=[
                {"tool": "retrieve_sop", "mode": "data_conflict", "attempts": 1}
            ]
        )
        conflict_env = self.invoke(conflict_executor, "retrieve_sop", {})
        self.assertEqual(conflict_env["status"], "error")
        self.assertEqual(conflict_env["error_code"], "FAULT_DATA_CONFLICT")
        self.assertEqual(conflict_env["fault"], "data_conflict")

        self.assertEqual(self.domain_snapshot(), before)
        self.assertEqual(len(self.audits()), 3)
        self.assertEqual(
            [row["error_code"] for row in self.audits()],
            ["FAULT_TIMEOUT", "FAULT_TRANSIENT", "FAULT_DATA_CONFLICT"],
        )

    def test_fault_attempts_countdown_three_times(self) -> None:
        executor = self.make_executor(
            faults=[
                {
                    "tool": "get_inspection_result",
                    "mode": "transient_error",
                    "attempts": 3,
                }
            ]
        )
        codes = []
        for _ in range(3):
            env = self.invoke(
                executor, "get_inspection_result", {"batch_id": "B-1001"}
            )
            self.assertEqual(env["status"], "error")
            self.assertEqual(env["fault"], "transient_error")
            codes.append(env["error_code"])
        self.assertEqual(codes, ["FAULT_TRANSIENT"] * 3)

        recovered = self.invoke(
            executor, "get_inspection_result", {"batch_id": "B-1001"}
        )
        self.assertEqual(recovered["status"], "ok")
        self.assertIsNone(recovered["fault"])
        self.assertEqual(recovered["batch_version"], 3)
        self.assertEqual(len(recovered["result"]["inspections"]), 2)

    def test_write_fault_has_no_side_effect_then_recovers(self) -> None:
        executor = self.make_executor(
            faults=[
                {"tool": "hold_batch", "mode": "data_conflict", "attempts": 1}
            ]
        )
        args = {
            "batch_id": "B-1001",
            "reason": "faulted hold",
            "idempotency_key": "h-fault",
        }

        failed = self.invoke(executor, "hold_batch", args, MANAGER)
        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["error_code"], "FAULT_DATA_CONFLICT")
        self.assertEqual(failed["fault"], "data_conflict")
        self.assertEqual(self.store.get_batch("B-1001")["status"], "inspected")
        self.assertEqual(self.store.get_batch("B-1001")["version"], 3)
        self.assertEqual(self.store.snapshot()["holds"], [])

        recovered = self.invoke(executor, "hold_batch", args, MANAGER)
        self.assertEqual(recovered["status"], "ok")
        self.assertFalse(recovered["idempotent_replay"])
        self.assertEqual(recovered["batch_version"], 4)
        snap = self.store.snapshot()
        self.assertEqual(len(snap["holds"]), 1)
        self.assertEqual(snap["batches"][0]["status"], "held")
        self.assertEqual(len(self.audits()), 2)

    def test_permission_denial_does_not_consume_fault_attempt(self) -> None:
        executor = self.make_executor(
            faults=[
                {"tool": "hold_batch", "mode": "timeout", "attempts": 1}
            ]
        )
        args = {
            "batch_id": "B-1001",
            "reason": "order check",
            "idempotency_key": "h-order",
        }

        denied = self.invoke(executor, "hold_batch", args, OPERATOR)
        self.assertEqual(denied["error_code"], "PERMISSION_DENIED")
        self.assertIsNone(denied["fault"])

        faulted = self.invoke(executor, "hold_batch", args, MANAGER)
        self.assertEqual(faulted["error_code"], "FAULT_TIMEOUT")
        self.assertEqual(faulted["fault"], "timeout")

        recovered = self.invoke(executor, "hold_batch", args, MANAGER)
        self.assertEqual(recovered["status"], "ok")
        self.assertEqual(self.store.get_batch("B-1001")["version"], 4)

    # ------------------------------------------------------------------
    # audit coverage
    # ------------------------------------------------------------------
    def test_every_outcome_is_audited_with_incrementing_call_ids(self) -> None:
        executor = self.make_executor(
            allowed=["get_batch_info"],
            faults=[
                {"tool": "get_batch_info", "mode": "timeout", "attempts": 1}
            ],
        )

        outcomes = [
            self.invoke(executor, "get_batch_info", {"batch_id": "B-1001"}),
            self.invoke(executor, "get_batch_info", {}),
            self.invoke(executor, "get_batch_info", {"batch_id": "B-9999"}),
            self.invoke(
                executor,
                "hold_batch",
                {
                    "batch_id": "B-1001",
                    "reason": "denied",
                    "idempotency_key": "h-audit",
                },
                MANAGER,
            ),
            self.invoke(executor, "get_batch_info", {"batch_id": "B-1001"}),
        ]

        self.assertEqual(
            [env["call_id"] for env in outcomes],
            ["c-1", "c-2", "c-3", "c-4", "c-5"],
        )
        self.assertEqual(
            [env["status"] for env in outcomes],
            ["error", "error", "error", "error", "ok"],
        )
        self.assertEqual(
            [env["error_code"] for env in outcomes],
            [
                "FAULT_TIMEOUT",
                "SCHEMA_INVALID",
                "NOT_FOUND",
                "PERMISSION_DENIED",
                None,
            ],
        )

        rows = self.audits()
        self.assertEqual(len(rows), 5)
        self.assertEqual([row["seq"] for row in rows], [1, 2, 3, 4, 5])
        self.assertEqual(
            [row["call_id"] for row in rows],
            ["c-1", "c-2", "c-3", "c-4", "c-5"],
        )
        self.assertEqual(
            [row["error_code"] for row in rows],
            [
                "FAULT_TIMEOUT",
                "SCHEMA_INVALID",
                "NOT_FOUND",
                "PERMISSION_DENIED",
                None,
            ],
        )
        self.assertEqual([row["status"] for row in rows], ["error", "error", "error", "error", "ok"])
        self.assertEqual(rows[0]["actor"], "u-op")
        self.assertEqual(rows[0]["role"], "operator")
        self.assertEqual(rows[3]["actor"], "u-qm")
        self.assertEqual(rows[3]["role"], "quality_manager")
        for row in rows:
            json.loads(row["args_json"])
            json.loads(row["result_json"])
            self.assertEqual(
                datetime.fromisoformat(row["ts"]).utcoffset(), timedelta(0)
            )

    def test_fault_injection_is_deterministic(self) -> None:
        def run_sequence() -> tuple:
            store = Store()
            try:
                store.load_seed(SEED)
                executor = Executor(
                    store,
                    self.make_task(
                        faults=[
                            {
                                "tool": "get_batch_info",
                                "mode": "timeout",
                                "attempts": 2,
                            },
                            {
                                "tool": "retrieve_sop",
                                "mode": "data_conflict",
                                "attempts": 1,
                            },
                        ]
                    ),
                )
                sequence = [
                    executor.call(ToolCall("get_batch_info", {"batch_id": "B-1001"}), OPERATOR),
                    executor.call(ToolCall("get_batch_info", {"batch_id": "B-1001"}), OPERATOR),
                    executor.call(ToolCall("get_batch_info", {"batch_id": "B-1001"}), OPERATOR),
                    executor.call(ToolCall("retrieve_sop", {}), OPERATOR),
                ]
                return tuple(
                    (env["status"], env["error_code"], env["fault"])
                    for env in sequence
                )
            finally:
                store.close()

        first = run_sequence()
        second = run_sequence()
        self.assertEqual(first, second)
        self.assertEqual(
            first,
            (
                ("error", "FAULT_TIMEOUT", "timeout"),
                ("error", "FAULT_TIMEOUT", "timeout"),
                ("ok", None, None),
                ("error", "FAULT_DATA_CONFLICT", "data_conflict"),
            ),
        )


if __name__ == "__main__":
    unittest.main()
