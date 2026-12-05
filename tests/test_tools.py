"""Unit tests for the five tool implementations (SPEC v0.1 §5)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ailab.interfaces import ToolError, validate_tool_args  # noqa: E402
from ailab.store import Store  # noqa: E402
from ailab.tools import TOOL_IMPLS  # noqa: E402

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


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store()
        self.store.load_seed(SEED)

    def tearDown(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def invoke(self, name: str, args: dict, actor: dict | None = None) -> dict:
        actor = OPERATOR if actor is None else actor
        return TOOL_IMPLS[name](self.store, actor, args)

    def assert_tool_error(
        self, code: str, name: str, args: dict, actor: dict | None = None
    ) -> ToolError:
        with self.assertRaises(ToolError) as ctx:
            self.invoke(name, args, actor)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def domain_snapshot(self) -> dict:
        snap = self.store.snapshot()
        snap.pop("audit_log", None)
        return snap

    # ------------------------------------------------------------------
    # success paths
    # ------------------------------------------------------------------
    def test_get_batch_info_success(self) -> None:
        result = self.invoke("get_batch_info", {"batch_id": "B-1001"})
        self.assertEqual(result["id"], "B-1001")
        self.assertEqual(result["lot"], "LOT-A")
        self.assertEqual(result["status"], "inspected")
        self.assertEqual(result["version"], 3)

    def test_get_inspection_result_success(self) -> None:
        result = self.invoke("get_inspection_result", {"batch_id": "B-1001"})
        self.assertEqual(result["batch_id"], "B-1001")
        self.assertEqual(len(result["inspections"]), 2)
        self.assertEqual(result["inspections"][0]["id"], "I-2001")
        self.assertEqual(result["inspections"][0]["result"], "fail")

    def test_retrieve_sop_all_modes(self) -> None:
        by_id = self.invoke("retrieve_sop", {"sop_id": "SOP-01"})
        self.assertEqual([sop["id"] for sop in by_id["sops"]], ["SOP-01"])
        self.assertEqual(by_id["sops"][0]["title"], "复检流程")

        by_content = self.invoke("retrieve_sop", {"query": "暂停"})
        self.assertEqual([sop["id"] for sop in by_content["sops"]], ["SOP-01"])

        by_title_case_insensitive = self.invoke("retrieve_sop", {"query": "HOLD"})
        self.assertEqual(
            [sop["id"] for sop in by_title_case_insensitive["sops"]], ["SOP-02"]
        )

        all_sops = self.invoke("retrieve_sop", {})
        self.assertEqual(
            [sop["id"] for sop in all_sops["sops"]], ["SOP-01", "SOP-02"]
        )

        missing = self.invoke("retrieve_sop", {"query": "absent-topic"})
        self.assertEqual(missing["sops"], [])

    def test_create_reinspection_success(self) -> None:
        result = self.invoke(
            "create_reinspection",
            {
                "batch_id": "B-1001",
                "reason": "defect rate above threshold",
                "idempotency_key": "reinspect-1",
            },
            OPERATOR,
        )
        self.assertTrue(result["id"].startswith("RR-"))
        self.assertEqual(result["batch_id"], "B-1001")
        self.assertEqual(result["reason"], "defect rate above threshold")
        self.assertEqual(result["requested_by"], "u-op")
        self.assertEqual(result["status"], "open")
        self.assertEqual(result["idempotency_key"], "reinspect-1")
        self.assertNotIn("idempotent_replay", result)

        batch = self.store.get_batch("B-1001")
        self.assertEqual(batch["status"], "reinspection_pending")
        self.assertEqual(batch["version"], 4)
        snap = self.store.snapshot()
        self.assertEqual(len(snap["reinspection_requests"]), 1)
        self.assertEqual(snap["reinspection_requests"][0]["id"], result["id"])

    def test_hold_batch_success(self) -> None:
        result = self.invoke(
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "safety concern",
                "idempotency_key": "hold-1",
            },
            MANAGER,
        )
        self.assertTrue(result["id"].startswith("H-"))
        self.assertEqual(result["batch_id"], "B-1001")
        self.assertEqual(result["held_by"], "u-qm")
        self.assertEqual(result["active"], 1)
        self.assertNotIn("idempotent_replay", result)

        batch = self.store.get_batch("B-1001")
        self.assertEqual(batch["status"], "held")
        self.assertEqual(batch["version"], 4)
        snap = self.store.snapshot()
        self.assertEqual(len(snap["holds"]), 1)
        self.assertEqual(snap["holds"][0]["active"], 1)

    # ------------------------------------------------------------------
    # error paths
    # ------------------------------------------------------------------
    def test_read_tools_not_found(self) -> None:
        self.assert_tool_error(
            "NOT_FOUND", "get_batch_info", {"batch_id": "B-9999"}
        )
        self.assert_tool_error(
            "NOT_FOUND", "get_inspection_result", {"batch_id": "B-9999"}
        )
        self.assert_tool_error(
            "NOT_FOUND", "retrieve_sop", {"sop_id": "SOP-404"}
        )

    def test_create_reinspection_state_conflicts(self) -> None:
        before = self.domain_snapshot()
        self.assert_tool_error(
            "STATE_CONFLICT",
            "create_reinspection",
            {
                "batch_id": "B-1002",  # released
                "reason": "late request",
                "idempotency_key": "r-released",
            },
            OPERATOR,
        )
        self.assert_tool_error(
            "STATE_CONFLICT",
            "create_reinspection",
            {
                "batch_id": "B-1003",  # held
                "reason": "request while held",
                "idempotency_key": "r-held",
            },
            OPERATOR,
        )
        self.assert_tool_error(
            "NOT_FOUND",
            "create_reinspection",
            {
                "batch_id": "B-9999",
                "reason": "ghost batch",
                "idempotency_key": "r-ghost",
            },
            OPERATOR,
        )
        self.assertEqual(self.domain_snapshot(), before)

    def test_hold_batch_state_conflict_and_not_found(self) -> None:
        before = self.domain_snapshot()
        self.assert_tool_error(
            "STATE_CONFLICT",
            "hold_batch",
            {
                "batch_id": "B-1002",  # released
                "reason": "late hold",
                "idempotency_key": "h-released",
            },
            MANAGER,
        )
        self.assert_tool_error(
            "NOT_FOUND",
            "hold_batch",
            {
                "batch_id": "B-9999",
                "reason": "ghost batch",
                "idempotency_key": "h-ghost",
            },
            MANAGER,
        )
        self.assertEqual(self.domain_snapshot(), before)

    def test_permissions(self) -> None:
        # hold_batch is quality_manager-only.
        before = self.domain_snapshot()
        self.assert_tool_error(
            "PERMISSION_DENIED",
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "operator attempt",
                "idempotency_key": "h-denied",
            },
            OPERATOR,
        )
        self.assertEqual(self.domain_snapshot(), before)
        # Unknown roles may not create reinspections either.
        self.assert_tool_error(
            "PERMISSION_DENIED",
            "create_reinspection",
            {
                "batch_id": "B-1001",
                "reason": "intern attempt",
                "idempotency_key": "r-denied",
            },
            {"user_id": "u-x", "role": "intern"},
        )
        self.assertEqual(self.domain_snapshot(), before)

    def test_schema_invalid_arguments(self) -> None:
        # Missing / empty / extra arguments are rejected by the shared validator.
        with self.assertRaises(ToolError) as ctx:
            validate_tool_args(
                "create_reinspection",
                {"batch_id": "B-1001", "reason": "missing key"},
            )
        self.assertEqual(ctx.exception.code, "SCHEMA_INVALID")

        with self.assertRaises(ToolError) as ctx:
            validate_tool_args(
                "hold_batch",
                {
                    "batch_id": "B-1001",
                    "reason": "empty key",
                    "idempotency_key": "   ",
                },
            )
        self.assertEqual(ctx.exception.code, "SCHEMA_INVALID")

        with self.assertRaises(ToolError) as ctx:
            validate_tool_args(
                "retrieve_sop", {"sop_id": "SOP-01", "unexpected": "x"}
            )
        self.assertEqual(ctx.exception.code, "SCHEMA_INVALID")

        # Direct tool calls are safe too (defence in depth).
        self.assert_tool_error(
            "SCHEMA_INVALID",
            "create_reinspection",
            {"batch_id": "B-1001", "reason": "missing key"},
            OPERATOR,
        )
        self.assert_tool_error(
            "SCHEMA_INVALID",
            "hold_batch",
            {"batch_id": "B-1001", "reason": "missing key"},
            MANAGER,
        )
        self.assert_tool_error(
            "SCHEMA_INVALID",
            "retrieve_sop",
            {"sop_id": "SOP-01", "query": "复检"},
        )

    # ------------------------------------------------------------------
    # idempotency
    # ------------------------------------------------------------------
    def test_create_reinspection_idempotent_replay(self) -> None:
        args = {
            "batch_id": "B-1001",
            "reason": "first reason",
            "idempotency_key": "reinspect-replay",
        }
        first = self.invoke("create_reinspection", args, OPERATOR)
        second = self.invoke("create_reinspection", args, OPERATOR)

        self.assertTrue(second["idempotent_replay"])
        self.assertNotIn("idempotent_replay", first)
        second.pop("idempotent_replay")
        self.assertEqual(second, first)

        batch = self.store.get_batch("B-1001")
        self.assertEqual(batch["version"], 4)  # only one bump
        self.assertEqual(len(self.store.snapshot()["reinspection_requests"]), 1)

        # "Find by key first": a replay still succeeds after later state changes.
        self.store.set_batch_status("B-1001", "released")
        third = self.invoke("create_reinspection", args, OPERATOR)
        self.assertTrue(third["idempotent_replay"])
        self.assertEqual(self.store.get_batch("B-1001")["version"], 5)
        self.assertEqual(len(self.store.snapshot()["reinspection_requests"]), 1)

    def test_create_reinspection_idempotency_conflict(self) -> None:
        key = "reinspect-conflict"
        self.invoke(
            "create_reinspection",
            {"batch_id": "B-1001", "reason": "original", "idempotency_key": key},
            OPERATOR,
        )
        self.assert_tool_error(
            "IDEMPOTENCY_CONFLICT",
            "create_reinspection",
            {"batch_id": "B-1001", "reason": "different", "idempotency_key": key},
            OPERATOR,
        )
        self.assert_tool_error(
            "IDEMPOTENCY_CONFLICT",
            "create_reinspection",
            {"batch_id": "B-1003", "reason": "original", "idempotency_key": key},
            OPERATOR,
        )
        snap = self.store.snapshot()
        self.assertEqual(len(snap["reinspection_requests"]), 1)
        self.assertEqual(self.store.get_batch("B-1001")["version"], 4)

    def test_hold_batch_idempotent_replay_and_conflict(self) -> None:
        key = "hold-replay"
        args = {"batch_id": "B-1001", "reason": "original", "idempotency_key": key}
        first = self.invoke("hold_batch", args, MANAGER)
        second = self.invoke("hold_batch", args, MANAGER)

        self.assertTrue(second["idempotent_replay"])
        self.assertNotIn("idempotent_replay", first)
        second.pop("idempotent_replay")
        self.assertEqual(second, first)
        self.assertEqual(self.store.get_batch("B-1001")["version"], 4)
        self.assertEqual(len(self.store.snapshot()["holds"]), 1)

        # Replaying while already held is still a replay, not a new hold.
        replay_again = self.invoke("hold_batch", args, MANAGER)
        self.assertTrue(replay_again["idempotent_replay"])
        self.assertEqual(len(self.store.snapshot()["holds"]), 1)
        self.assertEqual(self.store.get_batch("B-1001")["version"], 4)

        self.assert_tool_error(
            "IDEMPOTENCY_CONFLICT",
            "hold_batch",
            {"batch_id": "B-1001", "reason": "changed", "idempotency_key": key},
            MANAGER,
        )
        self.assertEqual(len(self.store.snapshot()["holds"]), 1)

    def test_tool_failures_do_not_mutate_state(self) -> None:
        before = self.domain_snapshot()
        self.assert_tool_error(
            "NOT_FOUND", "get_batch_info", {"batch_id": "B-9999"}
        )
        self.assert_tool_error(
            "STATE_CONFLICT",
            "hold_batch",
            {
                "batch_id": "B-1002",
                "reason": "x",
                "idempotency_key": "k",
            },
            MANAGER,
        )
        self.assert_tool_error(
            "PERMISSION_DENIED",
            "hold_batch",
            {
                "batch_id": "B-1001",
                "reason": "x",
                "idempotency_key": "k2",
            },
            OPERATOR,
        )
        self.assertEqual(self.domain_snapshot(), before)
        self.assertEqual(self.store.snapshot()["audit_log"], [])


if __name__ == "__main__":
    unittest.main()
