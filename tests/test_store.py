"""Unit tests for ailab.store (SPEC v0.1 §3)."""
from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
            "updated_at": "2026-12-01T08:00:00+00:00",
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


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store()
        self.store.load_seed(SEED)

    def tearDown(self) -> None:
        self.store.close()

    def test_load_seed_populates_tables_and_snapshot(self) -> None:
        snap = self.store.snapshot()
        self.assertEqual(
            set(snap),
            {
                "batches",
                "inspections",
                "sops",
                "reinspection_requests",
                "holds",
                "audit_log",
            },
        )
        self.assertEqual(len(snap["batches"]), 3)
        self.assertEqual(len(snap["inspections"]), 2)
        self.assertEqual(len(snap["sops"]), 2)
        self.assertEqual(snap["reinspection_requests"], [])
        self.assertEqual(snap["holds"], [])
        self.assertEqual(snap["audit_log"], [])

        batch = self.store.get_batch("B-1001")
        self.assertIsNotNone(batch)
        assert batch is not None
        self.assertEqual(batch["lot"], "LOT-A")
        self.assertEqual(batch["quantity"], 120)
        self.assertEqual(batch["status"], "inspected")
        self.assertEqual(batch["version"], 3)
        self.assertEqual(batch["updated_at"], "2026-12-01T08:00:00+00:00")

        inspections = self.store.list_inspections("B-1001")
        self.assertEqual([row["id"] for row in inspections], ["I-2001", "I-2002"])
        self.assertEqual(inspections[0]["result"], "fail")
        self.assertAlmostEqual(inspections[0]["defect_rate"], 0.08)
        self.assertEqual(self.store.list_inspections("B-9999"), [])

        self.assertEqual(self.store.get_sop("SOP-01")["title"], "复检流程")
        self.assertIsNone(self.store.get_sop("SOP-404"))
        self.assertEqual(
            [row["id"] for row in self.store.list_sops()], ["SOP-01", "SOP-02"]
        )

    def test_seed_timestamps_supplied_and_defaulted(self) -> None:
        self.assertEqual(
            self.store.get_batch("B-1001")["updated_at"],
            "2026-12-01T08:00:00+00:00",
        )
        generated = self.store.get_batch("B-1002")["updated_at"]
        parsed = datetime.fromisoformat(generated)
        self.assertEqual(parsed.utcoffset(), timedelta(0))
        # Supplied inspection timestamps are preserved verbatim.
        self.assertEqual(
            self.store.list_inspections("B-1001")[0]["inspected_at"],
            "2026-12-01T08:00:00Z",
        )

    def test_search_sops_title_content_case_and_literal_wildcards(self) -> None:
        self.assertEqual(
            [row["id"] for row in self.store.search_sops("复检")], ["SOP-01"]
        )
        self.assertEqual(
            [row["id"] for row in self.store.search_sops("PAUSE")], ["SOP-02"]
        )
        self.assertEqual(
            [row["id"] for row in self.store.search_sops("procedure")], ["SOP-02"]
        )
        self.assertEqual(self.store.search_sops("no-such-text"), [])
        # '%' and '_' are treated literally, not as SQL LIKE wildcards.
        self.assertEqual(self.store.search_sops("%"), [])
        self.assertEqual(self.store.search_sops("_"), [])

    def test_snapshot_is_a_plain_detached_copy(self) -> None:
        snap = self.store.snapshot()
        self.assertIsInstance(snap["batches"][0], dict)
        snap["batches"][0]["status"] = "released"
        snap["batches"].append({"id": "B-FAKE"})
        self.assertEqual(self.store.get_batch("B-1001")["status"], "inspected")
        self.assertEqual(len(self.store.snapshot()["batches"]), 3)

    def test_set_batch_status_bumps_version_and_utc_timestamp(self) -> None:
        updated = self.store.set_batch_status("B-1001", "held")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["status"], "held")
        self.assertEqual(updated["version"], 4)
        parsed = datetime.fromisoformat(updated["updated_at"])
        self.assertEqual(parsed.utcoffset(), timedelta(0))
        self.assertEqual(self.store.get_batch("B-1001")["version"], 4)
        # Other batches are untouched.
        self.assertEqual(self.store.get_batch("B-1002")["version"], 7)
        # Unknown batch is reported by returning None.
        self.assertIsNone(self.store.set_batch_status("B-9999", "held"))

    def test_create_reinspection_and_find_by_key(self) -> None:
        record = self.store.create_reinspection(
            "B-1001", "defect rate above threshold", "u-001", "key-r1"
        )
        self.assertTrue(record["id"].startswith("RR-"))
        self.assertEqual(record["batch_id"], "B-1001")
        self.assertEqual(record["reason"], "defect rate above threshold")
        self.assertEqual(record["requested_by"], "u-001")
        self.assertEqual(record["status"], "open")
        self.assertEqual(record["idempotency_key"], "key-r1")
        self.assertEqual(
            datetime.fromisoformat(record["created_at"]).utcoffset(),
            timedelta(0),
        )

        found = self.store.find_reinspection_by_key("key-r1")
        self.assertEqual(found, record)
        self.assertIsNone(self.store.find_reinspection_by_key("missing-key"))
        self.assertEqual(len(self.store.snapshot()["reinspection_requests"]), 1)

        second = self.store.create_reinspection(
            "B-1003", "manual audit", "u-002", "key-r2"
        )
        self.assertNotEqual(second["id"], record["id"])
        self.assertEqual(len(self.store.snapshot()["reinspection_requests"]), 2)

    def test_create_hold_and_find_by_key(self) -> None:
        record = self.store.create_hold(
            "B-1001", "safety concern", "m-001", "key-h1"
        )
        self.assertTrue(record["id"].startswith("H-"))
        self.assertEqual(record["batch_id"], "B-1001")
        self.assertEqual(record["held_by"], "m-001")
        self.assertEqual(record["active"], 1)
        self.assertEqual(record["idempotency_key"], "key-h1")
        self.assertEqual(
            datetime.fromisoformat(record["created_at"]).utcoffset(),
            timedelta(0),
        )
        self.assertEqual(self.store.find_hold_by_key("key-h1"), record)
        self.assertIsNone(self.store.find_hold_by_key("missing-key"))
        self.assertEqual(len(self.store.snapshot()["holds"]), 1)

    def test_load_seed_imports_existing_workflow_records(self) -> None:
        seed = {
            "state_id": "S-WORKFLOW",
            "batches": [
                {
                    "id": "B-1",
                    "lot": "L",
                    "product": "P",
                    "quantity": 1,
                    "status": "reinspection_pending",
                    "version": 2,
                }
            ],
            "inspections": [],
            "sops": [],
            "reinspection_requests": [
                {
                    "id": "RR-0009",
                    "batch_id": "B-1",
                    "reason": "seed reason",
                    "requested_by": "u-9",
                    "status": "open",
                    "idempotency_key": "seed-key",
                }
            ],
            "holds": [
                {
                    "id": "H-0009",
                    "batch_id": "B-1",
                    "reason": "seed hold",
                    "held_by": "m-9",
                    "idempotency_key": None,
                }
            ],
        }
        store = Store()
        try:
            store.load_seed(seed)
            request = store.find_reinspection_by_key("seed-key")
            self.assertEqual(request["reason"], "seed reason")
            hold = store.snapshot()["holds"][0]
            self.assertEqual(hold["active"], 1)
            self.assertIsNotNone(hold["created_at"])
        finally:
            store.close()

    def test_add_audit_writes_sequence_and_json_payloads(self) -> None:
        first = self.store.add_audit(
            "u-001",
            "operator",
            "get_batch_info",
            {"batch_id": "B-1001"},
            {"id": "B-1001", "status": "inspected"},
            "c-1",
            "ok",
            None,
        )
        second = self.store.add_audit(
            "m-001",
            "quality_manager",
            "hold_batch",
            {"batch_id": "B-1002", "reason": "x", "idempotency_key": "k"},
            None,
            "c-2",
            "error",
            "STATE_CONFLICT",
        )
        self.assertIsInstance(first, int)
        self.assertEqual(second, first + 1)

        rows = self.store.snapshot()["audit_log"]
        self.assertEqual(len(rows), 2)
        row = rows[0]
        self.assertEqual(row["seq"], first)
        self.assertEqual(row["actor"], "u-001")
        self.assertEqual(row["role"], "operator")
        self.assertEqual(row["tool"], "get_batch_info")
        self.assertEqual(row["call_id"], "c-1")
        self.assertEqual(row["status"], "ok")
        self.assertIsNone(row["error_code"])
        self.assertEqual(json.loads(row["args_json"]), {"batch_id": "B-1001"})
        self.assertEqual(
            json.loads(row["result_json"]),
            {"id": "B-1001", "status": "inspected"},
        )
        self.assertEqual(
            datetime.fromisoformat(row["ts"]).utcoffset(), timedelta(0)
        )

        last = rows[1]
        self.assertEqual(last["status"], "error")
        self.assertEqual(last["error_code"], "STATE_CONFLICT")
        self.assertIsNone(json.loads(last["result_json"]))

    def test_close_is_idempotent(self) -> None:
        store = Store()
        store.close()
        store.close()


if __name__ == "__main__":
    unittest.main()
