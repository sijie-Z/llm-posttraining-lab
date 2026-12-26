"""Concurrency, TOCTOU (CWE-367), idempotency, and task-isolation tests (Stage A1/A3)."""

from __future__ import annotations

import random
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.executor import Executor  # noqa: E402
from ailab.harness import run_tasks  # noqa: E402
from ailab.interfaces import FinalAnswer, ToolCall, ToolError  # noqa: E402
from ailab.store import Store  # noqa: E402
from ailab.tools import create_reinspection, hold_batch  # noqa: E402

MANAGER = {"user_id": "u-qm", "role": "quality_manager"}
OPERATOR = {"user_id": "u-op", "role": "operator"}


def _seed_inspected() -> dict:
    return {
        "state_id": "S-ATOMIC",
        "batches": [
            {"id": "B-1", "lot": "L1", "product": "P1", "quantity": 100, "status": "inspected", "version": 1},
            {"id": "B-2", "lot": "L1", "product": "P1", "quantity": 100, "status": "held", "version": 2},
            {"id": "B-3", "lot": "L1", "product": "P1", "quantity": 100, "status": "reinspection_pending", "version": 2},
        ],
        "inspections": [
            {"id": "I-1", "batch_id": "B-1", "result": "fail", "defect_rate": 0.1},
        ],
        "reinspection_requests": [
            {"id": "RR-0001", "batch_id": "B-3", "reason": "existing", "requested_by": "u-op", "status": "open", "idempotency_key": "r-exist"},
        ],
        "holds": [
            {"id": "H-0001", "batch_id": "B-2", "reason": "existing", "held_by": "u-qm", "active": 1, "idempotency_key": "h-exist"},
        ],
        "sops": [],
    }


class TestAtomicStateTransitions(unittest.TestCase):
    def test_rejects_new_key_on_held_and_reinspection_pending(self) -> None:
        store = Store(":memory:")
        store.load_seed(_seed_inspected())
        before = store.snapshot()

        with self.assertRaises(ToolError) as ctx_h:
            hold_batch(store, MANAGER, {"batch_id": "B-2", "reason": "dup hold", "idempotency_key": "h-new"})
        self.assertEqual(ctx_h.exception.code, "STATE_CONFLICT")

        with self.assertRaises(ToolError) as ctx_r:
            create_reinspection(store, OPERATOR, {"batch_id": "B-3", "reason": "dup reinsp", "idempotency_key": "r-new"})
        self.assertEqual(ctx_r.exception.code, "STATE_CONFLICT")

        self.assertEqual(store.snapshot(), before)

        # Same-key same-args replay still succeeds cleanly on already-held / already-pending!
        rep_h = hold_batch(store, MANAGER, {"batch_id": "B-2", "reason": "existing", "idempotency_key": "h-exist"})
        self.assertTrue(rep_h["idempotent_replay"])
        rep_r = create_reinspection(store, OPERATOR, {"batch_id": "B-3", "reason": "existing", "idempotency_key": "r-exist"})
        self.assertTrue(rep_r["idempotent_replay"])

        # Same-key different-args fails with IDEMPOTENCY_CONFLICT!
        with self.assertRaises(ToolError) as ctx_ic:
            hold_batch(store, MANAGER, {"batch_id": "B-2", "reason": "changed", "idempotency_key": "h-exist"})
        self.assertEqual(ctx_ic.exception.code, "IDEMPOTENCY_CONFLICT")
        store.close()

    def test_expected_version_cas_blocks_stale_write(self) -> None:
        store = Store(":memory:")
        store.load_seed(_seed_inspected())
        # Simulate another writer bumping version before stale write arrives.
        store.set_batch_status("B-1", "inspected")  # version 1 -> 2
        with self.assertRaises(ToolError) as ctx:
            store.create_hold_atomic(
                batch_id="B-1",
                reason="stale cas",
                held_by="u-qm",
                idempotency_key="h-stale",
                expected_version=1,
            )
        self.assertEqual(ctx.exception.code, "STATE_CONFLICT")
        self.assertEqual(len(store.snapshot()["holds"]), 1)
        store.close()

    def test_concurrent_hold_and_reinspection_across_two_connections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "concurrent.db")
            init_store = Store(db_file)
            init_store.load_seed(_seed_inspected())
            init_store.close()

            # 1) Concurrent holds with distinct keys on B-1 (inspected): at most 1 succeeds!
            barrier = threading.Barrier(2)
            outcomes: list[str] = []

            def worker_hold(key: str) -> None:
                s = Store(db_file)
                try:
                    barrier.wait()
                    hold_batch(s, MANAGER, {"batch_id": "B-1", "reason": "race", "idempotency_key": key})
                    outcomes.append("ok")
                except ToolError as exc:
                    outcomes.append(exc.code)
                finally:
                    s.close()

            t1 = threading.Thread(target=worker_hold, args=("h-race-1",))
            t2 = threading.Thread(target=worker_hold, args=("h-race-2",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(sorted(outcomes), ["STATE_CONFLICT", "ok"])
            check_store = Store(db_file)
            b1_holds = [h for h in check_store.snapshot()["holds"] if h["batch_id"] == "B-1"]
            self.assertEqual(len(b1_holds), 1)
            check_store.close()

            # 2) Concurrent reinspections with distinct keys on fresh DB: at most 1 succeeds!
            db_file2 = str(Path(tmp) / "concurrent2.db")
            init2 = Store(db_file2)
            init2.load_seed(_seed_inspected())
            init2.close()

            barrier2 = threading.Barrier(2)
            outcomes2: list[str] = []

            def worker_reinsp(key: str) -> None:
                s = Store(db_file2)
                try:
                    barrier2.wait()
                    create_reinspection(s, OPERATOR, {"batch_id": "B-1", "reason": "race", "idempotency_key": key})
                    outcomes2.append("ok")
                except ToolError as exc:
                    outcomes2.append(exc.code)
                finally:
                    s.close()

            r1 = threading.Thread(target=worker_reinsp, args=("r-race-1",))
            r2 = threading.Thread(target=worker_reinsp, args=("r-race-2",))
            r1.start()
            r2.start()
            r1.join()
            r2.join()

            self.assertEqual(sorted(outcomes2), ["STATE_CONFLICT", "ok"])
            check2 = Store(db_file2)
            b1_reqs = [r for r in check2.snapshot()["reinspection_requests"] if r["batch_id"] == "B-1"]
            self.assertEqual(len(b1_reqs), 1)
            check2.close()

    def test_task_isolation_and_order_invariance(self) -> None:
        """Two tasks sharing the same batch_id AND idempotency_key must stay 100% isolated regardless of order."""
        seed = _seed_inspected()
        seeds = {"S-ATOMIC": seed}
        tasks = [
            {
                "task_id": f"T-ISO-{i}",
                "template_id": "iso",
                "task_family": "single_tool",
                "split": "train",
                "difficulty": "easy",
                "seed": 1,
                "max_steps": 4,
                "actor": MANAGER,
                "initial_state_ref": "S-ATOMIC",
                "instruction": "Hold B-1",
                "allowed_tools": ["hold_batch"],
                "required_invariants": [{"type": "batch_status", "batch_id": "B-1", "value": "held"}],
                "trace_assertions": [{"type": "required_call", "tool": "hold_batch", "min": 1}],
                "response_rubric": {"min_chars": 2, "must_include": ["B-1"]},
            }
            for i in range(4)
        ]

        class _HoldPolicy:
            def reset(self, task: dict, seed: int) -> None:
                self._done = False

            def act(self, obs):
                if not self._done:
                    self._done = True
                    return ToolCall("hold_batch", {"batch_id": "B-1", "reason": "shared", "idempotency_key": "shared-key"})
                return FinalAnswer("已暂停 B-1")

        res_fwd = run_tasks(tasks, seeds, _HoldPolicy(), trials=1)
        rev_tasks = list(tasks)
        random.Random(7).shuffle(rev_tasks)
        res_shuf = run_tasks(rev_tasks, seeds, _HoldPolicy(), trials=1)

        fwd_map = {t["task_id"]: t["passed"] for t in res_fwd["results"]}
        shuf_map = {t["task_id"]: t["passed"] for t in res_shuf["results"]}
        self.assertEqual(fwd_map, shuf_map)
        self.assertTrue(all(fwd_map.values()))


if __name__ == "__main__":
    unittest.main()
