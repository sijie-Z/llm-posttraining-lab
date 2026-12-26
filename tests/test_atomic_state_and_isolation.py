"""Concurrency, TOCTOU (CWE-367), idempotency, and task-isolation tests (Stage A1/A3)."""

from __future__ import annotations

import multiprocessing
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


def _mp_hold_worker(db_file: str, key: str, barrier, queue) -> None:
    s = Store(db_file)
    try:
        barrier.wait()
        hold_batch(s, MANAGER, {"batch_id": "B-1", "reason": "mp-race", "idempotency_key": key})
        queue.put("ok")
    except ToolError as exc:
        queue.put(exc.code)
    finally:
        s.close()


def _mp_cross_op_worker(db_file: str, op: str, key: str, barrier, queue) -> None:
    s = Store(db_file)
    try:
        barrier.wait()
        if op == "hold":
            hold_batch(s, MANAGER, {"batch_id": "B-1", "reason": "cross", "idempotency_key": key})
        else:
            create_reinspection(s, OPERATOR, {"batch_id": "B-1", "reason": "cross", "idempotency_key": key})
        queue.put((op, "ok"))
    except ToolError as exc:
        queue.put((op, exc.code))
    finally:
        s.close()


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

    def test_whitelist_blocks_received_reinspection_but_allows_hold(self) -> None:
        seed = _seed_inspected()
        seed["batches"].append({"id": "B-RCV", "lot": "L1", "product": "P1", "quantity": 50, "status": "received", "version": 1})
        store = Store(":memory:")
        store.load_seed(seed)
        # received -> create_reinspection MUST be rejected by whitelist CAS
        with self.assertRaises(ToolError) as ctx:
            create_reinspection(store, OPERATOR, {"batch_id": "B-RCV", "reason": "too early", "idempotency_key": "r-rcv"})
        self.assertEqual(ctx.exception.code, "STATE_CONFLICT")
        self.assertEqual(store.get_batch("B-RCV")["status"], "received")
        # received -> hold_batch IS allowed (emergency stop at intake)
        res = hold_batch(store, MANAGER, {"batch_id": "B-RCV", "reason": "intake stop", "idempotency_key": "h-rcv"})
        self.assertEqual(res["batch_id"], "B-RCV")
        self.assertEqual(store.get_batch("B-RCV")["status"], "held")
        # RBAC check must reject unauthorized actor even with an existing valid key!
        with self.assertRaises(ToolError) as ctx_rbac:
            hold_batch(store, OPERATOR, {"batch_id": "B-RCV", "reason": "intake stop", "idempotency_key": "h-rcv"})
        self.assertEqual(ctx_rbac.exception.code, "PERMISSION_DENIED")
        # Operation-scoped idempotency: same key across different tables does not collide.
        r_same_key = create_reinspection(store, OPERATOR, {"batch_id": "B-1", "reason": "op-scope", "idempotency_key": "h-rcv"})
        self.assertEqual(r_same_key["batch_id"], "B-1")
        store.close()

    def test_restart_persistence_and_lost_response_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "persist.db")
            s1 = Store(db_file)
            s1.load_seed(_seed_inspected())
            first = hold_batch(s1, MANAGER, {"batch_id": "B-1", "reason": "lost-resp", "idempotency_key": "k-lost"})
            ver_after = s1.get_batch("B-1")["version"]
            s1.close()

            # Simulate process restart + caller retrying after lost response.
            s2 = Store(db_file)
            replay = hold_batch(s2, MANAGER, {"batch_id": "B-1", "reason": "lost-resp", "idempotency_key": "k-lost"})
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["id"], first["id"])
            self.assertEqual(s2.get_batch("B-1")["version"], ver_after)
            self.assertEqual(len([h for h in s2.snapshot()["holds"] if h["batch_id"] == "B-1"]), 1)
            s2.close()

    def test_multiprocess_same_key_and_cross_op_serializable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "mp_same.db")
            s = Store(db_file)
            s.load_seed(_seed_inspected())
            s.close()

            barrier = multiprocessing.Barrier(2)
            q = multiprocessing.Queue()
            p1 = multiprocessing.Process(target=_mp_hold_worker, args=(db_file, "mp-same-key", barrier, q))
            p2 = multiprocessing.Process(target=_mp_hold_worker, args=(db_file, "mp-same-key", barrier, q))
            p1.start(); p2.start(); p1.join(timeout=15); p2.join(timeout=15)
            outs = sorted([q.get(timeout=5), q.get(timeout=5)])
            self.assertEqual(outs, ["ok", "ok"])  # 1 create + 1 idempotent replay
            chk = Store(db_file)
            self.assertEqual(len([h for h in chk.snapshot()["holds"] if h["batch_id"] == "B-1"]), 1)
            self.assertEqual(chk.get_batch("B-1")["version"], 2)  # exactly 1 bump
            chk.close()

            # Cross-operation race: hold_batch vs create_reinspection on inspected B-1 (v1).
            db_file2 = str(Path(tmp) / "mp_cross.db")
            s2 = Store(db_file2)
            s2.load_seed(_seed_inspected())
            s2.close()

            b2 = multiprocessing.Barrier(2)
            q2 = multiprocessing.Queue()
            pa = multiprocessing.Process(target=_mp_cross_op_worker, args=(db_file2, "hold", "mp-h", b2, q2))
            pb = multiprocessing.Process(target=_mp_cross_op_worker, args=(db_file2, "reinsp", "mp-r", b2, q2))
            pa.start(); pb.start(); pa.join(timeout=15); pb.join(timeout=15)
            res = dict([q2.get(timeout=5), q2.get(timeout=5)])
            chk2 = Store(db_file2)
            final_b1 = chk2.get_batch("B-1")
            holds_b1 = [h for h in chk2.snapshot()["holds"] if h["batch_id"] == "B-1"]
            reqs_b1 = [r for r in chk2.snapshot()["reinspection_requests"] if r["batch_id"] == "B-1"]
            # Two valid serializable outcomes:
            # (a) hold first -> reinsp STATE_CONFLICT -> held, v=2, 1 hold, 0 reqs
            # (b) reinsp first -> hold upgrades reinspection_pending->held -> held, v=3, 1 hold, 1 req
            self.assertEqual(final_b1["status"], "held")
            self.assertEqual(res["hold"], "ok")
            if res["reinsp"] == "STATE_CONFLICT":
                self.assertEqual(final_b1["version"], 2)
                self.assertEqual((len(holds_b1), len(reqs_b1)), (1, 0))
            else:
                self.assertEqual(res["reinsp"], "ok")
                self.assertEqual(final_b1["version"], 3)
                self.assertEqual((len(holds_b1), len(reqs_b1)), (1, 1))
            chk2.close()


if __name__ == "__main__":
    unittest.main()
