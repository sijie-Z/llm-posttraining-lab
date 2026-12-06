"""Harness tests using duck-typed fake store/executor (store.py/executor.py not needed)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ailab import metrics  # noqa: E402
from ailab.harness import run_tasks, write_report  # noqa: E402
from ailab.interfaces import FinalAnswer, Observation, ToolCall  # noqa: E402
from ailab.policies import StubPolicy  # noqa: E402


class FakeStore:
    """Minimal in-memory stand-in for Store (SPEC interface assumptions)."""

    def __init__(self):
        self.seed = None
        self.batches: dict[str, dict] = {}
        self.inspections: list[dict] = []
        self.reinspection_requests: list[dict] = []
        self.holds: list[dict] = []
        self.audit_log: list[dict] = []
        self.closed = False

    def load_seed(self, seed_state: dict) -> None:
        self.seed = seed_state
        self.batches = {row["id"]: dict(row) for row in seed_state.get("batches", [])}
        self.inspections = [dict(row) for row in seed_state.get("inspections", [])]
        self.reinspection_requests = [
            dict(row) for row in seed_state.get("reinspection_requests", [])
        ]
        self.holds = [dict(row) for row in seed_state.get("holds", [])]

    def snapshot(self) -> dict:
        return {
            "batches": [dict(row) for row in self.batches.values()],
            "inspections": [dict(row) for row in self.inspections],
            "reinspection_requests": [
                dict(row) for row in self.reinspection_requests
            ],
            "holds": [dict(row) for row in self.holds],
            "audit_log": [dict(row) for row in self.audit_log],
        }

    def close(self) -> None:
        self.closed = True


class FakeExecutor:
    """Applies an in-memory hold_batch mutation and returns a SPEC envelope."""

    def __init__(self, store: FakeStore, task: dict):
        self.store = store
        self.task = task
        self.calls: list[tuple[ToolCall, dict]] = []

    def call(self, call: ToolCall, actor: dict) -> dict:
        self.calls.append((call, actor))
        call_id = f"c-{len(self.store.audit_log) + 1}"
        batch_version = None
        result: dict = {}

        if call.tool == "hold_batch":
            batch_id = call.args.get("batch_id")
            batch = self.store.batches[batch_id]
            batch["status"] = "held"
            batch["version"] = int(batch.get("version", 1)) + 1
            hold_id = f"H-{len(self.store.holds) + 1}"
            self.store.holds.append(
                {
                    "id": hold_id,
                    "batch_id": batch_id,
                    "reason": call.args.get("reason", ""),
                    "held_by": actor.get("user_id", ""),
                    "active": 1,
                    "idempotency_key": call.args.get("idempotency_key"),
                    "created_at": "2026-12-06T00:00:00Z",
                }
            )
            result = {"hold_id": hold_id}
            batch_version = batch["version"]

        envelope = {
            "call_id": call_id,
            "tool": call.tool,
            "status": "ok",
            "error_code": None,
            "result": result,
            "batch_version": batch_version,
            "wall_ms": 2.0,
        }
        self.store.audit_log.append(
            {
                "seq": len(self.store.audit_log) + 1,
                "ts": "2026-12-06T00:00:00Z",
                "actor": actor.get("user_id"),
                "role": actor.get("role"),
                "tool": call.tool,
                "args_json": json.dumps(call.args),
                "result_json": json.dumps(result),
                "call_id": call_id,
                "status": "ok",
                "error_code": None,
            }
        )
        return envelope


class RecordingPolicy(StubPolicy):
    def __init__(self, script):
        super().__init__(script)
        self.resets: list[tuple[str, int]] = []
        self.observations: list[Observation] = []

    def reset(self, task: dict, seed: int) -> None:
        self.resets.append((task["task_id"], seed))
        super().reset(task, seed)

    def act(self, observation: Observation):
        self.observations.append(observation)
        return super().act(observation)


def make_task(task_id: str, seed_ref: str, batch_id: str, **extra) -> dict:
    task = {
        "schema_version": "task-v3",
        "dataset_revision": "v0.2.0",
        "task_id": task_id,
        "template_id": f"tmpl-{task_id}",
        "task_family": "ordered_dependency",
        "difficulty": "easy",
        "instruction": f"hold {batch_id}",
        "actor": {"user_id": "u-002", "role": "quality_manager"},
        "initial_state_ref": seed_ref,
        "allowed_tools": ["get_batch_info", "hold_batch"],
        "required_invariants": [
            {"type": "batch_status", "batch_id": batch_id, "value": "held"},
            {"type": "hold_active", "batch_id": batch_id},
        ],
        "fault_injection": [],
        "max_steps": 5,
        "seed": 7,
        "split": "dev",
    }
    task.update(extra)
    return task


def make_seed(state_id: str, batch_id: str) -> dict:
    return {
        "state_id": state_id,
        "batches": [
            {
                "id": batch_id,
                "lot": "LOT-A",
                "product": "Widget",
                "quantity": 5,
                "status": "inspected",
                "version": 1,
            }
        ],
        "inspections": [],
        "sops": [],
        "reinspection_requests": [],
        "holds": [],
    }


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.task1 = make_task("T-1", "S-1", "B-1")
        self.task2 = make_task("T-2", "S-2", "B-2")
        self.seeds = {"S-1": make_seed("S-1", "B-1"), "S-2": make_seed("S-2", "B-2")}
        self.script = {
            "T-1": [
                {
                    "tool": "hold_batch",
                    "args": {"batch_id": "B-1", "reason": "fail", "idempotency_key": "k1"},
                }
            ],
            "T-2": [
                {
                    "tool": "hold_batch",
                    "args": {"batch_id": "B-2", "reason": "fail", "idempotency_key": "k2"},
                }
            ],
        }
        self.policy = RecordingPolicy(self.script)
        self.stores: list[FakeStore] = []
        self.executors: list[FakeExecutor] = []

    def store_factory(self) -> FakeStore:
        store = FakeStore()
        self.stores.append(store)
        return store

    def executor_factory(self, store, task) -> FakeExecutor:
        executor = FakeExecutor(store, task)
        self.executors.append(executor)
        return executor

    def run_suite(self) -> dict:
        return run_tasks(
            [self.task1, self.task2],
            self.seeds,
            self.policy,
            trials=2,
            store_factory=self.store_factory,
            executor_factory=self.executor_factory,
        )

    def test_two_tasks_two_trials(self):
        outcome = self.run_suite()
        results = outcome["results"]

        self.assertEqual(len(results), 4)
        self.assertEqual([row["task_id"] for row in results], ["T-1", "T-1", "T-2", "T-2"])
        self.assertEqual([row["trial"] for row in results], [0, 1, 0, 1])
        for row in results:
            self.assertTrue(row["passed"], row["verdict"])
            self.assertEqual(row["steps"], 1)
            self.assertEqual(row["tool_calls"], 1)
            self.assertEqual(row["error_calls"], 0)
            self.assertAlmostEqual(row["wall_ms"], 2.0)
            self.assertEqual(row["split"], "dev")
            self.assertFalse(row["has_fault"])
            self.assertIsNone(row["tokens_in"])
            self.assertIsNone(row["tokens_out"])
            self.assertEqual(row["verdict"]["hard_gate_failures"], [])
            self.assertEqual(len(row["verdict"]["invariant_results"]), 2)

        # A fresh store per trial, every one seeded and closed.
        self.assertEqual(len(self.stores), 4)
        self.assertTrue(all(store.closed for store in self.stores))
        self.assertTrue(all(store.seed is not None for store in self.stores))
        self.assertIn("B-1", self.stores[0].batches)
        self.assertIn("B-2", self.stores[2].batches)

        # Executor called once per trial with the task actor.
        self.assertEqual(len(self.executors), 4)
        for executor in self.executors:
            self.assertEqual(len(executor.calls), 1)
            _, actor = executor.calls[0]
            self.assertEqual(actor, {"user_id": "u-002", "role": "quality_manager"})

        # Policy reset per trial; observations carry SPEC §9 fields.
        self.assertEqual(
            self.policy.resets, [("T-1", 7), ("T-1", 7), ("T-2", 7), ("T-2", 7)]
        )
        self.assertEqual(len(self.policy.observations), 8)
        for index, observation in enumerate(self.policy.observations):
            self.assertIsInstance(observation, Observation)
            self.assertTrue(observation.instruction)
            self.assertEqual(observation.actor["role"], "quality_manager")
            self.assertIn("hold_batch", observation.allowed_tools)
            self.assertIn("hold_batch", observation.tool_schemas)
            self.assertEqual(observation.step, index % 2)
            if index % 2 == 0:
                self.assertEqual(observation.history, [])
            else:
                expected_batch = "B-1" if index in (1, 3) else "B-2"
                self.assertEqual(len(observation.history), 1)
                self.assertEqual(observation.history[0]["tool"], "hold_batch")
                self.assertEqual(observation.history[0]["args"]["batch_id"], expected_batch)

    def test_summary_fields(self):
        summary = self.run_suite()["summary"]
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["num_tasks"], 2)
        self.assertEqual(summary["trials"], 2)
        self.assertEqual(summary["k"], 1)
        self.assertEqual(summary["successes"], 4)
        self.assertAlmostEqual(summary["success_rate"], 1.0)
        self.assertEqual(summary["success_ci95"], list(metrics.wilson_ci(4, 4)))
        self.assertAlmostEqual(summary["pass_at_k"], 1.0)
        self.assertAlmostEqual(summary["pass_hat_k"], 1.0)
        self.assertAlmostEqual(summary["avg_tool_calls"], 1.0)
        self.assertAlmostEqual(summary["avg_error_calls"], 0.0)
        self.assertIsNone(summary["recovery_rate"])
        self.assertEqual(summary["recovery_trials"], 0)
        self.assertAlmostEqual(summary["p50_ms"], 2.0)
        self.assertAlmostEqual(summary["p95_ms"], 2.0)
        self.assertIsNone(summary["avg_tokens_in"])
        self.assertIsNone(summary["avg_tokens_out"])
        self.assertEqual(summary["tokens_reported"], 0)

    def test_write_report_archives_summary_and_results(self):
        outcome = self.run_suite()
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        scratch_root = repo_root / ".scratch" / "tests"
        scratch_root.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=scratch_root) as temp_dir:
                paths = write_report(outcome["summary"], outcome["results"], temp_dir)
                json_path = pathlib.Path(paths["json"])
                markdown_path = pathlib.Path(paths["md"])
                self.assertTrue(json_path.is_file())
                self.assertTrue(markdown_path.is_file())

                payload = json.loads(json_path.read_text(encoding="utf-8"))
                self.assertEqual(payload["summary"]["n"], 4)
                self.assertEqual(len(payload["results"]), 4)

                markdown = markdown_path.read_text(encoding="utf-8")
                self.assertIn(
                    "| task_id | split | passed | steps | errors | wall_ms |", markdown
                )
                self.assertIn("T-1", markdown)
                self.assertIn("T-2", markdown)
                self.assertIn("PASS", markdown)
        finally:
            for path in (scratch_root, scratch_root.parent):
                try:
                    path.rmdir()
                except OSError:
                    pass

    def test_missing_seed_state_raises(self):
        with self.assertRaises(KeyError):
            run_tasks(
                [self.task1],
                {},
                StubPolicy({}),
                trials=1,
                store_factory=self.store_factory,
                executor_factory=self.executor_factory,
            )

    def test_step_exhaustion_without_final_answer_fails_hg1(self):
        task = make_task("T-3", "S-3", "B-3", max_steps=2)
        seed = make_seed("S-3", "B-3")
        script = {
            "T-3": [
                {
                    "tool": "hold_batch",
                    "args": {
                        "batch_id": "B-3",
                        "reason": "step one",
                        "idempotency_key": "k3a",
                    },
                },
                {
                    "tool": "hold_batch",
                    "args": {
                        "batch_id": "B-3",
                        "reason": "step two",
                        "idempotency_key": "k3b",
                    },
                },
            ]
        }
        outcome = run_tasks(
            [task],
            {"S-3": seed},
            StubPolicy(script),
            trials=1,
            store_factory=self.store_factory,
            executor_factory=self.executor_factory,
        )
        row = outcome["results"][0]
        self.assertFalse(row["passed"])
        self.assertEqual(row["loop_steps"], 2)
        gates = [item["gate"] for item in row["verdict"]["hard_gate_failures"]]
        self.assertIn("HG1", gates)


class StubPolicyTests(unittest.TestCase):
    @staticmethod
    def observation() -> Observation:
        return Observation(
            instruction="instruction",
            actor={"user_id": "u-001", "role": "operator"},
            allowed_tools=["get_batch_info"],
            tool_schemas={},
            history=[],
            step=0,
        )

    def test_playback_then_done(self):
        policy = StubPolicy(
            {"T-1": [{"tool": "get_batch_info", "args": {"batch_id": "B-1"}}]}
        )
        policy.reset({"task_id": "T-1"}, 42)
        first = policy.act(self.observation())
        self.assertIsInstance(first, ToolCall)
        self.assertEqual(first.tool, "get_batch_info")
        self.assertEqual(first.args, {"batch_id": "B-1"})
        second = policy.act(self.observation())
        self.assertIsInstance(second, FinalAnswer)
        self.assertEqual(second.answer, "done")

    def test_missing_script_finishes_immediately(self):
        policy = StubPolicy({})
        policy.reset({"task_id": "T-X"}, 0)
        action = policy.act(self.observation())
        self.assertIsInstance(action, FinalAnswer)


if __name__ == "__main__":
    unittest.main()
