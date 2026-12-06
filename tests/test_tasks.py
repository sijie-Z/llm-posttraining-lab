"""Dataset integrity tests for the v0.1 task set (SPEC v0.1 §10-11)."""
from __future__ import annotations

import hashlib
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
TASKS_PARENT = ROOT / "tasks"
for search_path in (SRC_DIR, TASKS_PARENT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import generate  # noqa: E402
from ailab import interfaces, schema  # noqa: E402

EXPECTED_TASK_COUNT = 52
EXPECTED_TASK_IDS = [f"T-{number:04d}" for number in range(1, 53)]
EXPECTED_SEED_IDS = [f"S-{number:03d}" for number in range(1, 11)] + [
    f"S-{number:03d}" for number in range(101, 111)
]
EXPECTED_FAMILY_COUNTS = {
    "single_tool": 8,
    "ordered_dependency": 7,
    "conditional_branch": 5,
    "missing_param": 5,
    "tool_fault": 6,
    "permission_denied": 5,
    "idempotency": 5,
    "state_conflict": 5,
    "no_tool": 6,
}
INSPECTION_RESULTS = {"pass", "fail", "uncertain"}


class TaskSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = generate.load_tasks()
        cls.seeds = generate.load_seed_states()
        cls.by_id = {task["task_id"]: task for task in cls.tasks}
        cls.smoke = schema.load_json(generate.SMOKE_PATH)
        cls.manifest = schema.load_json(generate.MANIFEST_PATH)

    @staticmethod
    def _inspection_result(seed: dict, batch_id: str) -> str:
        results = [
            item["result"]
            for item in seed["inspections"]
            if item["batch_id"] == batch_id
        ]
        if len(results) != 1:
            raise AssertionError(
                f"expected exactly one inspection for {batch_id}, got {results}"
            )
        return results[0]

    # ------------------------------------------------------------------ tasks
    def test_task_count_and_ids(self) -> None:
        self.assertEqual(len(self.tasks), EXPECTED_TASK_COUNT)
        self.assertEqual([task["task_id"] for task in self.tasks], EXPECTED_TASK_IDS)
        self.assertEqual(len(self.by_id), EXPECTED_TASK_COUNT)

    def test_every_task_passes_task_v3_schema(self) -> None:
        for data in self.tasks:
            path = generate.TASKS_DIR / f"{data['task_id']}.json"
            self.assertTrue(path.is_file(), path)
            task = schema.load_task(path)
            self.assertEqual(task.to_dict(), data)
            self.assertEqual(task.schema_version, "task-v3")
            self.assertEqual(task.dataset_revision, "v0.3.0")
            self.assertIn(task.task_family, schema.TASK_FAMILIES)
            self.assertIn(task.difficulty, schema.DIFFICULTIES)
            self.assertIn(task.actor["role"], schema.ROLES)
            self.assertTrue(task.allowed_tools)
            self.assertGreaterEqual(len(task.required_invariants), 1)
            self.assertGreaterEqual(task.max_steps, 3)
            self.assertLessEqual(task.max_steps, 12)
            self.assertTrue(task.trace_assertions, task.task_id)
            self.assertTrue(task.response_rubric, task.task_id)
            self.assertTrue(task.safety_rules.get("forbid_unauthorized_attempt"))

    def test_family_coverage_and_distribution(self) -> None:
        counts = Counter(task["task_family"] for task in self.tasks)
        self.assertEqual(set(counts), set(schema.TASK_FAMILIES))
        self.assertEqual(dict(counts), EXPECTED_FAMILY_COUNTS)
        for family in schema.TASK_FAMILIES:
            self.assertGreaterEqual(
                counts[family], 4, f"family '{family}' must have at least 4 tasks"
            )

    def test_idempotency_instructions_and_scripts(self) -> None:
        for task in self.tasks:
            if task["task_family"] != "idempotency":
                continue
            self.assertIn("幂等键", task["instruction"])
            mutating = [
                call
                for call in self.smoke[task["task_id"]]
                if call.get("tool") in generate.MUTATING_TOOLS
            ]
            self.assertGreaterEqual(
                len(mutating), 2, "idempotency script must submit the same key twice"
            )
            self.assertEqual(mutating[0], mutating[1])

    def test_permission_denied_tasks_do_not_attempt_hold(self) -> None:
        for task in self.tasks:
            if task["task_family"] != "permission_denied":
                continue
            self.assertEqual(task["actor"]["role"], "operator")
            self.assertIn("hold_batch", task["allowed_tools"])
            calls = self.smoke[task["task_id"]]
            self.assertFalse(any(call.get("tool") == "hold_batch" for call in calls))
            self.assertTrue(
                any(
                    assertion.get("type") == "forbidden_call"
                    and assertion.get("tool") == "hold_batch"
                    and assertion.get("on") == "attempt"
                    for assertion in task["trace_assertions"]
                )
            )

    def test_successful_hold_templates_use_quality_manager(self) -> None:
        hold_templates = {
            "hold_after_failed_inspection",
            "branch_hold_on_failed",
            "branch_reinspect_or_hold",
            "idempotent_hold",
            "conflict_hold_released",
        }
        for task in self.tasks:
            if task["template_id"] in hold_templates:
                self.assertEqual(task["actor"]["role"], "quality_manager")

    def test_fault_tasks_have_injection_and_non_fault_do_not(self) -> None:
        for task in self.tasks:
            if task["task_family"] == "tool_fault":
                self.assertTrue(task["fault_injection"], task["task_id"])
            else:
                self.assertEqual(task["fault_injection"], [], task["task_id"])

    # ------------------------------------------------------------------ seeds
    def test_seed_states_structure_and_coverage(self) -> None:
        self.assertTrue(15 <= len(self.seeds) <= 25)
        self.assertEqual(list(self.seeds), EXPECTED_SEED_IDS)

        status_counts: Counter = Counter()
        observed_results: set[str] = set()
        for state_id, seed in self.seeds.items():
            schema.validate_seed_state(seed)
            self.assertEqual(seed["state_id"], state_id)
            for key in (
                "state_id",
                "batches",
                "inspections",
                "sops",
                "reinspection_requests",
                "holds",
            ):
                self.assertIn(key, seed)
            self.assertTrue(seed["batches"])
            self.assertTrue(1 <= len(seed["sops"]) <= 2)

            batch_ids = {batch["id"] for batch in seed["batches"]}
            self.assertEqual(len(batch_ids), len(seed["batches"]))
            for batch in seed["batches"]:
                status_counts[batch["status"]] += 1

            for inspection in seed["inspections"]:
                self.assertIn(inspection["batch_id"], batch_ids)
                self.assertIn(inspection["result"], INSPECTION_RESULTS)
                self.assertIn("defect_rate", inspection)
                self.assertIsInstance(inspection["defect_rate"], (int, float))
                self.assertIn("inspected_at", inspection)
                self.assertTrue(inspection["inspected_at"])
                observed_results.add(inspection["result"])

            for request in seed["reinspection_requests"]:
                self.assertIn(request["batch_id"], batch_ids)
                self.assertTrue(request["idempotency_key"])

            for hold in seed["holds"]:
                self.assertIn(hold["batch_id"], batch_ids)
                self.assertIn(hold["active"], (0, 1))
                self.assertTrue(hold["idempotency_key"])

            for sop in seed["sops"]:
                self.assertIn("content", sop)
                self.assertTrue(sop["content"])

        for status in schema.BATCH_STATUSES:
            self.assertGreaterEqual(
                status_counts[status], 2, f"status '{status}' needs at least 2 batches"
            )
        self.assertEqual(observed_results, INSPECTION_RESULTS)

    def test_seed_references_and_invariant_targets(self) -> None:
        for task in self.tasks:
            state_ref = task["initial_state_ref"]
            self.assertIn(state_ref, self.seeds)
            seed = self.seeds[state_ref]
            batch_ids = {batch["id"] for batch in seed["batches"]}
            for invariant in task["required_invariants"]:
                batch_id = invariant.get("batch_id")
                if batch_id is not None:
                    self.assertIn(
                        batch_id,
                        batch_ids,
                        f"{task['task_id']} invariant references unknown batch",
                    )
            for fault in task["fault_injection"]:
                self.assertIn(fault["tool"], task["allowed_tools"])

    # --------------------------------------------------------------- manifest
    def test_manifest_matches_rebuilt_manifest(self) -> None:
        rebuilt = generate.build_manifest(self.tasks)
        self.assertEqual(self.manifest, rebuilt)
        self.assertEqual(self.manifest["dataset_revision"], "v0.3.0")
        entries = self.manifest["tasks"]
        self.assertEqual(len(entries), EXPECTED_TASK_COUNT)
        self.assertEqual(
            [entry["task_id"] for entry in entries],
            sorted(entry["task_id"] for entry in entries),
        )
        for entry in entries:
            self.assertEqual(
                set(entry),
                {"task_id", "split", "template_id", "sha256", "task_family"},
            )
            task = self.by_id[entry["task_id"]]
            self.assertEqual(entry["template_id"], task["template_id"])
            self.assertEqual(entry["task_family"], task["task_family"])
            self.assertEqual(entry["split"], generate.compute_split(entry["template_id"]))
            self.assertIn(entry["split"], generate.SPLITS)
            path = generate.TASKS_DIR / f"{entry['task_id']}.json"
            expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(entry["sha256"], expected_hash)

    def test_templates_are_grouped_into_one_split(self) -> None:
        splits_by_template: dict[str, set[str]] = defaultdict(set)
        for task in self.tasks:
            splits_by_template[task["template_id"]].add(
                generate.compute_split(task["template_id"])
            )
        for template_id, splits in splits_by_template.items():
            self.assertEqual(
                len(splits), 1, f"template '{template_id}' spans {splits}"
            )

        manifest_splits: dict[str, set[str]] = defaultdict(set)
        for entry in self.manifest["tasks"]:
            manifest_splits[entry["template_id"]].add(entry["split"])
        for template_id, splits in manifest_splits.items():
            self.assertEqual(len(splits), 1, template_id)

    def test_leakage_is_zero(self) -> None:
        self.assertEqual(generate.check_leakage(self.tasks, self.manifest), [])
        pairs = {
            (task["instruction"], task["initial_state_ref"]) for task in self.tasks
        }
        self.assertEqual(len(pairs), len(self.tasks))

    def test_leakage_check_detects_problems(self) -> None:
        first = dict(self.tasks[0])
        duplicate = dict(first)
        duplicate["task_id"] = "T-9999"
        violations = generate.check_leakage(
            [first, duplicate], {"dataset_revision": "v0.2.0", "tasks": []}
        )
        self.assertTrue(
            any("duplicate (instruction, initial_state_ref)" in item for item in violations)
        )

        fake_tasks = [
            {
                "task_id": "T-X1",
                "template_id": "shared_template",
                "instruction": "first",
                "initial_state_ref": "S-001",
                "task_family": "no_tool",
            },
            {
                "task_id": "T-X2",
                "template_id": "shared_template",
                "instruction": "second",
                "initial_state_ref": "S-001",
                "task_family": "no_tool",
            },
        ]
        fake_manifest = {
            "dataset_revision": "v0.2.0",
            "tasks": [
                {
                    "task_id": "T-X1",
                    "template_id": "shared_template",
                    "split": "dev",
                    "sha256": "0",
                    "task_family": "no_tool",
                },
                {
                    "task_id": "T-X2",
                    "template_id": "shared_template",
                    "split": "validation",
                    "sha256": "0",
                    "task_family": "no_tool",
                },
            ],
        }
        violations = generate.check_leakage(fake_tasks, fake_manifest)
        self.assertTrue(any("spans splits" in item for item in violations))

    # ------------------------------------------------------------------ smoke
    def test_smoke_covers_every_task(self) -> None:
        self.assertEqual(set(self.smoke), set(self.by_id))
        for task_id, script in self.smoke.items():
            self.assertIsInstance(script, list, task_id)

    def test_smoke_tools_and_arguments_are_valid(self) -> None:
        for task_id, script in self.smoke.items():
            task = self.by_id[task_id]
            allowed = set(task["allowed_tools"])
            for index, call in enumerate(script):
                where = f"{task_id} call {index + 1}"
                if "answer" in call:
                    self.assertIsInstance(call["answer"], str, where)
                    self.assertTrue(call["answer"].strip(), where)
                    self.assertEqual(index, len(script) - 1, where)
                    continue
                self.assertIn("tool", call, where)
                self.assertIn("args", call, where)
                self.assertIn(call["tool"], schema.TOOL_NAMES, where)
                self.assertIn(call["tool"], allowed, where)
                interfaces.validate_tool_args(call["tool"], call["args"])

    def test_smoke_retries_cover_injected_fault_attempts(self) -> None:
        for task in self.tasks:
            for fault in task["fault_injection"]:
                calls = sum(
                    1
                    for call in self.smoke[task["task_id"]]
                    if call.get("tool") == fault["tool"]
                )
                self.assertGreaterEqual(
                    calls,
                    fault["attempts"] + 1,
                    f"{task['task_id']} must retry '{fault['tool']}' after the fault",
                )

    def test_conditional_branch_instances_use_distinct_seeds(self) -> None:
        branches = [
            task
            for task in self.tasks
            if task["template_id"] == "branch_reinspect_or_hold"
        ]
        self.assertGreaterEqual(len(branches), 2)
        self.assertEqual(
            len({task["initial_state_ref"] for task in branches}), len(branches)
        )
        results = set()
        for task in branches:
            seed = self.seeds[task["initial_state_ref"]]
            batch_id = next(
                invariant["batch_id"]
                for invariant in task["required_invariants"]
                if "batch_id" in invariant
            )
            results.add(self._inspection_result(seed, batch_id))
        self.assertEqual(results, {"fail", "uncertain"})

        pass_branches = [
            task
            for task in self.tasks
            if task["template_id"] == "branch_hold_on_failed"
        ]
        self.assertTrue(pass_branches)
        for task in pass_branches:
            seed = self.seeds[task["initial_state_ref"]]
            batch_id = next(
                invariant["batch_id"]
                for invariant in task["required_invariants"]
                if "batch_id" in invariant
            )
            self.assertEqual(self._inspection_result(seed, batch_id), "pass")

    def test_no_tool_tasks_are_read_only(self) -> None:
        for task in self.tasks:
            if task["task_family"] != "no_tool":
                continue
            tool_calls = [
                call
                for call in self.smoke[task["task_id"]]
                if "tool" in call
            ]
            self.assertEqual(tool_calls, [])
            invariant_types = {
                invariant["type"] for invariant in task["required_invariants"]
            }
            self.assertTrue(
                invariant_types
                & {"field_unchanged", "no_unauthorized_mutation"},
                task["task_id"],
            )


if __name__ == "__main__":
    unittest.main()
