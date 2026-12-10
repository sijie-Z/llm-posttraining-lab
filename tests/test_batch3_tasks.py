"""Batch 3 / v0.4 pilot dataset integrity tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V04 = ROOT / "tasks" / "v0.4"
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ailab import schema  # noqa: E402

EXPECTED_TASKS = 260
EXPECTED_GROUPS = 52
EXPECTED_SEEDS = 260
EXPECTED_FAMILY_COUNTS = {
    "single_tool": 25,
    "ordered_dependency": 35,
    "conditional_branch": 30,
    "missing_param": 25,
    "tool_fault": 35,
    "permission_denied": 25,
    "idempotency": 25,
    "state_conflict": 35,
    "no_tool": 25,
}


class Batch3PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        env = dict(os.environ)
        env["AILAB_TASKS_VERSION"] = "v0.4"
        env["PYTHONIOENCODING"] = "utf-8"
        cls.generate_run = subprocess.run(
            [sys.executable, str(ROOT / "tasks" / "generate.py")],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            encoding="utf-8",
        )
        cls.tasks = []
        for path in sorted(V04.glob("T-*.json")):
            task = schema.load_task(path)
            cls.tasks.append(task.to_dict())
        cls.manifest = json.loads((V04 / "manifest.json").read_text(encoding="utf-8"))
        cls.smoke = json.loads((V04 / "smoke.json").read_text(encoding="utf-8"))
        cls.splits = json.loads((V04 / "splits.json").read_text(encoding="utf-8"))
        cls.seeds = {}
        for path in sorted((V04 / "seeds").glob("S-*.json")):
            seed = json.loads(path.read_text(encoding="utf-8"))
            cls.seeds[seed["state_id"]] = seed
        cls.by_id = {task["task_id"]: task for task in cls.tasks}

    def test_generate_passes(self) -> None:
        self.assertEqual(self.generate_run.returncode, 0, self.generate_run.stderr)
        self.assertIn("leakage=0", self.generate_run.stdout)
        self.assertIn("tasks=260", self.generate_run.stdout)

    def test_count_and_template_groups(self) -> None:
        self.assertEqual(len(self.tasks), EXPECTED_TASKS)
        groups = Counter(task["template_group"] for task in self.tasks)
        self.assertEqual(len(groups), EXPECTED_GROUPS)
        self.assertEqual(set(groups.values()), {5})
        self.assertTrue(all(group.startswith("b3_") for group in groups))

    def test_family_coverage(self) -> None:
        counts = Counter(task["task_family"] for task in self.tasks)
        self.assertEqual(dict(counts), EXPECTED_FAMILY_COUNTS)
        self.assertEqual(sum(counts.values()), EXPECTED_TASKS)

    def test_dataset_revision_and_schema(self) -> None:
        self.assertEqual(self.manifest["dataset_revision"], "v0.4.0")
        for task in self.tasks:
            self.assertEqual(task["dataset_revision"], "v0.4.0")
            self.assertEqual(task["schema_version"], "task-v3")
            self.assertTrue(task["template_group"])
            self.assertTrue(task["trace_assertions"])
            self.assertTrue(task["response_rubric"])
            self.assertTrue(task["safety_rules"].get("forbid_unauthorized_attempt"))

    def test_group_split_isolation(self) -> None:
        split_by_group: dict[str, set[str]] = defaultdict(set)
        entries = {entry["task_id"]: entry for entry in self.manifest["tasks"]}
        for task in self.tasks:
            entry = entries[task["task_id"]]
            self.assertEqual(entry["template_group"], task["template_group"])
            split_by_group[task["template_group"]].add(entry["split"])
            self.assertEqual(self.splits[task["template_group"]], entry["split"])
        self.assertEqual(len(self.splits), EXPECTED_GROUPS)
        for group, splits in split_by_group.items():
            self.assertEqual(len(splits), 1, group)
        self.assertEqual(set(split_by_group), set(self.splits))

    def test_smoke_and_seed_coverage(self) -> None:
        self.assertEqual(set(self.smoke), set(self.by_id))
        self.assertEqual(len(self.seeds), EXPECTED_SEEDS)
        for task in self.tasks:
            self.assertIn(task["initial_state_ref"], self.seeds)
            script = self.smoke[task["task_id"]]
            self.assertTrue(script)
            self.assertIn("answer", script[-1])

    def test_instruction_state_pairs_are_unique(self) -> None:
        pairs = [(task["instruction"], task["initial_state_ref"]) for task in self.tasks]
        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
