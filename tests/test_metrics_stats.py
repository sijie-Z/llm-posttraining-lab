"""Tests for task-level bootstrap, paired bootstrap and exact McNemar."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ailab import metrics  # noqa: E402


class BootstrapTests(unittest.TestCase):
    def test_constant_values(self):
        low, high = metrics.bootstrap_ci([0.5, 0.5, 0.5, 0.5], n_boot=500, seed=1)
        self.assertAlmostEqual(low, 0.5)
        self.assertAlmostEqual(high, 0.5)

    def test_interval_contains_mean_and_is_deterministic(self):
        values = [0.0, 0.25, 0.5, 0.75, 1.0]
        first = metrics.bootstrap_ci(values, n_boot=2000, seed=7)
        second = metrics.bootstrap_ci(values, n_boot=2000, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], 0.5)
        self.assertGreaterEqual(first[1], 0.5)

    def test_single_value(self):
        self.assertEqual(metrics.bootstrap_ci([0.3], n_boot=100), (0.3, 0.3))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            metrics.bootstrap_ci([])
        with self.assertRaises(ValueError):
            metrics.bootstrap_ci([0.1], n_boot=0)
        with self.assertRaises(ValueError):
            metrics.bootstrap_ci([0.1], confidence=1.0)


class PairedBootstrapTests(unittest.TestCase):
    def test_consistent_positive_difference(self):
        base = [0.0] * 10
        model = [0.2] * 10
        result = metrics.paired_bootstrap_diff(base, model, n_boot=2000, seed=3)
        self.assertEqual(result["n"], 10)
        self.assertAlmostEqual(result["mean_diff"], 0.2)
        self.assertGreater(result["ci95"][0], 0.0)
        self.assertLess(result["p_value"], 0.05)
        self.assertGreater(result["p_value"], 0.0)

    def test_identical_scores(self):
        scores = [0.1, 0.4, 0.9, 0.5]
        result = metrics.paired_bootstrap_diff(scores, scores, n_boot=1000, seed=0)
        self.assertAlmostEqual(result["mean_diff"], 0.0)
        self.assertEqual(result["p_value"], 1.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            metrics.paired_bootstrap_diff([0.1], [0.1, 0.2])


class McNemarTests(unittest.TestCase):
    def test_all_discordant_one_way(self):
        base = [False] * 10
        model = [True] * 10
        result = metrics.mcnemar_exact(base, model)
        self.assertEqual(result["b"], 10)
        self.assertEqual(result["c"], 0)
        self.assertAlmostEqual(result["p_value"], 2 * (0.5 ** 10))

    def test_balanced_discordant(self):
        base = [False] * 5 + [True] * 5
        model = [True] * 5 + [False] * 5
        result = metrics.mcnemar_exact(base, model)
        self.assertEqual(result["b"], 5)
        self.assertEqual(result["c"], 5)
        self.assertAlmostEqual(result["p_value"], 1.0)

    def test_no_discordant_pairs(self):
        base = [True, False, True]
        result = metrics.mcnemar_exact(base, base)
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["p_value"], 1.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            metrics.mcnemar_exact([True], [])
        with self.assertRaises(ValueError):
            metrics.mcnemar_exact([], [])


class AggregateTaskLevelTests(unittest.TestCase):
    def test_task_level_mean_and_ci(self):
        results = [
            {"task_id": "T-1", "passed": True, "trial_wall_ms": 10.0},
            {"task_id": "T-1", "passed": True, "trial_wall_ms": 20.0},
            {"task_id": "T-2", "passed": True, "trial_wall_ms": 30.0},
            {"task_id": "T-2", "passed": False, "trial_wall_ms": 40.0},
            {"task_id": "T-3", "passed": False, "trial_wall_ms": 50.0},
            {"task_id": "T-3", "passed": False, "trial_wall_ms": 60.0},
        ]
        summary = metrics.aggregate(results, trials=2)
        self.assertAlmostEqual(summary["task_level_mean"], 0.5)
        self.assertIsNotNone(summary["task_level_ci95"])
        self.assertLessEqual(summary["task_level_ci95"][0], 0.5)
        self.assertGreaterEqual(summary["task_level_ci95"][1], 0.5)
        self.assertAlmostEqual(summary["p50_trial_ms"], 35.0)
        self.assertAlmostEqual(summary["p95_trial_ms"], 57.5)

    def test_trial_latency_absent(self):
        summary = metrics.aggregate(
            [{"task_id": "T-1", "passed": True, "wall_ms": 1.0}], trials=1
        )
        self.assertIsNone(summary["p50_trial_ms"])
        self.assertAlmostEqual(summary["p50_tool_ms"], 1.0)


if __name__ == "__main__":
    unittest.main()
