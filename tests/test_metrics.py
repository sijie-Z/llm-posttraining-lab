"""Tests for ailab.metrics (SPEC §8): formulas checked against brute force."""
from __future__ import annotations

import itertools
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ailab import metrics  # noqa: E402


def brute_pass_at_k(n: int, c: int, k: int) -> float:
    """Enumerate every k-subset of n trials; count those containing a success."""
    total = 0
    with_success = 0
    for combo in itertools.combinations(range(n), k):
        total += 1
        if any(index < c for index in combo):
            with_success += 1
    return with_success / total


def brute_pass_hat_k(n: int, c: int, k: int) -> float:
    """Enumerate every k-subset of n trials; count those that are all successes."""
    total = 0
    all_success = 0
    for combo in itertools.combinations(range(n), k):
        total += 1
        if all(index < c for index in combo):
            all_success += 1
    return all_success / total


class WilsonTests(unittest.TestCase):
    def test_known_values(self):
        low, high = metrics.wilson_ci(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=4)
        self.assertAlmostEqual(high, 0.7634, places=4)

    def test_boundary_values(self):
        low, high = metrics.wilson_ci(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.2775, places=4)

        low, high = metrics.wilson_ci(10, 10)
        self.assertAlmostEqual(low, 0.7225, places=4)
        self.assertEqual(high, 1.0)

    def test_empty_sample(self):
        self.assertEqual(metrics.wilson_ci(0, 0), (0.0, 1.0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            metrics.wilson_ci(5, 4)
        with self.assertRaises(ValueError):
            metrics.wilson_ci(-1, 4)
        with self.assertRaises(ValueError):
            metrics.wilson_ci(1, -1)


class PassAtKTests(unittest.TestCase):
    def test_matches_brute_force_enumeration(self):
        for n in range(1, 8):
            for c in range(0, n + 1):
                for k in range(1, n + 1):
                    with self.subTest(n=n, c=c, k=k):
                        self.assertAlmostEqual(
                            metrics.pass_at_k(n, c, k),
                            brute_pass_at_k(n, c, k),
                            places=12,
                        )
                        self.assertAlmostEqual(
                            metrics.pass_hat_k(n, c, k),
                            brute_pass_hat_k(n, c, k),
                            places=12,
                        )

    def test_extremes(self):
        self.assertEqual(metrics.pass_at_k(5, 0, 1), 0.0)
        self.assertEqual(metrics.pass_at_k(5, 5, 1), 1.0)
        self.assertEqual(metrics.pass_at_k(5, 3, 5), 1.0)
        self.assertEqual(metrics.pass_hat_k(5, 4, 1), 4 / 5)
        self.assertEqual(metrics.pass_hat_k(5, 4, 2), 0.6)  # C(4,2)/C(5,2)
        self.assertEqual(metrics.pass_hat_k(5, 1, 2), 0.0)  # C(1,2) == 0
        self.assertEqual(metrics.pass_hat_k(5, 5, 5), 1.0)

    def test_invalid_inputs(self):
        for k in (0, -1):
            with self.assertRaises(ValueError):
                metrics.pass_at_k(3, 1, k)
            with self.assertRaises(ValueError):
                metrics.pass_hat_k(3, 1, k)
        with self.assertRaises(ValueError):
            metrics.pass_at_k(3, 1, 4)
        with self.assertRaises(ValueError):
            metrics.pass_hat_k(3, 1, 4)
        with self.assertRaises(ValueError):
            metrics.pass_at_k(3, 4, 1)
        with self.assertRaises(ValueError):
            metrics.pass_at_k(-1, 0, 1)


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation(self):
        values = [1, 2, 3, 4]
        self.assertEqual(metrics.percentile(values, 0), 1.0)
        self.assertEqual(metrics.percentile(values, 25), 1.75)
        self.assertEqual(metrics.percentile(values, 50), 2.5)
        self.assertAlmostEqual(metrics.percentile(values, 95), 3.85)
        self.assertEqual(metrics.percentile(values, 100), 4.0)

    def test_unsorted_and_single(self):
        self.assertEqual(metrics.percentile([4, 1, 3, 2], 50), 2.5)
        self.assertEqual(metrics.percentile([7], 50), 7.0)

    def test_empty_and_none(self):
        self.assertIsNone(metrics.percentile([], 50))
        self.assertIsNone(metrics.percentile([None, None], 95))

    def test_invalid_q(self):
        with self.assertRaises(ValueError):
            metrics.percentile([1, 2], -1)
        with self.assertRaises(ValueError):
            metrics.percentile([1, 2], 101)


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.results = [
            {
                "task_id": "T-1",
                "passed": True,
                "tool_calls": 2,
                "error_calls": 0,
                "wall_ms": 10.0,
                "has_fault": False,
                "tokens_in": None,
                "tokens_out": None,
            },
            {
                "task_id": "T-1",
                "passed": True,
                "tool_calls": 4,
                "error_calls": 1,
                "wall_ms": 20.0,
                "has_fault": False,
                "tokens_in": None,
                "tokens_out": None,
            },
            {
                "task_id": "T-2",
                "passed": False,
                "tool_calls": 1,
                "error_calls": 0,
                "wall_ms": 30.0,
                "has_fault": True,
                "tokens_in": 100,
                "tokens_out": 50,
            },
            {
                "task_id": "T-2",
                "passed": True,
                "tool_calls": 3,
                "error_calls": 2,
                "wall_ms": 40.0,
                "has_fault": True,
                "tokens_in": 300,
                "tokens_out": 150,
            },
        ]

    def test_full_aggregate(self):
        summary = metrics.aggregate(self.results, k=2, trials=2)
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["num_tasks"], 2)
        self.assertEqual(summary["trials"], 2)
        self.assertEqual(summary["k"], 2)
        self.assertEqual(summary["successes"], 3)
        self.assertAlmostEqual(summary["success_rate"], 0.75)
        self.assertEqual(summary["success_ci95"], list(metrics.wilson_ci(3, 4)))
        # T-1: 2/2 -> pass@2 = 1.0; T-2: 1/2 -> pass@2 = 1.0.
        self.assertAlmostEqual(summary["pass_at_k"], 1.0)
        # T-1: 2/2 -> pass^2 = 1.0; T-2: 1/2 -> pass^2 = 0.0.
        self.assertAlmostEqual(summary["pass_hat_k"], 0.5)
        self.assertAlmostEqual(summary["avg_tool_calls"], 2.5)
        self.assertAlmostEqual(summary["avg_error_calls"], 0.75)
        self.assertAlmostEqual(summary["recovery_rate"], 0.5)
        self.assertEqual(summary["recovery_trials"], 2)
        self.assertAlmostEqual(summary["p50_ms"], 25.0)
        self.assertAlmostEqual(summary["p95_ms"], 38.5)
        self.assertAlmostEqual(summary["avg_tokens_in"], 200.0)
        self.assertAlmostEqual(summary["avg_tokens_out"], 100.0)
        self.assertEqual(summary["tokens_reported"], 2)

    def test_default_k_is_one(self):
        summary = metrics.aggregate(self.results, trials=2)
        self.assertEqual(summary["k"], 1)
        self.assertAlmostEqual(summary["pass_at_k"], 0.75)
        self.assertAlmostEqual(summary["pass_hat_k"], 0.75)

    def test_tokens_absent_are_none(self):
        results = [
            {
                "task_id": "T-1",
                "passed": True,
                "tool_calls": 1,
                "error_calls": 0,
                "wall_ms": 1.0,
            }
        ]
        summary = metrics.aggregate(results, trials=1)
        self.assertIsNone(summary["avg_tokens_in"])
        self.assertIsNone(summary["avg_tokens_out"])
        self.assertEqual(summary["tokens_reported"], 0)
        self.assertIsNone(summary["recovery_rate"])

    def test_empty_results(self):
        summary = metrics.aggregate([], k=1, trials=None)
        self.assertEqual(summary["n"], 0)
        self.assertEqual(summary["num_tasks"], 0)
        self.assertIsNone(summary["success_rate"])
        self.assertIsNone(summary["success_ci95"])
        self.assertIsNone(summary["pass_at_k"])
        self.assertIsNone(summary["p50_ms"])
        self.assertIsNone(summary["avg_tool_calls"])

    def test_invalid_trials_and_k(self):
        with self.assertRaises(ValueError):
            metrics.aggregate(self.results, k=3, trials=2)
        mixed = self.results[:3]  # T-1 twice, T-2 once
        with self.assertRaises(ValueError):
            metrics.aggregate(mixed, k=1, trials=None)
        with self.assertRaises(ValueError):
            metrics.aggregate(mixed, k=1, trials=2)
        with self.assertRaises(ValueError):
            metrics.aggregate(self.results, k=0, trials=2)


if __name__ == "__main__":
    unittest.main()
