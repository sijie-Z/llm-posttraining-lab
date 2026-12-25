from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ailab.metrics import cluster_bootstrap_paired_diff, leave_one_group_out  # noqa: E402
from scripts.check_split_leakage import jaccard, ngrams, normalize_text  # noqa: E402


class ClusterStatsTests(unittest.TestCase):
    def test_cluster_bootstrap_pairs_groups(self):
        a = {"g1": [0, 0], "g2": [0, 1], "g3": [1, 0]}
        b = {"g1": [1, 1], "g2": [0, 1], "g3": [1, 1]}
        result = cluster_bootstrap_paired_diff(a, b, n_boot=500, seed=1)
        self.assertEqual(result["n_clusters"], 3)
        self.assertEqual(result["n_tasks"], 6)
        self.assertAlmostEqual(result["mean_diff"], 3 / 6)
        self.assertEqual(len(result["ci95"]), 2)
        self.assertIsNotNone(result["warning"])

    def test_group_keys_must_match(self):
        with self.assertRaises(ValueError):
            cluster_bootstrap_paired_diff({"a": [0]}, {"b": [1]})

    def test_leave_one_group_out(self):
        a = {"g1": [0, 0], "g2": [0, 0], "g3": [0, 0]}
        b = {"g1": [1, 1], "g2": [1, 1], "g3": [0, 0]}
        result = leave_one_group_out(a, b)
        self.assertEqual(result["n_clusters"], 3)
        self.assertEqual(result["most_sensitive_group"], "g3")
        self.assertAlmostEqual(result["overall_diff"], 4 / 6)


class LeakageHelpersTests(unittest.TestCase):
    def test_normalize_and_ngrams(self):
        text = normalize_text("查询 B-3001 的状态！")
        self.assertEqual(text, "查询b3001的状态")
        self.assertEqual(len(ngrams("abcdef", 5)), 2)
        self.assertEqual(jaccard({"a", "b"}, {"b", "c"}), 1 / 3)


if __name__ == "__main__":
    unittest.main()
