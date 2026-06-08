"""Tests for evaluation metrics."""

import unittest

import numpy as np

from src.metrics import (
    compute_diversity,
    compute_gt_in_top_k,
    compute_gt_reachable,
    compute_lake_coverage,
    compute_table_precision,
    compute_table_recall,
    extract_gt_table_ids,
    is_report_eligible_iteration,
    is_successful_iteration,
)
from src.sql_db import extract_tables_from_sql


class TestMetrics(unittest.TestCase):
    def test_extract_tables_from_sql(self):
        sql = """
        SELECT Stadium, MAX(cap_num) AS Capacity
        FROM (
          SELECT Stadium, cap_num FROM T1480
          UNION ALL
          SELECT Stadium, cap_num FROM T3527
        )
        JOIN T7130 ON T7130.id = T1480.id
        """
        tables = extract_tables_from_sql(sql)
        self.assertEqual(tables, {"T1480", "T3527", "T7130"})

    def test_table_recall_and_precision(self):
        gt = {"T1", "T2", "T3", "T4"}
        used = {"T1", "T2", "T99"}
        self.assertEqual(compute_table_recall(used, gt), 0.5)
        self.assertEqual(compute_table_precision(used, gt), 2 / 3)

    def test_extract_gt_table_ids(self):
        self.assertEqual(
            extract_gt_table_ids({"tables": ["T1", "T2"]}),
            ["T1", "T2"],
        )
        self.assertEqual(
            extract_gt_table_ids({"table": ["T3", "T4"]}),
            ["T3", "T4"],
        )
        self.assertEqual(
            extract_gt_table_ids({"tables": ["T1"], "table": ["T2"]}),
            ["T1"],
        )
        self.assertIsNone(extract_gt_table_ids(None))
        self.assertIsNone(extract_gt_table_ids({}))

    def test_lake_coverage(self):
        self.assertEqual(compute_lake_coverage({"T1", "T2"}, 1000), 0.002)

    def test_gt_retrieval_metrics(self):
        gt = {"T1", "T2", "T3"}
        top_k = ["T1", "T5", "T6"]
        clusters = [
            {"tables": [{"table_id": "T1"}, {"table_id": "T7"}]},
            {"tables": [{"table_id": "T8"}]},
            {"tables": [{"table_id": "T2"}, {"table_id": "T5"}]},
        ]
        self.assertEqual(compute_gt_in_top_k(gt, top_k), 1 / 3)
        self.assertEqual(compute_gt_reachable(gt, clusters, top_k), 2 / 3)

    def test_is_successful_iteration(self):
        self.assertTrue(is_successful_iteration({"ok": True, "row_count": 1}))
        self.assertFalse(is_successful_iteration({"ok": True, "row_count": 0}))
        self.assertFalse(is_successful_iteration({"ok": False, "row_count": 5}))

    def test_is_report_eligible_iteration(self):
        self.assertTrue(
            is_report_eligible_iteration(
                {
                    "needs_sql": True,
                    "execution": {"ok": True, "row_count": 3},
                }
            )
        )
        self.assertFalse(
            is_report_eligible_iteration(
                {
                    "needs_sql": True,
                    "execution": {"ok": False, "row_count": 0},
                }
            )
        )
        self.assertFalse(
            is_report_eligible_iteration(
                {
                    "needs_sql": True,
                    "execution": {"ok": True, "row_count": 0},
                }
            )
        )
        self.assertTrue(
            is_report_eligible_iteration(
                {"needs_sql": False, "answer": "from passages"}
            )
        )

    def test_diversity(self):
        class _FakeEmbedder:
            def encode(self, texts, show_progress_bar=False, feature="embedding"):
                out = []
                for i, _ in enumerate(texts):
                    v = np.zeros(4, dtype=np.float64)
                    v[i % 4] = 1.0
                    out.append(v)
                return np.asarray(out, dtype=np.float64)

        texts = ["a", "b", "c"]
        div = compute_diversity(texts, _FakeEmbedder())
        self.assertIsNotNone(div["mean"])
        self.assertIsNotNone(div["max"])
        self.assertGreater(div["mean"], 0.5)

        single = compute_diversity(["only"], _FakeEmbedder())
        self.assertIsNone(single["mean"])


if __name__ == "__main__":
    unittest.main()
