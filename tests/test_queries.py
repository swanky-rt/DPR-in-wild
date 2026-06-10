"""Tests for query loading."""

import json
import tempfile
import unittest

from src.queries import dedupe_ground_truth, load_queries_from_file


class TestLoadQueries(unittest.TestCase):
    def test_dedupes_ground_truth_table_and_passage_ids(self):
        payload = [
            {
                "query_id": "q1",
                "query_text": "example query",
                "ground_truth": {
                    "n_table": 3,
                    "table": ["T1", "T2", "T1"],
                    "n_text": 4,
                    "text": ["P1", "P2", "P1", "P3"],
                },
            }
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(payload, f)
            f.flush()
            records = load_queries_from_file(f.name)

        gt = records[0]["ground_truth"]
        self.assertEqual(gt["table"], ["T1", "T2"])
        self.assertEqual(gt["text"], ["P1", "P2", "P3"])
        self.assertEqual(gt["n_table"], 2)
        self.assertEqual(gt["n_text"], 3)

    def test_dedupe_ground_truth_updates_counts(self):
        gt = dedupe_ground_truth(
            {
                "n_table": 2,
                "table": ["T1", "T1"],
                "n_text": 3,
                "text": ["P1", "P2", "P1"],
            }
        )
        self.assertEqual(gt["table"], ["T1"])
        self.assertEqual(gt["text"], ["P1", "P2"])
        self.assertEqual(gt["n_table"], 1)
        self.assertEqual(gt["n_text"], 2)

    def test_preserves_ground_truth_without_id_lists(self):
        payload = [
            {
                "query_id": "q1",
                "query_text": "example query",
                "ground_truth": {"answer": "42"},
            }
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(payload, f)
            f.flush()
            records = load_queries_from_file(f.name)

        self.assertEqual(records[0]["ground_truth"], {"answer": "42"})


if __name__ == "__main__":
    unittest.main()
