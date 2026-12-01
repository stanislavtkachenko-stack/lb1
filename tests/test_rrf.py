"""Unit tests for RRF; no embedding model or database required."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybrid_search import reciprocal_rank_fusion


def hit(key, score=1.0):
    return {"chunk_id": key, "title": key, "text": key,
            "url": "https://example.com/" + key, "score": score}


class RRFTests(unittest.TestCase):
    def test_shared_chunk_wins_and_scores(self):
        rows = reciprocal_rank_fusion([hit("A"), hit("B")],
                                      [hit("C"), hit("B")], 3)
        self.assertEqual([x["chunk_id"] for x in rows], ["B", "A", "C"])
        self.assertTrue(math.isclose(rows[0]["rrf_score"], 2 / 62))
        self.assertTrue(math.isclose(rows[1]["rrf_score"], 1 / 61))
        self.assertIsNone(rows[1]["bm25_rank"])
        self.assertEqual(rows[0]["dense_rank"], 2)
        self.assertEqual(rows[0]["bm25_rank"], 2)

    def test_duplicate_and_top_k(self):
        rows = reciprocal_rank_fusion([hit("A"), hit("A"), hit("B")], [], 1)
        self.assertEqual(len(rows), 1)
        self.assertTrue(math.isclose(rows[0]["rrf_score"], 1 / 61))

    def test_raw_scores_do_not_affect_fusion(self):
        rows = reciprocal_rank_fusion([hit("A", 0.01), hit("B", 0.99)],
                                      [hit("B", 900)], 2)
        self.assertEqual(rows[0]["chunk_id"], "B")

    def test_empty_and_invalid_parameters(self):
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([], [], top_k=0)


if __name__ == "__main__":
    unittest.main()
