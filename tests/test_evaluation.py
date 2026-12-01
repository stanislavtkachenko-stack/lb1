import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_rag import (load_gold, recall_at_k, jaccard, has_valid_answer,
                          is_correct_refusal, evaluate_gold)
from validate_citations import REFUSAL


def sample(status="answered", ids=("a", "b"), citations=("a",)):
    return {"status": status, "citation_valid": status != "uncertain",
            "answer": REFUSAL if status == "refused" else "A fact [1].",
            "retrieved_chunks": [{"chunk_id": x} for x in ids],
            "citations": [{"chunk_id": x} for x in citations]}


class EvaluationTests(unittest.TestCase):
    def test_gold_set(self):
        rows, counts, chunks = load_gold()
        self.assertEqual(len(rows), 35)
        self.assertEqual(counts["complex"], 6)
        self.assertEqual(counts["negative"], 4)
        self.assertEqual(chunks, 3473)

    def test_recall_multiple(self):
        self.assertEqual(recall_at_k(sample(), ["a", "c"]), 0.5)
        self.assertEqual(recall_at_k(sample(), ["a", "b"], 1), 0.5)
        self.assertIsNone(recall_at_k(sample(), []))

    def test_jaccard(self):
        self.assertAlmostEqual(jaccard({"a", "b"}, {"b", "c"}), 1 / 3)
        self.assertIsNone(jaccard([], []))

    def test_refusal_not_citation(self):
        result = sample("refused", citations=())
        self.assertTrue(is_correct_refusal(result))
        self.assertFalse(has_valid_answer(result))
        self.assertFalse(is_correct_refusal(sample("uncertain", citations=())))

    def test_metric_denominators(self):
        rows = [
            {"query_id": "q01", "query": "positive", "type": "simple",
             "relevant_chunk_ids": ["a"]},
            {"query_id": "q02", "query": "negative", "type": "negative",
             "relevant_chunk_ids": []},
        ]
        results = {"positive": sample(), "negative": sample("refused", citations=())}
        summary = evaluate_gold(rows, results.__getitem__)["summary"]
        self.assertEqual(summary["macro_recall_at_5"], 1)
        self.assertEqual(summary["valid_cited_answers_all_queries"], 0.5)
        self.assertEqual(summary["valid_cited_answers_positive_queries"], 1)
        self.assertEqual(summary["correct_negative_refusal_rate"], 1)


if __name__ == "__main__":
    unittest.main()
