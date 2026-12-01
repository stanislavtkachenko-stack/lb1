"""Integration contract tests with mocked retrieval and local model."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_cli import ask, save_json, main
from validate_citations import validate_citations, REFUSAL

HITS = [{"chunk_id": f"wiki-{i}-0001", "title": f"Title {i}",
         "url": f"https://example.com/{i}", "text": "Test context.",
         "rrf_score": 0.03, "rank": i, "method": "hybrid"}
        for i in range(1, 4)]


class PipelineTests(unittest.TestCase):
    @patch("rag_cli.hybrid_search", return_value=HITS)
    @patch("generate_answer.generate_answer", return_value="A byte has eight bits [2].")
    def test_pipeline(self, generation, retrieval):
        result = ask("What is a byte?")
        retrieval.assert_called_once_with("What is a byte?", top_k=3, candidate_k=20,
                                          k=60, device="cpu")
        self.assertEqual(generation.call_args.args[1], HITS)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"][0]["chunk_id"], HITS[1]["chunk_id"])
        self.assertEqual(len(result["retrieved_chunks"]), 3)

    @patch("rag_cli.hybrid_search", return_value=HITS)
    @patch("generate_answer.generate_answer", return_value="Fact [9].")
    def test_invalid_citation(self, generation, retrieval):
        result = ask("What is a byte?")
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["citations"], [])
        generation.assert_called_once()

    @patch("rag_cli.hybrid_search", return_value=[])
    def test_missing_context(self, retrieval):
        self.assertEqual(ask("Question?")["answer"], REFUSAL)

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            ask(" ")

    def test_save_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reports" / "answer.json"
            save_json(path, {"answer": "Test", "status": "answered"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["status"],
                             "answered")

    @patch("rag_cli.resolve_model_path", return_value="local-model")
    @patch("rag_cli.ask")
    @patch("rag_cli.print_result")
    def test_demo_saves_all_results(self, printer, pipeline, resolver):
        pipeline.side_effect = lambda q, **kwargs: {
            "query": q, **validate_citations(REFUSAL, [])}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.json"
            self.assertEqual(main(["--demo", "--output", str(path)]), 0)
            rows = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 5)
            self.assertEqual(pipeline.call_count, 5)


if __name__ == "__main__":
    unittest.main()
