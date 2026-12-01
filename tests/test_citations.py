import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validate_citations import validate_citations, REFUSAL, UNCERTAIN
from generate_answer import generate_validated_answer, build_messages


def hit(key):
    return {"chunk_id": key, "title": key, "url": "https://example.com/" + key,
            "text": "Test context."}


HITS = [hit("wiki-1-0001"), hit("wiki-2-0001"), hit("wiki-3-0001")]


class CitationTests(unittest.TestCase):
    def test_valid(self):
        r = validate_citations("A byte has eight bits [2].", HITS)
        self.assertEqual(r["status"], "answered")
        self.assertEqual(r["citations"][0]["chunk_id"], "wiki-2-0001")

    def test_multiple_and_repeated(self):
        r = validate_citations("A fact [2, 1]. Another fact [2][3].", HITS)
        self.assertEqual([x["number"] for x in r["citations"]], [2, 1, 3])

    def test_invalid_number(self):
        for text in ("Fact [4].", "Fact [0].", "Fact [1][99]."):
            with self.subTest(text=text):
                r = validate_citations(text, HITS)
                self.assertEqual(r["status"], "uncertain")
                self.assertEqual(r["answer"], UNCERTAIN)
                self.assertEqual(r["citations"], [])

    def test_missing_citations(self):
        self.assertFalse(validate_citations("A fact.", HITS)["citation_valid"])

    def test_refusal(self):
        r = validate_citations(REFUSAL, HITS)
        self.assertEqual(r["status"], "refused")
        self.assertEqual(r["citations"], [])
        self.assertTrue(r["citation_valid"])

    def test_malformed(self):
        for text in ("Fact [1, x].", "Fact [1", "Fact [1-3].",
                     "Fact [[1]].", "Fact [1][wiki-99-0001]."):
            with self.subTest(text=text):
                self.assertEqual(validate_citations(text, HITS)["status"], "uncertain")

    def test_request_scope(self):
        r = validate_citations("Fact [3].", HITS[:2])
        self.assertEqual(r["status"], "uncertain")

    def test_unknown_raw_id(self):
        r = validate_citations("Fact [1] wiki-99-0001.", HITS)
        self.assertEqual(r["status"], "uncertain")

    def test_empty(self):
        for text in ("", "[1]"):
            self.assertEqual(validate_citations(text, HITS)["status"], "uncertain")

    def test_prompt_numbering(self):
        messages = build_messages("Question?", HITS)
        self.assertIn("[1] wiki-1-0001", messages[1]["content"])
        self.assertIn("Allowed citations: [1], [2], [3]", messages[1]["content"])

    @patch("generate_answer.generate_answer", return_value="Uncited fact.")
    def test_debug_keeps_raw_but_not_as_answer(self, mock):
        r = generate_validated_answer("Question?", HITS, debug=True)
        self.assertEqual(r["debug_raw_answer"], "Uncited fact.")
        self.assertEqual(r["answer"], UNCERTAIN)
        self.assertEqual(r["status"], "uncertain")
        self.assertNotIn("debug_raw_answer",
                         generate_validated_answer("Question?", HITS))

    @patch("generate_answer.generate_answer", return_value="Fact [9].")
    def test_integration_no_retry(self, mock):
        r = generate_validated_answer("Question?", HITS)
        self.assertEqual(r["status"], "uncertain")
        mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
