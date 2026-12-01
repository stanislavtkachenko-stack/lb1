"""Lab 5: offline gold, behavioral and metamorphic evaluation of the existing RAG."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from rag_cli import ask, save_json, resolve_model_path
from validate_citations import REFUSAL

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "tests/gold-set.jsonl"
CORPUS = ROOT / "data/processed/wikipedia-simple-chunks.jsonl"
OUTPUT = ROOT / "reports/lab-5/evaluation-results.json"

PAIRS = (
    ("byte", "q20", "How many bits normally make up one byte?"),
    ("html", "q11", "What purpose does the HyperText Markup Language serve?"),
    ("ram", "q22", "What happens to information stored in RAM after power is removed?"),
)
DIRECTION = ("What does downloading mean?", "What does uploading mean?")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def load_gold(path=GOLD, corpus=CORPUS):
    rows = read_jsonl(path)
    chunks = read_jsonl(corpus)
    valid = {x["chunk_id"] for x in chunks}
    counts = Counter(x["type"] for x in rows)
    if not (30 <= len(rows) <= 40 and 5 <= counts["complex"] <= 7
            and 3 <= counts["negative"] <= 5):
        raise ValueError("Invalid gold set size or type distribution.")
    if set(counts) - {"simple", "complex", "negative"}:
        raise ValueError("Unknown gold question type.")
    if (len({x["query_id"] for x in rows}) != len(rows)
            or len({x["query"] for x in rows}) != len(rows)):
        raise ValueError("Duplicate gold question or ID.")
    for row in rows:
        ids = row["relevant_chunk_ids"]
        required = 0 if row["type"] == "negative" else 2 if row["type"] == "complex" else 1
        if len(set(ids)) != len(ids) or len(ids) < required or not set(ids) <= valid:
            raise ValueError(f"Bad evidence labels: {row['query_id']}")
        if not row["query"].strip() or not row["expected_answer"].strip():
            raise ValueError(f"Empty question or answer: {row['query_id']}")
        if row["type"] == "negative":
            if ids or row["expected_status"] != "refused" or row["expected_answer"] != REFUSAL:
                raise ValueError(f"Bad negative case: {row['query_id']}")
        elif row["expected_status"] != "answered":
            raise ValueError(f"Bad positive case: {row['query_id']}")
    return rows, counts, len(chunks)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def retrieved_ids(result, k=5):
    return {x["chunk_id"] for x in result["retrieved_chunks"][:k]}


def cited_ids(result):
    return {x["chunk_id"] for x in result["citations"]}


def recall_at_k(result, expected, k=5):
    expected = set(expected)
    if not expected:
        return None
    return len(retrieved_ids(result, k) & expected) / len(expected)


def has_valid_answer(result):
    return (result["status"] == "answered" and result["citation_valid"]
            and bool(result["citations"]))


def is_correct_refusal(result):
    return (result["status"] == "refused" and result["answer"] == REFUSAL
            and not result["citations"])


def evaluate_gold(rows, run):
    details = []
    for case in rows:
        result = run(case["query"])
        expected = case["relevant_chunk_ids"]
        details.append({
            **case,
            "recall_at_5": recall_at_k(result, expected),
            "recall_at_3": recall_at_k(result, expected, 3),
            "valid_cited_answer": has_valid_answer(result),
            "correct_refusal": is_correct_refusal(result) if not expected else None,
            "status": result["status"],
            "answer": result["answer"],
            "retrieved_ids": [x["chunk_id"] for x in result["retrieved_chunks"]],
            "cited_ids": sorted(cited_ids(result)),
        })
    positive = [x for x in details if x["type"] != "negative"]
    negative = [x for x in details if x["type"] == "negative"]
    answered = [x for x in details if x["status"] == "answered"]
    original = [x for x in details if x["query_id"] in {f"q{i:02d}" for i in range(1, 16)}]
    return {
        "summary": {
            "total": len(details), "positive": len(positive), "negative": len(negative),
            "macro_recall_at_5": mean(x["recall_at_5"] for x in positive),
            "macro_recall_at_3": mean(x["recall_at_3"] for x in positive),
            "hit_rate_at_5": mean(x["recall_at_5"] > 0 for x in positive),
            "all_evidence_at_5": mean(x["recall_at_5"] == 1 for x in positive),
            "complex_macro_recall_at_5": mean(x["recall_at_5"] for x in positive
                                              if x["type"] == "complex"),
            "valid_cited_answers_all_queries": mean(x["valid_cited_answer"] for x in details),
            "valid_cited_answers_positive_queries": mean(x["valid_cited_answer"] for x in positive),
            "valid_citations_among_answered": mean(x["valid_cited_answer"] for x in answered),
            "correct_negative_refusal_rate": mean(x["correct_refusal"] for x in negative),
            "correct_negative_refusals": sum(x["correct_refusal"] for x in negative),
            "status_counts": dict(Counter(x["status"] for x in details)),
            "positive_status_counts": dict(Counter(x["status"] for x in positive)),
            "lab1_first15_hit_at_3": sum(x["recall_at_3"] > 0 for x in original),
            "lab1_first15_total": len(original),
        },
        "cases": details,
    }


# Transparent, predeclared fact checks, not a general semantic correctness judge.
def fact(result, *patterns):
    return has_valid_answer(result) and all(re.search(p, result["answer"], re.I)
                                            for p in patterns)


def byte_fact(result):
    return fact(result, r"\b(?:8|eight)\s*bits?\b")


def ram_fact(result):
    return fact(result, r"\b(?:lost|cleared|erased|deleted|disappear\w*|volatile|"
                r"loses?|cannot retain|not retained|does not retain)\b")


def html_fact(result):
    return fact(result, r"\b(?:web\s*pages?|websites?)\b",
                r"\b(?:creat\w*|structur\w*|markup|display\w*|describ\w*)\b")


def evaluate_behavior(by_id, run):
    byte = run(by_id["q20"]["query"])
    ram = run(by_id["q22"]["query"])
    html = run(by_id["q11"]["query"])
    byte_alt = run(PAIRS[0][2])
    html_alt = run(PAIRS[1][2])
    download, upload = map(run, DIRECTION)
    checks = [
        ("B1", "Minimum Functionality", "A byte has eight bits",
         [byte], byte_fact(byte)),
        ("B2", "Minimum Functionality", "RAM loses data without power",
         [ram], ram_fact(ram)),
        ("B3", "Invariance", "Both byte paraphrases preserve the eight-bit fact",
         [byte, byte_alt], byte_fact(byte) and byte_fact(byte_alt)),
        ("B4", "Invariance", "Both HTML paraphrases describe web-page creation/structure",
         [html, html_alt], html_fact(html) and html_fact(html_alt)),
        ("B5", "Directional Expectation", "Downloading receives; uploading sends",
         [download, upload],
         fact(download, r"\b(?:receiv\w*|get\w*|retriev\w*|transfer\w*.*\bfrom)\b")
         and fact(upload, r"\b(?:send\w*|transmit\w*|transfer\w*.*\bto)\b")),
    ]
    cases = [{"id": key, "type": kind, "criterion": description, "passed": bool(passed),
              "queries": [r["query"] for r in results],
              "answers": [r["answer"] for r in results],
              "statuses": [r["status"] for r in results]}
             for key, kind, description, results, passed in checks]
    return {"passed": sum(x["passed"] for x in cases), "total": len(cases), "cases": cases}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else None


def evaluate_metamorphic(by_id, run):
    cases = []
    for name, key, paraphrase in PAIRS:
        original = by_id[key]
        a, b = run(original["query"]), run(paraphrase)
        ra, rb = (recall_at_k(r, original["relevant_chunk_ids"]) for r in (a, b))
        ca, cb = cited_ids(a), cited_ids(b)
        overlap = jaccard(ca, cb)
        cases.append({
            "id": name, "queries": [a["query"], b["query"]],
            "expected_chunk_ids": original["relevant_chunk_ids"],
            "recall_at_5": [ra, rb], "recall_invariant": ra == rb,
            "successful_recall_invariance": ra == rb and ra > 0,
            "absolute_recall_change": abs(ra - rb),
            "retrieved_ids": [sorted(retrieved_ids(a)), sorted(retrieved_ids(b))],
            "cited_ids": [sorted(ca), sorted(cb)],
            "citation_intersection": sorted(ca & cb),
            "citation_jaccard": overlap,
            "citation_invariant": has_valid_answer(a) and has_valid_answer(b)
                                  and overlap is not None and overlap >= 0.5,
            "statuses": [a["status"], b["status"]],
        })
    return {
        "total": len(cases),
        "recall_invariance_rate": mean(x["recall_invariant"] for x in cases),
        "successful_recall_invariance_rate": mean(x["successful_recall_invariance"] for x in cases),
        "mean_absolute_recall_change": mean(x["absolute_recall_change"] for x in cases),
        "mean_citation_jaccard_nonempty_union": mean(x["citation_jaccard"] for x in cases
                                                   if x["citation_jaccard"] is not None),
        "citation_invariance_rate": mean(x["citation_invariant"] for x in cases),
        "cases": cases,
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Lab 5: offline RAG evaluation")
    parser.add_argument("--mode", choices=("gold", "behavior", "metamorphic", "all"), default="all")
    parser.add_argument("--model-path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", help="Reuse completed results from the same configuration")
    parser.add_argument("--check-gold", action="store_true", help="Validate labels without loading models")
    args = parser.parse_args()
    rows, counts, n_chunks = load_gold()
    print(f"Gold set: {len(rows)} | {dict(counts)} | corpus: {n_chunks} chunks", flush=True)
    if args.check_gold:
        return
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    path = resolve_model_path(args.model_path)
    settings = dict(top_k=5, candidate_k=20, rrf_k=60, model_path=path,
                    device=args.device, embedding_device=args.embedding_device,
                    dtype=args.dtype, max_new_tokens=args.max_new_tokens, debug=True)
    source_files = ("rag_cli.py", "generate_answer.py", "validate_citations.py",
                    "hybrid_search.py", "dense_search.py", "bm25_search.py", "search.py",
                    "embed_corpus.py", "evaluate_rag.py")
    metadata = {"settings": settings, "gold_sha256": digest(GOLD),
                "corpus_sha256": digest(CORPUS),
                "code_sha256": {name: digest(ROOT / "src" / name) for name in source_files},
                "model_config_sha256": digest(Path(path) / "config.json")}
    if args.output.exists():
        if not args.resume:
            parser.error("Output exists. Use --resume or choose a new --output.")
        state = json.loads(args.output.read_text(encoding="utf-8"))
        if state.get("metadata") != metadata:
            parser.error("Saved results use different data/code/settings. Use a new --output.")
    else:
        state = {"metadata": metadata, "results": {}, "evaluations": {}}
    cache = state["results"]

    def run(query):
        if query not in cache:
            print(f"[{len(cache)+1}] {query}", flush=True)
            result = ask(query, **settings)
            cache[query] = result
            save_json(args.output, state)
            print(f"  {result['status']} | {result['answer']}", flush=True)
        return cache[query]

    by_id = {row["query_id"]: row for row in rows}
    jobs = {"gold": lambda: evaluate_gold(rows, run),
            "behavior": lambda: evaluate_behavior(by_id, run),
            "metamorphic": lambda: evaluate_metamorphic(by_id, run)}
    selected = list(jobs) if args.mode == "all" else [args.mode]
    for name in selected:
        result = jobs[name]()
        state["evaluations"][name] = result
        save_json(args.output, state)
        summary = {k: v for k, v in result.items() if k != "cases"}
        print(f"\n{name.upper()}:\n{json.dumps(summary, ensure_ascii=False, indent=2)}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
