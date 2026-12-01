"""Compare dense and sparse retrieval on five fixed lab 3 queries."""
import argparse
import json
from statistics import median
from time import perf_counter

from bm25_search import B, K1, bm25_search, get_bm25_retriever
from dense_search import dense_search, get_retriever
from embed_corpus import ROOT
from search import DEMO_IDS, EVAL_SET

OUTPUT = ROOT / "reports/lab-4/search-comparison.json"
TOP_K = 5


def measure(fn, repeats):
    times = []
    hits = []
    for _ in range(repeats):
        start = perf_counter()
        hits = fn()
        times.append((perf_counter() - start) * 1000)
    return hits, median(times)


def summarize(hits, expected, elapsed):
    rank = next((h["rank"] for h in hits if h["chunk_id"] == expected), None)
    return {"expected_rank": rank, "hit_at_5": rank is not None,
            "median_ms": elapsed,
            "hits": [{k: h[k] for k in ("rank", "chunk_id", "title", "score", "url")}
                     for h in hits]}


def main():
    parser = argparse.ArgumentParser(description="Compare Dense Search and BM25")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    dense = get_retriever(args.device)
    sparse = get_bm25_retriever()
    if (dense.collection.count() != len(sparse.chunks)
            or dense.collection.metadata.get("corpus_sha256") != sparse.corpus_sha256):
        raise ValueError("Dense and sparse indexes use different corpora.")
    cases = {c["query_id"]: c for c in
             (json.loads(line) for line in EVAL_SET.read_text(encoding="utf-8-sig").splitlines()
              if line.strip())}
    # Initialize both search paths before timing.
    dense_search(cases[DEMO_IDS[0]]["query"], TOP_K, device=args.device)
    bm25_search(cases[DEMO_IDS[0]]["query"], TOP_K)
    rows = []
    for query_id in DEMO_IDS:
        case = cases[query_id]
        query, expected = case["query"], case["relevant_chunk_id"]
        dh, dt = measure(lambda: dense_search(query, TOP_K, device=args.device), args.repeats)
        sh, st = measure(lambda: bm25_search(query, TOP_K), args.repeats)
        d, s = summarize(dh, expected, dt), summarize(sh, expected, st)
        rows.append({"query_id": query_id, "query": query, "expected_chunk_id": expected,
                     "dense": d, "bm25": s,
                     "overlap_at_5": len({h["chunk_id"] for h in dh} &
                                         {h["chunk_id"] for h in sh})})
        print(f"\n{query_id}: {query}\nExpected: {expected}")
        for method, result in (("Dense", d), ("BM25", s)):
            print(f"{method} | expected rank: {result['expected_rank'] or '>5'} | "
                  f"{result['median_ms']:.3f} ms")
            for hit in result["hits"]:
                print(f"  {hit['rank']}. {hit['chunk_id']} | {hit['title']} | {hit['score']:.6f}")
    summary = {}
    print("\nSummary")
    for method in ("dense", "bm25"):
        found = sum(row[method]["hit_at_5"] for row in rows)
        summary[method] = {"hits_at_5": found, "recall_at_5": found / len(rows),
                           "median_of_query_medians_ms": median(row[method]["median_ms"] for row in rows)}
        print(f"{method}: Recall@5 = {found}/{len(rows)} ({found / len(rows):.1%})")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "corpus_count": len(sparse.chunks), "corpus_sha256": sparse.corpus_sha256,
        "top_k": TOP_K, "repeats": args.repeats, "bm25": {"k1": K1, "b": B},
        "ef_search": dense.collection.configuration["hnsw"]["ef_search"],
        "timing_scope": "retrieval including query encoding/tokenization; excludes initialization",
        "summary": summary, "queries": rows
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {OUTPUT}")


if __name__ == "__main__":
    main()
