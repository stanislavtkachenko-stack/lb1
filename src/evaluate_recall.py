import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer

from build_index import load_inputs
from embed_corpus import ROOT, MODEL_NAME, encode_texts
from search import EVAL_SET, open_collection

OUTPUT = ROOT / "reports/lab-3/recall-results.json"
EF_VALUES = (20, 50, 100, 200, 400)


def load_cases(ids):
    with EVAL_SET.open(encoding="utf-8-sig") as file:
        cases = [json.loads(line) for line in file if line.strip()]
    if not 15 <= len(cases) <= 25:
        raise ValueError("Expected 15-25 evaluation queries.")
    if len({c["query_id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate query IDs.")
    if any(not c["query"].strip() or c["relevant_chunk_id"] not in ids
           for c in cases):
        raise ValueError("Empty query or unknown relevant chunk.")
    return cases


def score(cases, rankings):
    details = []
    for case, ranking in zip(cases, rankings):
        expected = case["relevant_chunk_id"]
        rank = ranking.index(expected) + 1 if expected in ranking else None
        details.append({
            "query_id": case["query_id"],
            "query": case["query"],
            "expected_chunk_id": expected,
            "rank": rank,
            "hit_at_5": rank is not None and rank <= 5,
            "hit_at_10": rank is not None and rank <= 10,
            "retrieved_ids": ranking,
        })
    hits5 = sum(d["hit_at_5"] for d in details)
    hits10 = sum(d["hit_at_10"] for d in details)
    return {"hits_at_5": hits5, "hits_at_10": hits10,
            "recall_at_5": hits5 / len(cases),
            "recall_at_10": hits10 / len(cases),
            "queries": details}


def set_ef(collection, value):
    collection.modify(configuration={"hnsw": {"ef_search": value}})
    actual = collection.configuration["hnsw"]["ef_search"]
    if actual != value:
        raise RuntimeError(f"Requested ef_search={value}, got {actual}")


def evaluate(collection, cases, queries, repeats):
    timings = []
    rankings = []
    # Warm up the index before timed measurements.
    collection.query(query_embeddings=[queries[0].tolist()],
                     n_results=10, include=["distances"])
    for repeat in range(repeats):
        current = []
        for vector in queries:
            start = perf_counter()
            result = collection.query(query_embeddings=[vector.tolist()],
                                      n_results=10, include=["distances"])
            timings.append((perf_counter() - start) * 1000)
            current.append(result["ids"][0])
        if repeat == 0:
            rankings = current
        elif current != rankings:
            raise RuntimeError("Search rankings changed between repetitions.")
    return {**score(cases, rankings), "median_search_ms": median(timings)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate HNSW Recall@5/10.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--apply-best", action="store_true",
                        help="Persist best ef_search; otherwise restore original.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    _, ids, vectors, digest, _ = load_inputs()
    cases = load_cases(set(ids))
    collection = open_collection()
    if collection.count() != len(ids) or collection.metadata.get("corpus_sha256") != digest:
        raise ValueError("Index and corpus do not match.")
    original_ef = collection.configuration["hnsw"]["ef_search"]
    model = SentenceTransformer(MODEL_NAME, device=args.device,
                                cache_folder=str(ROOT / "models"))
    queries, _ = encode_texts(model, [c["query"] for c in cases])
    # Exact baseline: both corpus and query vectors are L2-normalized.
    exact_indices = np.argsort(-(queries @ vectors.T), axis=1, kind="stable")[:, :10]
    exact = score(cases, [[ids[i] for i in row] for row in exact_indices])
    print(f"Evaluation queries: {len(cases)}")
    print(f"Indexed chunks: {len(ids)}")
    print(f"Original ef_search: {original_ef}")
    print("ef_search | Recall@5 | Recall@10 | Median search (ms)")
    results = []
    selected = None
    try:
        for ef in EF_VALUES:
            set_ef(collection, ef)
            metrics = evaluate(collection, cases, queries, args.repeats)
            results.append({"ef_search": ef, **metrics})
            print(f"{ef:>9} | {metrics['recall_at_5']:>8.1%} | "
                  f"{metrics['recall_at_10']:>9.1%} | "
                  f"{metrics['median_search_ms']:.3f}", flush=True)

        # Prioritize both recalls; for equal quality prefer lower search effort.
        selected = max(results, key=lambda r: (
            r["recall_at_5"] + r["recall_at_10"], r["recall_at_5"],
            r["recall_at_10"], -r["ef_search"]))
        print(f"Exact cosine baseline: Recall@5={exact['recall_at_5']:.1%}, "
              f"Recall@10={exact['recall_at_10']:.1%}")
        print(f"Best ef_search: {selected['ef_search']}")
        print(f"Recall@5: {selected['hits_at_5']}/{len(cases)} "
              f"({selected['recall_at_5']:.1%})")
        print(f"Recall@10: {selected['hits_at_10']}/{len(cases)} "
              f"({selected['recall_at_10']:.1%})")
        print("\nPer-query results (best configuration):")
        for row in selected["queries"]:
            rank = row["rank"] if row["rank"] is not None else ">10"
            print(f"{row['query_id']} | {row['expected_chunk_id']} | rank={rank}")
    finally:
        target = selected["ef_search"] if args.apply_best and selected else original_ef
        set_ef(collection, target)
        print(f"Active ef_search: {target}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "model": MODEL_NAME,
        "corpus_sha256": digest,
        "query_count": len(cases),
        "corpus_count": len(ids),
        "repetitions": args.repeats,
        "timing_scope": "Chroma query only; excludes model loading and encoding",
        "original_ef_search": original_ef,
        "best_ef_search": selected["ef_search"],
        "active_ef_search": target,
        "selection_rule": "maximize sum of recalls; tie: Recall@5, Recall@10, smaller ef_search",
        "experiments": results,
        "exact_cosine": exact,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {OUTPUT}")


if __name__ == "__main__":
    main()
