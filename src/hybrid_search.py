"""Hybrid dense + BM25 retrieval via Reciprocal Rank Fusion."""
import argparse
from functools import lru_cache
from time import perf_counter

RRF_K = 60
CANDIDATE_K = 20
DEFAULT_TOP_K = 3


def positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=DEFAULT_TOP_K, k=RRF_K):
    """Combine ordered lists using one contribution per chunk per method."""
    positive_integer(top_k, "top_k")
    positive_integer(k, "k")
    merged = {}
    for method, hits in (("dense", dense_hits), ("bm25", bm25_hits)):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            chunk_id = hit["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            if chunk_id not in merged:
                merged[chunk_id] = {
                    "chunk_id": chunk_id,
                    "title": hit["title"],
                    "url": hit["url"],
                    "text": hit["text"],
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                    "method": "hybrid",
                }
            row = merged[chunk_id]
            row[f"{method}_rank"] = rank
            row[f"{method}_score"] = float(hit["score"])
            row["rrf_score"] += 1.0 / (k + rank)

    ranked = sorted(merged.values(),
                    key=lambda row: (-row["rrf_score"], row["chunk_id"]))
    return [{**row, "rank": rank, "score": row["rrf_score"]}
            for rank, row in enumerate(ranked[:top_k], 1)]


@lru_cache(maxsize=2)
def get_retrievers(device="cpu"):
    from dense_search import get_retriever
    from bm25_search import get_bm25_retriever
    dense = get_retriever(device)
    sparse = get_bm25_retriever()
    if (dense.collection.count() != len(sparse.chunks)
            or dense.collection.metadata.get("corpus_sha256") != sparse.corpus_sha256):
        raise ValueError("Dense and BM25 indexes refer to different corpora.")
    return dense, sparse


def hybrid_search(query, top_k=DEFAULT_TOP_K, *, candidate_k=CANDIDATE_K,
                  k=RRF_K, device="cpu"):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")
    positive_integer(top_k, "top_k")
    positive_integer(candidate_k, "candidate_k")
    positive_integer(k, "k")
    if candidate_k < top_k:
        raise ValueError("candidate_k must be at least top_k.")
    dense, sparse = get_retrievers(device)
    dense_hits = dense.search(query, candidate_k)
    bm25_hits = sparse.search(query, candidate_k)
    return reciprocal_rank_fusion(dense_hits, bm25_hits, top_k, k)


def main():
    parser = argparse.ArgumentParser(description="SimpleWiki hybrid RRF search")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--rrf-k", type=int, default=RRF_K)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full-text", action="store_true")
    args = parser.parse_args()
    if (not args.query.strip() or args.top_k < 1
            or args.candidate_k < args.top_k or args.rrf_k < 1):
        parser.error("Provide a query and positive parameters; candidate-k >= top-k.")
    dense, sparse = get_retrievers(args.device)
    print("Method: Hybrid Search (Dense + BM25 + RRF)")
    print(f"Corpus: {len(sparse.chunks)} | RRF k: {args.rrf_k}")
    print(f"Candidates per method: {args.candidate_k} | Top-K: {args.top_k}")
    print(f"ef_search: {dense.collection.configuration['hnsw']['ef_search']}")
    start = perf_counter()
    hits = hybrid_search(args.query, args.top_k, candidate_k=args.candidate_k,
                         k=args.rrf_k, device=args.device)
    print(f"Query: {args.query}")
    print(f"Results: {len(hits)} | Search time: {(perf_counter()-start)*1000:.3f} ms")
    for hit in hits:
        print(f"\n{hit['rank']}. {hit['title']} | {hit['chunk_id']}")
        print(f"   RRF score: {hit['rrf_score']:.8f}")
        print(f"   Dense rank: {hit['dense_rank']} | BM25 rank: {hit['bm25_rank']}")
        print(f"   Dense score: {hit['dense_score']} | BM25 score: {hit['bm25_score']}")
        print(f"   URL: {hit['url']}")
        value = hit["text"]
        if not args.full_text and len(value) > 180:
            value = value[:180].rsplit(" ", 1)[0] + "..."
        print(f"   Text: {value}")


if __name__ == "__main__":
    main()
