"""Reusable dense retrieval for the SimpleWiki RAG system (lab 4)."""
import argparse
from functools import lru_cache
from time import perf_counter

from sentence_transformers import SentenceTransformer

from embed_corpus import ROOT, MODEL_NAME
from search import open_collection, search, print_results

DEFAULT_TOP_K = 3


class DenseRetriever:
    def __init__(self, device="cpu"):
        self.collection = open_collection()
        self.model = SentenceTransformer(
            MODEL_NAME, device=device, cache_folder=str(ROOT / "models")
        )

    def search(self, query, top_k=DEFAULT_TOP_K):
        # Reuse the validated encoder and cosine search from lab 3.
        hits, _ = search(self.collection, self.model, query, top_k)
        return [
            {**hit, "rank": rank, "score": hit["similarity"],
             "method": "dense"}
            for rank, hit in enumerate(hits, 1)
        ]


@lru_cache(maxsize=2)
def get_retriever(device="cpu"):
    return DenseRetriever(device)


def dense_search(query, top_k=DEFAULT_TOP_K, *, device="cpu"):
    """Return up to top_k ranked chunks without reloading the model per query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    return get_retriever(device).search(query, top_k)


def main():
    parser = argparse.ArgumentParser(description="SimpleWiki dense retrieval")
    parser.add_argument("query", help="Question in English")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full-text", action="store_true")
    args = parser.parse_args()
    if args.top_k < 1 or not args.query.strip():
        parser.error("Provide a non-empty query and a positive --top-k.")
    retriever = get_retriever(args.device)
    print(f"Method: Dense Search")
    print(f"Model: {MODEL_NAME}")
    print(f"Indexed chunks: {retriever.collection.count()}")
    print(f"Requested top-K: {args.top_k}")
    print(f"ef_search: {retriever.collection.configuration['hnsw']['ef_search']}")
    start = perf_counter()
    hits = dense_search(args.query, args.top_k, device=args.device)
    elapsed = (perf_counter() - start) * 1000
    print_results(args.query, hits, elapsed, args.full_text)


if __name__ == "__main__":
    main()
