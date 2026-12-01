"""BM25 sparse retrieval over the lab 2 corpus."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/wikipedia-simple-chunks.jsonl"
DEFAULT_TOP_K = 3
K1 = 1.5
B = 0.75


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, path=CORPUS, k1=K1, b=B):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters.")
        raw = Path(path).read_bytes()
        self.corpus_sha256 = hashlib.sha256(raw).hexdigest()
        self.chunks = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines()
                       if line.strip()]
        ids = [row["chunk_id"] for row in self.chunks]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Empty corpus or duplicate chunk IDs.")
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = []
        for i, chunk in enumerate(self.chunks):
            tokens = tokenize(chunk["text"])
            self.lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self.postings[term].append((i, freq))
        self.avgdl = sum(self.lengths) / len(ids)
        if not self.avgdl:
            raise ValueError("Corpus contains no tokens.")
        self.idf = {
            term: math.log1p((len(ids) - len(entries) + 0.5) /
                             (len(entries) + 0.5))
            for term, entries in self.postings.items()
        }

    def search(self, query, top_k=DEFAULT_TOP_K):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            for i, freq in self.postings.get(term, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                scores[i] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], self.chunks[i]["chunk_id"]))
        return [
            {**self.chunks[i], "rank": rank, "score": scores[i], "method": "bm25"}
            for rank, i in enumerate(ranked[:top_k], 1)
        ]


@lru_cache(maxsize=1)
def get_bm25_retriever():
    return BM25Retriever()


def bm25_search(query, top_k=DEFAULT_TOP_K):
    return get_bm25_retriever().search(query, top_k)


def main():
    parser = argparse.ArgumentParser(description="SimpleWiki BM25 search")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()
    if args.top_k < 1 or not args.query.strip():
        parser.error("Provide a non-empty query and a positive --top-k.")
    retriever = get_bm25_retriever()
    start = perf_counter()
    hits = bm25_search(args.query, args.top_k)
    elapsed = (perf_counter() - start) * 1000
    print(f"Method: BM25 | Corpus: {len(retriever.chunks)}")
    print(f"k1: {K1} | b: {B} | Search time: {elapsed:.3f} ms")
    print(f"Query: {args.query}")
    for hit in hits:
        print(f"{hit['rank']}. {hit['title']} | {hit['chunk_id']} | "
              f"BM25: {hit['score']:.6f}")
        print(f"   {hit['url']}")
    if not hits:
        print("No matching terms.")


if __name__ == "__main__":
    main()
