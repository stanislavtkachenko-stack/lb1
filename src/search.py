import argparse
import json
from time import perf_counter

import chromadb
from sentence_transformers import SentenceTransformer

from build_index import DB_PATH, COLLECTION_NAME
from embed_corpus import ROOT, MODEL_NAME, encode_texts

EVAL_SET = ROOT / "tests/eval-set.jsonl"
TOP_K = 5
DEMO_IDS = ("q04", "q08", "q11", "q14", "q20")


def open_collection():
    if not (DB_PATH / "chroma.sqlite3").is_file():
        raise SystemExit("Run python src/build_index.py first.")
    client = chromadb.PersistentClient(
        path=str(DB_PATH), settings=chromadb.config.Settings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
    metadata = collection.metadata or {}
    if (metadata.get("embedding_model") != MODEL_NAME
            or metadata.get("distance_metric") != "cosine"
            or metadata.get("pooling_strategy") !=
            "token_weighted_normalized_segment_mean"):
        raise ValueError("Index configuration does not match the query encoder.")
    if collection.count() == 0:
        raise ValueError("The collection is empty.")
    return collection


def search(collection, model, query, top_k=TOP_K):
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    start = perf_counter()
    vectors, _ = encode_texts(model, [query])
    result = collection.query(
        query_embeddings=vectors.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    hits = []
    for chunk_id, document, metadata, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0]):
        distance = float(distance)
        similarity = max(-1.0, min(1.0, 1.0 - distance))
        hits.append({
            "chunk_id": chunk_id,
            "title": metadata["title"],
            "url": metadata["url"],
            "text": document,
            "similarity": similarity,
            "distance": distance,
        })
    return hits, (perf_counter() - start) * 1000


def print_results(query, hits, elapsed, full_text=False):
    print(f"\nQuery: {query}")
    print(f"Results: {len(hits)} | Search time: {elapsed:.2f} ms")
    for rank, hit in enumerate(hits, 1):
        print(f"\n{rank}. {hit['title']} | {hit['chunk_id']}")
        print(f"   Similarity: {hit['similarity']:.6f}")
        print(f"   Cosine distance: {hit['distance']:.6f}")
        print(f"   URL: {hit['url']}")
        text = hit["text"]
        if not full_text and len(text) > 180:
            text = text[:180].rsplit(" ", 1)[0] + "..."
        print(f"   Text: {text}")


def run_demo(collection, model, full_text=False):
    with EVAL_SET.open(encoding="utf-8") as file:
        cases = {case["query_id"]: case for case in
                 (json.loads(line) for line in file if line.strip())}
    print("\nDemo: five queries from the evaluation set")
    summary = []
    for query_id in DEMO_IDS:
        case = cases[query_id]
        hits, elapsed = search(collection, model, case["query"])
        print_results(case["query"], hits, elapsed, full_text)
        expected = case["relevant_chunk_id"]
        rank = next((i for i, hit in enumerate(hits, 1)
                     if hit["chunk_id"] == expected), None)
        print(f"Expected chunk: {expected}")
        print(f"Expected rank: {rank if rank is not None else 'Not in top-5'}")
        summary.append((query_id, expected, rank))
    print("\nDemo summary")
    for query_id, expected, rank in summary:
        print(f"{query_id}: {expected} | rank: "
              f"{rank if rank is not None else 'Not in top-5'}")
    found = sum(rank is not None for _, _, rank in summary)
    print(f"Expected chunks found in top-5: {found}/{len(summary)}")


def main():
    parser = argparse.ArgumentParser(description="SimpleWiki semantic search")
    parser.add_argument("query", nargs="?", help="Question in English")
    parser.add_argument("--demo", action="store_true", help="Run five test queries")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full-text", action="store_true")
    args = parser.parse_args()
    if args.demo and args.query is not None:
        parser.error("Use a query or --demo, not both.")
    if args.query is not None and not args.query.strip():
        parser.error("Query cannot be empty.")
    collection = open_collection()
    model = SentenceTransformer(MODEL_NAME, device=args.device,
                                cache_folder=str(ROOT / "models"), local_files_only=True)
    print(f"Model: {MODEL_NAME}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Indexed chunks: {collection.count()}")
    if args.demo:
        run_demo(collection, model, args.full_text)
    elif args.query is not None:
        hits, elapsed = search(collection, model, args.query)
        print_results(args.query, hits, elapsed, args.full_text)
    else:
        print("Enter an English question. Type /exit to quit.")
        while True:
            try:
                query = input("\nQuery: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query.lower() == "/exit":
                break
            if query:
                hits, elapsed = search(collection, model, query)
                print_results(query, hits, elapsed, args.full_text)


if __name__ == "__main__":
    main()
