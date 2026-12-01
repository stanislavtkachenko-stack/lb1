import hashlib
import json
from pathlib import Path
from time import perf_counter

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/wikipedia-simple-chunks.jsonl"
EMBEDDINGS = ROOT / "data/processed/embeddings.npz"
DB_PATH = ROOT / "chroma_data"
COLLECTION_NAME = "simplewiki_chunks"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 256
HNSW = {"space": "cosine", "ef_construction": 100,
        "ef_search": 100, "max_neighbors": 16}


def load_inputs():
    raw = CORPUS.read_bytes()
    chunks = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines()
              if line.strip()]
    ids = [row["chunk_id"] for row in chunks]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty corpus or duplicate chunk IDs.")
    digest = hashlib.sha256(raw).hexdigest()
    with np.load(EMBEDDINGS, allow_pickle=False) as archive:
        vectors = archive["embeddings"]
        saved_ids = archive["chunk_ids"].tolist()
        model = str(archive["model_name"].item())
        pooling = str(archive["pooling_strategy"].item())
        if digest != str(archive["corpus_sha256"].item()):
            raise ValueError("Corpus checksum differs. Run embed_corpus.py again.")
    if model != MODEL_NAME or pooling != "token_weighted_normalized_segment_mean":
        raise ValueError("Unexpected embedding model or pooling strategy.")
    if len(saved_ids) != len(set(saved_ids)) or set(saved_ids) != set(ids):
        raise ValueError("Corpus and embedding IDs do not match.")
    if vectors.shape != (len(ids), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding matrix.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized.")
    positions = {key: i for i, key in enumerate(saved_ids)}
    vectors = vectors[[positions[key] for key in ids]].astype(np.float32)
    return chunks, ids, vectors, digest, pooling


def chunk_metadata(chunk):
    return {key: value for key, value in chunk.items() if key != "text"}


def main():
    start = perf_counter()
    if not CORPUS.is_file() or not EMBEDDINGS.is_file():
        raise SystemExit("Run src/chunk_corpus.py and src/embed_corpus.py first.")
    chunks, ids, vectors, digest, pooling = load_inputs()
    metadata = {"corpus_sha256": digest, "embedding_model": MODEL_NAME,
                "pooling_strategy": pooling, "distance_metric": "cosine"}
    print(f"Chroma version: {chromadb.__version__}", flush=True)
    print(f"Corpus chunks: {len(ids)}", flush=True)
    print(f"Vector dimension: {vectors.shape[1]}", flush=True)
    client = chromadb.PersistentClient(path=str(DB_PATH))
    names = {item if isinstance(item, str) else item.name
             for item in client.list_collections()}
    if COLLECTION_NAME in names:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
        if collection.metadata != metadata:
            raise ValueError("Existing collection has different metadata. "
                             "Use a separate database directory or back up the old index.")
        if collection.count() > len(ids):
            raise ValueError("Existing collection contains extra records.")
    else:
        collection = client.create_collection(
            name=COLLECTION_NAME, embedding_function=None,
            metadata=metadata, configuration={"hnsw": HNSW}
        )
    for offset in range(0, len(ids), BATCH_SIZE):
        batch = chunks[offset:offset + BATCH_SIZE]
        collection.upsert(
            ids=ids[offset:offset + len(batch)],
            embeddings=vectors[offset:offset + len(batch)].tolist(),
            documents=[chunk["text"] for chunk in batch],
            metadatas=[chunk_metadata(chunk) for chunk in batch]
        )
        print(f"Indexed: {offset + len(batch)}/{len(ids)}", flush=True)

    # Reopen the persistent collection and check every record.
    collection = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(
        COLLECTION_NAME, embedding_function=None
    )
    if collection.count() != len(ids):
        raise ValueError("Collection count does not match the corpus.")
    checked = 0
    for offset in range(0, len(ids), BATCH_SIZE):
        batch = chunks[offset:offset + BATCH_SIZE]
        result = collection.get(ids=ids[offset:offset + len(batch)],
                                include=["documents", "metadatas", "embeddings"])
        by_id = {key: i for i, key in enumerate(result["ids"])}
        for j, chunk in enumerate(batch):
            key = chunk["chunk_id"]
            i = by_id[key]
            if result["documents"][i] != chunk["text"]:
                raise ValueError(f"Text mismatch: {key}")
            if result["metadatas"][i] != chunk_metadata(chunk):
                raise ValueError(f"Metadata mismatch: {key}")
            if not np.allclose(result["embeddings"][i], vectors[offset + j],
                               atol=1e-6, rtol=0):
                raise ValueError(f"Vector mismatch: {key}")
            checked += 1
    # Smoke test with an already indexed vector, not a retrieval evaluation.
    result = collection.query(query_embeddings=[vectors[0].tolist()],
                              n_results=1, include=["distances"])
    print("\nIndex: HNSW")
    print("Distance metric: cosine")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Indexed vectors: {collection.count()}")
    print(f"Verified records: {checked}")
    print(f"Self-query nearest ID: {result['ids'][0][0]}")
    print(f"Self-query distance: {result['distances'][0][0]:.8f}")
    print(f"Build and verification time: {perf_counter() - start:.2f} seconds")
    print(f"Database path: {DB_PATH}")


if __name__ == "__main__":
    main()
