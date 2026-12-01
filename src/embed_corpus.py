import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/wikipedia-simple-chunks.jsonl"
OUTPUT = ROOT / "data/processed/embeddings.npz"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False, truncation=False,
                                verbose=False))


def split_for_model(text, tokenizer, limit):
    count = token_count(tokenizer, text)
    if count <= limit:
        return [(text, max(1, count))]
    words = text.split()
    if len(words) > 1:
        middle = len(words) // 2
        return (split_for_model(" ".join(words[:middle]), tokenizer, limit)
                + split_for_model(" ".join(words[middle:]), tokenizer, limit))
    # Fallback for an unusually long single word.
    if len(text) <= 1:
        raise ValueError("Text cannot be split within the model token limit.")
    middle = len(text) // 2
    return (split_for_model(text[:middle], tokenizer, limit)
            + split_for_model(text[middle:], tokenizer, limit))


def encode_texts(model, texts, batch_size=32, show_progress=False):
    limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(pair=False)
    segments = []
    owners = []
    weights = []
    split_count = 0
    for i, text in enumerate(texts):
        parts = split_for_model(text, model.tokenizer, limit)
        split_count += len(parts) > 1
        for part, count in parts:
            segments.append(part)
            owners.append(i)
            weights.append(count)
    vectors = model.encode(segments, batch_size=batch_size,
                           convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=show_progress)
    result = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    np.add.at(result, owners, vectors * np.asarray(weights, dtype=np.float32)[:, None])
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if not np.isfinite(result).all() or np.any(norms == 0):
        raise ValueError("Invalid embedding values.")
    return result / norms, split_count


def main():
    parser = argparse.ArgumentParser(description="Build corpus embeddings.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not SOURCE.is_file():
        raise SystemExit("Run python src/chunk_corpus.py first.")
    raw = SOURCE.read_bytes()
    chunks = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines()
              if line.strip()]
    ids = [row["chunk_id"] for row in chunks]
    if not chunks or len(set(ids)) != len(ids):
        raise ValueError("Empty corpus or duplicate chunk IDs.")

    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Chunks: {len(chunks)}", flush=True)
    model = SentenceTransformer(MODEL_NAME, device=args.device,
                                cache_folder=str(ROOT / "models"))
    vectors, split_count = encode_texts(
        model, [row["text"] for row in chunks], args.batch_size, True
    )
    dimension = model.get_sentence_embedding_dimension()
    if vectors.shape != (len(ids), dimension):
        raise ValueError(f"Unexpected embedding shape: {vectors.shape}")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT, embeddings=vectors.astype(np.float32),
             chunk_ids=np.asarray(ids), model_name=MODEL_NAME,
             corpus_sha256=hashlib.sha256(raw).hexdigest(),
             max_seq_length=model.max_seq_length,
             pooling_strategy="token_weighted_normalized_segment_mean")
    print(f"Device: {model.device}")
    print(f"Model sequence limit: {model.max_seq_length}")
    print(f"Long chunks split before encoding: {split_count}")
    print(f"Embeddings: {len(vectors)}")
    print(f"Vector dimension: {dimension}")
    print(f"Matrix shape: {vectors.shape}")
    print(f"Data type: {vectors.dtype}")
    print(f"Unique chunk IDs: {len(set(ids))}")
    print(f"Output size: {OUTPUT.stat().st_size} bytes")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
