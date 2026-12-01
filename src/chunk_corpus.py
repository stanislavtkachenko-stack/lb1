import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/wikipedia-simple-clean.jsonl"
OUTPUT = ROOT / "data/processed/wikipedia-simple-chunks.jsonl"

CHUNK_SIZE = 200
OVERLAP = 30
STEP = CHUNK_SIZE - OVERLAP


def chunk_document(doc):
    words = doc["text"].split()
    for index, start in enumerate(range(0, len(words), STEP), 1):
        end = min(start + CHUNK_SIZE, len(words))
        yield {
            "chunk_id": f'wiki-{doc["id"]}-{index:04d}',
            "doc_id": doc["id"],
            "chunk_index": index,
            "title": doc["title"],
            "url": doc["url"],
            "text": " ".join(words[start:end]),
            "word_start": start,
            "word_end": end,
            "word_count": end - start,
        }
        if end == len(words):
            break


def main():
    if not SOURCE.is_file():
        raise SystemExit("Run python src/clean_corpus.py first.")
    documents = 0
    lengths = []
    ids = set()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding="utf-8-sig") as source, OUTPUT.open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        for line in source:
            if not line.strip():
                continue
            doc = json.loads(line)
            documents += 1
            for chunk in chunk_document(doc):
                if chunk["chunk_id"] in ids:
                    raise ValueError(f'Duplicate chunk ID: {chunk["chunk_id"]}')
                ids.add(chunk["chunk_id"])
                lengths.append(chunk["word_count"])
                output.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Documents: {documents}")
    print(f"Chunks: {len(lengths)}")
    print(f"Chunk size: {CHUNK_SIZE} words")
    print(f"Overlap: {OVERLAP} words ({OVERLAP / CHUNK_SIZE:.0%})")
    print(f"Step: {STEP} words")
    if lengths:
        print(f"Average chunk size: {mean(lengths):.2f} words")
        print(f"Minimum chunk size: {min(lengths)} words")
        print(f"Maximum chunk size: {max(lengths)} words")
        print(f"Full-size chunks: {lengths.count(CHUNK_SIZE)}")
    print(f"Unique chunk IDs: {len(ids)}")
    print(f"Output size: {OUTPUT.stat().st_size} bytes")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
