import json
import random
import re
import html
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/wikipedia-simple-1000.jsonl"
OUTPUT = ROOT / "data/processed/wikipedia-simple-clean.jsonl"
SAMPLE = ROOT / "reports/lab-2/cleaning-sample.txt"


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*?)?\s*/?>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    cleaned = []
    total = changed = removed = 0

    with SOURCE.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            doc = json.loads(line)
            total += 1
            original = doc["text"]
            text = clean_text(original)
            if len(text) < 100:
                removed += 1
                continue
            changed += int(text != original)
            cleaned.append({**doc, "text": text})

    with OUTPUT.open("w", encoding="utf-8", newline="\n") as file:
        for doc in cleaned:
            file.write(json.dumps(doc, ensure_ascii=False) + "\n")

    sample = random.Random(42).sample(cleaned, min(10, len(cleaned)))
    with SAMPLE.open("w", encoding="utf-8") as file:
        for i, doc in enumerate(sample, 1):
            file.write(f'{i}. {doc["title"]}\nID: {doc["id"]}\nURL: {doc["url"]}\nCharacters: {len(doc["text"])}\n{doc["text"]}\n\n')

    print(f"Documents before cleaning: {total}")
    print(f"Documents after cleaning: {len(cleaned)}")
    print(f"Removed (<100 characters): {removed}")
    print(f"Modified retained documents: {changed}")
    print(f"Manual review sample: {len(sample)}")
    print(f"Output: {OUTPUT}")
    print(f"Sample: {SAMPLE}")


if __name__ == "__main__":
    main()
