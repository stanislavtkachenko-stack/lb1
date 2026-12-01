"""ЛР 2, завдання 1: отримання тематичної підмножини без очищення тексту.

Залежності: лише стандартна бібліотека Python 3.10+.
Запуск: python src/download_corpus.py --cache-dir PATH
"""

import argparse
import hashlib
import json
import re
import urllib.request
import urllib.parse
import urllib.error
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

DATASET = "wikimedia/wikipedia"
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
CONFIG = "20231101.simple"
FILENAME = f"{CONFIG}/train-00000-of-00001.parquet"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILENAME}"
SOURCE_SHA256 = "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0"
TOPICS = (
    r"\b(computer|computing|software|hardware|algorithm|programming|database|"
    r"internet|network|artificial intelligence|machine learning|technology|"
    r"engineering|mathematics|mathematical|physics|physical|chemistry|chemical|"
    r"biology|biological|astronomy|astronomical|geology|geological|science|"
    r"scientific|organism|species|bacterium|bacteria|molecule|atom|energy|"
    r"electricity|electronic|planet|star|mineral|protein|cell|enzyme)\b"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_page(offset, cache):
    params = urllib.parse.urlencode({"dataset": DATASET, "config": CONFIG,
                                    "split": "train", "offset": offset, "length": 100})
    url = "https://datasets-server.huggingface.co/rows?" + params
    cached = cache / f"rows-{REVISION}-{offset}.json"
    if cached.exists():
        page = json.loads(cached.read_text(encoding="utf-8"))
        if page["revision"] != REVISION:
            raise RuntimeError("Версія кешу не відповідає джерелу")
        return page["data"]
    for attempt in range(6):
        try:
            time.sleep(2)
            with urllib.request.urlopen(url, timeout=40) as response:
                revision = response.headers.get("x-revision")
                data = json.load(response)
            if revision != REVISION:
                raise RuntimeError(f"API повернув іншу версію джерела: {revision}")
            if data.get("partial"):
                raise RuntimeError("API повернув неповний результат")
            cached.write_text(json.dumps({"revision": revision, "data": data}, ensure_ascii=False), encoding="utf-8")
            return data
        except (OSError, ValueError) as error:
            if attempt == 5:
                raise
            delay = 60 if isinstance(error, urllib.error.HTTPError) and error.code == 429 else 2 ** attempt
            print(f"Повтор запиту offset={offset} через {delay} с: {error}", flush=True)
            time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    if not 500 <= args.limit <= 10000:
        parser.error("Кількість документів має бути від 500 до 10000")

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data/raw"
    report_dir = root / "reports/lab-2"
    for folder in (args.cache_dir, raw_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(TOPICS, re.IGNORECASE)
    rows = []
    seen = set()
    scanned = 0
    total = get_page(0, args.cache_dir)["num_rows_total"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        for offset in range(0, total, 400):
            pages = executor.map(lambda start: get_page(start, args.cache_dir), range(offset, min(offset + 400, total), 100))
            for page in pages:
                for item in page["rows"]:
                    if item.get("truncated_cells"):
                        raise RuntimeError("API обрізав текст документа")
                    row = item["row"]
                    scanned += 1
                    if not all(isinstance(row.get(key), str) for key in ("id", "url", "title", "text")):
                        raise ValueError("Неочікувана схема джерела")
                    if row["id"] not in seen and pattern.search(row["title"] + " " + row["text"][:500]):
                        rows.append(row)
                        seen.add(row["id"])
                    if len(rows) == args.limit:
                        break
                if len(rows) == args.limit:
                    break
            print(f"Переглянуто {scanned}; відібрано {len(rows)}", flush=True)
            if len(rows) == args.limit:
                break
    if len(rows) != args.limit:
        raise RuntimeError(f"Знайдено лише {len(rows)} документів; потрібно {args.limit}")

    output = raw_dir / "wikipedia-simple-1000.jsonl"
    if args.limit != 1000:
        output = raw_dir / f"wikipedia-simple-{args.limit}.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": DATASET,
        "configuration": CONFIG,
        "split": "train",
        "revision": REVISION,
        "source_url": SOURCE_URL,
        "upstream_parquet_sha256_from_hub_metadata": SOURCE_SHA256,
        "download_method": "Hugging Face Dataset Viewer rows API; x-revision checked on every response",
        "api_url": "https://datasets-server.huggingface.co/rows",
        "source_documents": total,
        "download_verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "licenses_as_listed_by_dataset": ["CC-BY-SA-3.0", "GFDL"],
        "selection": "First matching unique IDs in source order; regex on title and first 500 text characters",
        "selection_regex": TOPICS,
        "source_rows_scanned": scanned,
        "selected_documents": len(rows),
        "output": output.relative_to(root).as_posix(),
        "output_bytes": output.stat().st_size,
        "output_sha256": sha256(output),
        "cleaning_applied": False,
        "chunking_applied": False,
    }
    (report_dir / "source-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
