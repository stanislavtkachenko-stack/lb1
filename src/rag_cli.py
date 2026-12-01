"""SimpleWiki Assistant: end-to-end local RAG CLI."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

# Set before importing any model or retrieval libraries.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from generate_answer import generate_validated_answer, resolve_model_path, MODEL_NAME
from hybrid_search import hybrid_search

DEMO_QUERIES = (
    "What is computer software?",
    "What is HTML used for?",
    "How many bits are usually in a byte?",
    "What is a microprocessor?",
    "What will be the exact price of Bitcoin on January 1, 2050?",
)


def ask(query, *, top_k=3, candidate_k=20, rrf_k=60, model_path=None,
        device="cpu", embedding_device="cpu", dtype="auto", max_new_tokens=128, debug=False):
    """Retrieve context, generate once, validate citations, return JSON-ready data."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")
    if top_k not in (3, 4, 5) or candidate_k < top_k or rrf_k < 1:
        raise ValueError("Invalid retrieval parameters.")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    query = query.strip()
    start = perf_counter()
    hits = hybrid_search(query, top_k=top_k, candidate_k=candidate_k,
                         k=rrf_k, device=embedding_device)
    retrieval_ms = (perf_counter() - start) * 1000
    start_generation = perf_counter()
    result = generate_validated_answer(
        query, hits, model_path=model_path, device=device,
        dtype=dtype, max_new_tokens=max_new_tokens, debug=debug)
    generation_ms = (perf_counter() - start_generation) * 1000
    return {
        "query": query,
        "model": MODEL_NAME,
        "retrieval": {"method": "hybrid_rrf", "top_k": top_k,
                      "candidate_k": candidate_k, "rrf_k": rrf_k},
        **result,
        "retrieved_chunks": [
            {"number": number, **hit} for number, hit in enumerate(hits, 1)
        ],
        "timing_ms": {"retrieval_including_initialization": retrieval_ms,
                      "generation_and_validation_including_initialization": generation_ms},
    }


def print_result(result):
    print(f"\nЗапит: {result['query']}")
    if "debug_raw_answer" in result:
        print(f"\nDEBUG (неперевірена відповідь моделі):\n{result['debug_raw_answer']!r}")
    print(f"\nВідповідь:\n{result['answer']}")
    print(f"\nСтатус: {result['status']}")
    print(f"Перевірка цитат: {'OK' if result['citation_valid'] else 'FAIL'}")
    print("\nЦитовані джерела:")
    if not result["citations"]:
        print("Немає.")
    for source in result["citations"]:
        print(f"[{source['number']}] {source['title']} | {source['chunk_id']}")
        print(f"    {source['url']}")
    for error in result["errors"]:
        print(f"Помилка цитування: {error}")
    print(f"\nЗнайдено чанків: {len(result['retrieved_chunks'])}")
    for chunk in result["retrieved_chunks"]:
        print(f"  [{chunk['number']}] {chunk['chunk_id']} | "
              f"RRF: {chunk['rrf_score']:.8f}")
    for key, elapsed in result["timing_ms"].items():
        label = ("Пошук" if key.startswith("retrieval") else "Генерація та перевірка")
        print(f"{label}: {elapsed / 1000:.3f} с (з ініціалізацією, якщо потрібна)")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SimpleWiki Assistant — локальна RAG-система")
    parser.add_argument("query", nargs="?", help="Запитання англійською мовою")
    parser.add_argument("--demo", action="store_true", help="П'ять демонстраційних запитів")
    parser.add_argument("--model-path", help="Каталог локальної моделі Qwen")
    parser.add_argument("--top-k", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"),
                        default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--debug", action="store_true", help="Показати неперевірений вихід моделі")
    parser.add_argument("--output", type=Path, help="Зберегти результат у JSON")
    args = parser.parse_args(argv)
    if args.demo and args.query is not None:
        parser.error("Вкажіть один запит або --demo.")
    if args.query is not None and not args.query.strip():
        parser.error("Запит не може бути порожнім.")
    if args.candidate_k < args.top_k or args.rrf_k < 1 or args.max_new_tokens < 1:
        parser.error("Некоректні параметри пошуку або генерації.")
    path = resolve_model_path(args.model_path)
    kwargs = dict(top_k=args.top_k, candidate_k=args.candidate_k, rrf_k=args.rrf_k,
                  model_path=path,
                  device=args.device, embedding_device=args.embedding_device,
                  dtype=args.dtype, max_new_tokens=args.max_new_tokens, debug=args.debug)
    print("SimpleWiki Assistant | Qwen2.5-3B-Instruct | OFFLINE")
    print(f"Модель: {path} | Пристрій: {args.device} | Точність: {args.dtype}")
    print("Перший запит включає завантаження моделей.", flush=True)
    results = []

    def process(query):
        print(f"\nОбробка запиту: {query}", flush=True)
        result = ask(query, **kwargs)
        results.append(result)
        print_result(result)
        if args.output:
            save_json(args.output, result if args.query is not None else results)
            print(f"Результати збережено: {args.output}")

    if args.query is not None:
        process(args.query)
    elif args.demo:
        for query in DEMO_QUERIES:
            process(query)
        print("\nПідсумок демонстрації:")
        for result in results:
            print(f"{result['status']}: {result['query']}")
    else:
        print("Вводьте запитання англійською. /exit — завершення.")
        while True:
            try:
                query = input("\nЗапитання: ").strip()
                if query.lower() == "/exit":
                    break
                if query:
                    process(query)
            except (EOFError, KeyboardInterrupt):
                print("\nРоботу завершено.")
                break
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        sys.exit(1)
