# SimpleWiki Assistant

Локальна навчальна RAG-система для студентів, які вивчають основи інформатики. Запити та відповіді англійською, CLI українською. Корпус — Simple English Wikipedia (3473 чанки).

## Встановлення

Python 3.10+ із сумісними версіями бібліотек. Виконуйте команди з кореня проєкту.

```powershell
python -m pip install -r requirements-rag.txt
```

Потрібні підготовлений корпус у data/processed/, векторний індекс chroma_data/ та локальна модель Qwen2.5-3B-Instruct. Якщо індекс відсутній, після підготовки корпусу виконайте:

```powershell
python src/embed_corpus.py
python src/build_index.py
```

Модель Qwen завантажується через Transformers з локальних файлів. Ollama не потрібна. Вкажіть власний шлях до каталогу моделі з config.json:

```powershell
$env:QWEN_MODEL_PATH = "D:\path\to\qwen2.5-3b"
python src/rag_cli.py "What is HTML used for?" --max-new-tokens 96
python src/rag_cli.py --dtype bfloat16 --max-new-tokens 96
python src/rag_cli.py --demo --dtype bfloat16 --max-new-tokens 96 --output reports/lab-4/demo-results.json
```

BF16 зменшує обсяг пам'яті для ваг, але залежить від підтримки процесором. Якщо виникають проблеми, використовуйте --dtype float32. У інтерактивному режимі /exit завершує роботу. Перший запит включає завантаження моделей. Для наступних запитів у тому самому процесі моделі повторно використовуються.

## Компоненти

- src/dense_search.py — щільний пошук.
- src/bm25_search.py — BM25.
- src/hybrid_search.py — RRF.
- src/generate_answer.py — локальна генерація.
- src/validate_citations.py — перевірка цитат поточного контексту.
- src/rag_cli.py — інтегрований інтерфейс.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Звіти: [ЛР №4](reports/lab-4/report.md), [порівняння пошуку](reports/lab-4/search-comparison.json).

Корпус: [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), [data card](reports/lab-2/data-card.md).
Документацію та програмний код підготовлено за участю ШІ.
