# SimpleWiki Assistant

Навчальний проєкт RAG-системи для студентів, які вивчають основи інформатики. Користувач ставить запитання англійською мовою, наприклад `What is an algorithm?`, та отримує пояснення на основі навчальних матеріалів із зазначенням джерел. Інтерфейс програми українською.

## Стан лабораторної № 1

Створено демонстраційний Python-прототип: п’ять власних навчальних текстів, пошук за словами, виведення уривків та їхніх ідентифікаторів. Векторний пошук і мовна модель ще не підключені. Для майбутньої системи обрано 1 000 статей Simple English Wikipedia (`wikimedia/wikipedia`, конфігурація `20231101.simple`); корпус буде підготовлено в наступній лабораторній.

## Структура

```text
src/main.py              # Програма з консольним інтерфейсом
config/settings.json     # Заплановані параметри RAG-системи
reports/lab-1/1LB.docx    # Наданий звіт лабораторної № 1
requirements-rag.txt     # Залежності для наступних етапів
README.md                # Опис та інструкції
```

`config/settings.json` документує цільові параметри. Поточний прототип цей файл ще не читає.

## Запуск прототипу

Потрібен Python 3.10 або новіший. Виконуйте команди з кореня проєкту.

```powershell
python src/main.py "What is an algorithm?"
python src/main.py "data" --top-k 2
python src/main.py
```

Остання команда вмикає інтерактивний режим; `/exit` завершує програму. Для прототипу додаткові пакети не потрібні.

## Встановлення обраного стеку

Стек: Python, локальна Chroma, `sentence-transformers/all-MiniLM-L6-v2`, `qwen2.5:3b` через Ollama. Наступні кроки готують середовище для подальших лабораторних, але самі по собі не вмикають RAG у поточному прототипі.

### Python-залежності (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
.\.venv\Scripts\python.exe -c "import chromadb; from sentence_transformers import SentenceTransformer; print('Імпорти працюють')"
```

Для завантаження моделі ембедингів потрібен інтернет:

```powershell
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print(model.encode(['What is an algorithm?']).shape)"
```

### Ollama та модель генерації

Встановіть [Ollama для Windows](https://ollama.com/download/windows), запустіть застосунок і відкрийте новий термінал.

```powershell
ollama pull qwen2.5:3b
ollama run qwen2.5:3b
```

Якщо локальний сервер Ollama не запущено, виконайте `ollama serve` в окремому терміналі. Завантаження моделей потребує інтернету та вільного місця на диску; швидкість роботи залежить від комп’ютера.

Встановлення повного стеку в межах підготовки цього репозиторію не виконувалося. Файл залежностей не є lock-файлом; після перевірки середовища конкретні версії слід зафіксувати.

## Джерела

- [Корпус Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia).
- [Встановлення Chroma](https://docs.trychroma.com/docs/overview/getting-started).
- [Встановлення Sentence Transformers](https://sbert.net/docs/installation.html).
- [Модель ембедингів](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- [Qwen2.5 в Ollama](https://ollama.com/library/qwen2.5).

Код прототипу та README підготовлено за допомогою ШІ. Тег лабораторної роботи: `lab-1`.
