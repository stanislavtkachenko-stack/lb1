"""Лабораторна № 1: демонстраційний каркас пошукового помічника."""

import argparse
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float


class DataLoader:
    """Власні навчальні тексти, а не завантажені статті Wikipedia."""

    def load(self) -> list[Document]:
        return [
            Document("demo-1", "Computer", "A computer processes data using instructions called programs."),
            Document("demo-2", "Algorithm", "An algorithm is a finite sequence of steps used to solve a problem."),
            Document("demo-3", "Database", "A database is an organized collection of data that can be stored and queried."),
            Document("demo-4", "Machine learning", "Machine learning uses data to train models that make predictions."),
            Document("demo-5", "Computer network", "A computer network connects devices so they can exchange data."),
        ]


STOP_WORDS = set("a an the is are of to in on and or what how does do can be that".split())


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - STOP_WORDS


class KeywordIndex:
    """Тимчасовий індекс слів; у наступних роботах замінюється векторним."""

    def __init__(self, documents: list[Document]):
        self.entries = [(doc, tokenize(doc.title + " " + doc.text)) for doc in documents]


class Retriever:
    def __init__(self, index: KeywordIndex):
        self.index = index

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k має бути додатним.")
        terms = tokenize(query)
        if not terms:
            return []
        results = []
        for document, words in self.index.entries:
            score = len(terms & words) / len(terms)
            if score > 0:
                results.append(SearchResult(document, score))
        return sorted(results, key=lambda item: (-item.score, item.document.id))[:top_k]


class DemoGenerator:
    """Повертає уривки без LLM і без вигадування нових фактів."""

    def generate(self, results: list[SearchResult]) -> str:
        if not results:
            return "У демонстраційному корпусі не знайдено відповідних уривків."
        lines = ["Знайдені уривки (демонстрація без мовної моделі):"]
        for item in results:
            doc = item.document
            lines.append(f"[{doc.id}] {doc.title}: {doc.text}")
            lines.append(f"Частка знайдених слів запиту: {item.score:.2f}")
        return "\n".join(lines)


class RagPrototype:
    def __init__(self):
        self.retriever = Retriever(KeywordIndex(DataLoader().load()))
        self.generator = DemoGenerator()

    def ask(self, query: str, top_k: int = 3) -> str:
        if not query.strip():
            return "Помилка: введіть непорожнє запитання."
        return self.generator.generate(self.retriever.search(query, top_k))


def main() -> None:
    parser = argparse.ArgumentParser(description="ЛР № 1. Каркас RAG-системи")
    parser.add_argument("question", nargs="?", help="Запитання англійською мовою")
    parser.add_argument("--top-k", type=int, default=3, help="Кількість уривків")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k має бути додатним числом")
    app = RagPrototype()
    if args.question is not None:
        print(app.ask(args.question, args.top_k))
        return
    print("Навчальний помічник. Запитання англійською; /exit для завершення.")
    while True:
        try:
            question = input("\nЗапитання: ")
        except (EOFError, KeyboardInterrupt):
            print("\nРоботу завершено.")
            break
        if question.strip().lower() == "/exit":
            break
        print(app.ask(question, args.top_k))


if __name__ == "__main__":
    main()
