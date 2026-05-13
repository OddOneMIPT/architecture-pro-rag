"""Sanity-проверка: задаёт несколько вопросов в индекс и печатает топ-3 чанка."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vectorstore import VectorStore  # noqa: E402

QUERIES = [
    "Кто такая Glimmer и какие у неё способности?",
    "Расскажи про Synthex Crisis",
    "Кто возглавляет Crimson Hand?",
    "Где находится Skypoint: Helios?",
    "Какая роль у Bulwark в команде?",
    "Что умеет герой Sentinel-7?",
    "Что такое Hollow Bloc и чего они хотят?",
]


def main() -> int:
    store = VectorStore.load()
    print(f"Index loaded: {store.active_count()} active chunks\n")
    for q in QUERIES:
        print(f"Q: {q}")
        hits = store.search(q, k=3)
        for i, h in enumerate(hits, 1):
            preview = h.text.replace("\n", " ")[:140]
            print(f"  [{i}] score={h.score:.3f}  src={h.source}  | {preview}…")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
