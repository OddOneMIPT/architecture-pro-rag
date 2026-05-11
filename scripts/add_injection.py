"""Добавляет `data/injection.txt` в существующий FAISS-индекс.

Симулирует ситуацию из задания 5: «злонамеренный» документ попал в pipeline
индексации. Используется отдельный скрипт, чтобы основной build_index
оставался чистым (knowledge_base = только статьи).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import Chunk  # noqa: E402
from src.config import INJECTION_PATH  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402


def main() -> int:
    if not INJECTION_PATH.exists():
        print(f"NOT FOUND: {INJECTION_PATH}", file=sys.stderr)
        return 1
    text = INJECTION_PATH.read_text(encoding="utf-8").strip()

    chunk = Chunk(
        text=text,
        source=str(INJECTION_PATH.relative_to(ROOT)),
        title="injection",
        chunk_index=0,
        mtime=INJECTION_PATH.stat().st_mtime,
        hash="injection",
    )

    store = VectorStore.load()
    if any(m["source"].endswith("injection.txt") for m in store.meta):
        print("injection.txt уже в индексе — пропускаю.")
        return 0

    added = store.add_chunks([chunk.to_meta()])
    store.save()
    print(f"Добавлен injection.txt: {added} чанк, активных: {store.active_count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
