"""Полная пересборка FAISS-индекса с нуля по содержимому `data/knowledge_base/`.

Печатает: число файлов, число чанков, время эмбеддинга, размер индекса.
Для инкрементального обновления используйте `scripts/update_index.py`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import chunk_directory  # noqa: E402
from src.config import INDEX_DIR, KB_DIR, ensure_dirs  # noqa: E402
from src.vectorstore import VectorStore, index_size_bytes  # noqa: E402


def build() -> None:
    ensure_dirs()
    files = sorted(KB_DIR.glob("*.md"))
    if not files:
        raise SystemExit(f"No .md files in {KB_DIR}")

    print(f"Chunking {len(files)} files from {KB_DIR}...")
    t0 = time.time()
    chunks = chunk_directory()
    t_chunk = time.time() - t0
    print(f"  chunks: {len(chunks)} (in {t_chunk:.1f}s)")

    store = VectorStore()
    print("Encoding & indexing...")
    t0 = time.time()
    store.add_chunks([c.to_meta() for c in chunks])
    t_embed = time.time() - t0
    print(f"  encoded {len(chunks)} chunks in {t_embed:.1f}s")

    store.save()
    print(f"\nSaved to {INDEX_DIR}/")
    print(f"  index size: {index_size_bytes() / 1024:.1f} KiB")
    print(f"  active chunks: {store.active_count()}")


if __name__ == "__main__":
    build()
