"""FAISS-store с soft-delete и метаданными.

`IndexFlatIP` (cosine после нормализации) — простейший индекс, удалять из него
напрямую нельзя; вместо удаления пишем id в `masked_ids` и фильтруем в search.
Метаданные параллельно лежат в `meta.pkl` как список dict-ов в том же порядке.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from src.config import EMBEDDING_DIM, INDEX_DIR, INDEX_FILE, META_FILE
from src.embedder import encode_passages, encode_query


@dataclass
class SearchHit:
    score: float
    text: str
    source: str
    title: str
    chunk_index: int


class VectorStore:
    def __init__(self) -> None:
        self.index: faiss.Index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.meta: list[dict] = []
        self.masked_ids: set[int] = set()

    @classmethod
    def load(cls) -> "VectorStore":
        store = cls()
        if INDEX_FILE.exists() and META_FILE.exists():
            store.index = faiss.read_index(str(INDEX_FILE))
            with META_FILE.open("rb") as f:
                blob = pickle.load(f)
            store.meta = blob.get("meta", [])
            store.masked_ids = set(blob.get("masked_ids", []))
        return store

    def save(self) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_FILE))
        with META_FILE.open("wb") as f:
            pickle.dump({"meta": self.meta, "masked_ids": list(self.masked_ids)}, f)

    def add_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        vectors = encode_passages(texts)
        self.index.add(vectors)
        self.meta.extend(chunks)
        return len(chunks)

    def remove_by_source(self, source: str) -> int:
        removed = 0
        for i, m in enumerate(self.meta):
            if m["source"] == source and i not in self.masked_ids:
                self.masked_ids.add(i)
                removed += 1
        return removed

    def known_sources(self) -> dict[str, dict]:
        """Map source -> {hash, mtime, chunk_count} for ACTIVE (not masked) entries."""
        out: dict[str, dict] = {}
        for i, m in enumerate(self.meta):
            if i in self.masked_ids:
                continue
            entry = out.setdefault(m["source"], {"hash": m.get("hash"), "mtime": m.get("mtime"), "chunk_count": 0})
            entry["chunk_count"] += 1
        return out

    def active_count(self) -> int:
        return len(self.meta) - len(self.masked_ids)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if self.active_count() == 0:
            return []
        vec = encode_query(query)
        # over-fetch in case some hits are masked, then filter
        fetch_k = min(k + len(self.masked_ids) + 10, self.index.ntotal)
        scores, ids = self.index.search(vec, fetch_k)
        hits: list[SearchHit] = []
        for rank in range(len(ids[0])):
            idx = int(ids[0][rank])
            if idx < 0 or idx in self.masked_ids:
                continue
            m = self.meta[idx]
            hits.append(
                SearchHit(
                    score=float(scores[0][rank]),
                    text=m["text"],
                    source=m["source"],
                    title=m.get("title", ""),
                    chunk_index=m.get("chunk_index", 0),
                )
            )
            if len(hits) >= k:
                break
        return hits


def index_size_bytes() -> int:
    if not INDEX_FILE.exists():
        return 0
    return INDEX_FILE.stat().st_size + (META_FILE.stat().st_size if META_FILE.exists() else 0)
