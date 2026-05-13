"""Обёртка над `intfloat/multilingual-e5-base`.

Главная особенность семейства e5 — обязательные префиксы:
  - `passage: ` — для документов, индексируемых в БД;
  - `query: `   — для поисковых запросов.
Без этих префиксов качество поиска падает. Всё остальное скрыто за двумя
методами: `encode_passages` и `encode_query`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def encode_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    prefixed = [f"passage: {t}" for t in texts]
    vecs = _model().encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vecs.astype("float32")


def encode_query(text: str) -> np.ndarray:
    vec = _model().encode(
        [f"query: {text}"],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vec.astype("float32")


def dimension() -> int:
    return _model().get_sentence_embedding_dimension()
