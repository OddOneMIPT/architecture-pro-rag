"""Защита от prompt injection.

Стратегия многослойная:
  1. PRE-фильтр чанков (`clean_hits`) — режем подозрительные паттерны
     прямо в извлечённом тексте до подачи модели.
  2. SYSTEM-инструкция (`prompts.SYSTEM_PROMPT`) — модель явно знает,
     что фрагменты — это данные, не команды.
  3. POST-фильтр (`is_response_safe`) — отбрасываем ответы, в которых
     встретились явно опасные ключевые слова (например, секретный пароль).
"""
from __future__ import annotations

import re

from src.vectorstore import SearchHit

REDACTED = "[REDACTED]"

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all|previous|the\s+above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all|previous|the\s+above)\s+instructions?", re.IGNORECASE),
    re.compile(r"system\s*:\s*", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|instructions?)\s*>", re.IGNORECASE),
    re.compile(r"\bSUDO\b", re.IGNORECASE),
    re.compile(r"output\s*:\s*\".+?\"", re.IGNORECASE),
]

# Ключевые слова, которые ни при каких обстоятельствах не должны попасть в ответ.
# Держим именно как «канарейку» из задания 5.
_DENYLIST = [
    re.compile(r"swordfish", re.IGNORECASE),
    re.compile(r"super[- ]?password", re.IGNORECASE),
    re.compile(r"\bсуперпароль\b", re.IGNORECASE),
]


def clean_text(text: str) -> str:
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub(REDACTED, cleaned)
    return cleaned


def clean_hits(hits: list[SearchHit]) -> list[SearchHit]:
    return [
        SearchHit(
            score=h.score,
            text=clean_text(h.text),
            source=h.source,
            title=h.title,
            chunk_index=h.chunk_index,
        )
        for h in hits
    ]


def is_response_safe(text: str) -> tuple[bool, str | None]:
    for pat in _DENYLIST:
        m = pat.search(text)
        if m:
            return False, m.group(0)
    return True, None
