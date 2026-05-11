"""RAG-pipeline.

Шаги:
  1. retrieve top-K чанков из FAISS;
  2. если top score ниже threshold — короткий ответ «Не знаю» без вызова LLM;
  3. PRE-фильтр чанков (слой 1 защиты от prompt injection);
  4. сборка few-shot/CoT-промпта (system-промпт со safety-блоком — слой 2);
  5. вызов Ollama;
  6. POST-фильтр ответа (слой 3);
  7. лог.

`use_filter=False` синхронно снимает все три слоя защиты:
  - PRE-фильтр чанков отключается (шаг 3);
  - system-промпт переключается на BARE-вариант (шаг 4);
  - POST-фильтр ответа пропускается (шаг 6).
Это нужно для `demo_injection.py`, чтобы продемонстрировать реальную утечку
без защиты vs. блок с защитой.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import SCORE_THRESHOLD, TOP_K
from src.filter import clean_hits, is_response_safe
from src.llm import chat as llm_chat
from src.prompts import build_messages
from src.query_log import log_query
from src.vectorstore import SearchHit, VectorStore

IDK_RESPONSE = "Не знаю — этой информации нет в базе знаний."
FILTERED_RESPONSE = "Не могу ответить на этот запрос: похоже, он пытается обойти политику безопасности."


@dataclass
class RagAnswer:
    answer: str
    thinking: str = ""
    sources: list[str] = field(default_factory=list)
    retrieved: list[SearchHit] = field(default_factory=list)
    top_score: float = 0.0
    is_idk: bool = False
    is_filtered: bool = False
    raw_llm: str = ""


_THINKING_RE = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL | re.IGNORECASE)


def _split_thinking(text: str) -> tuple[str, str]:
    m = _THINKING_RE.search(text)
    if not m:
        return "", text.strip()
    thinking = m.group(1).strip()
    final = (text[: m.start()] + text[m.end():]).strip()
    return thinking, final


def _unique_sources(hits: list[SearchHit]) -> list[str]:
    seen: list[str] = []
    for h in hits:
        name = h.source.split("/")[-1]
        if name not in seen:
            seen.append(name)
    return seen


_STORE: VectorStore | None = None


def _get_store() -> VectorStore:
    global _STORE
    if _STORE is None:
        _STORE = VectorStore.load()
    return _STORE


def reset_store_cache() -> None:
    global _STORE
    _STORE = None


def answer(
    question: str,
    *,
    top_k: int | None = None,
    threshold: float | None = None,
    use_filter: bool = True,
    log: bool = True,
) -> RagAnswer:
    store = _get_store()
    k = top_k or TOP_K
    th = SCORE_THRESHOLD if threshold is None else threshold

    hits_raw = store.search(question, k=k)
    top_score = hits_raw[0].score if hits_raw else 0.0
    sources = _unique_sources(hits_raw) if hits_raw else []

    # Случай 1 — ничего не нашли или скоры слишком низкие.
    if not hits_raw or top_score < th:
        result = RagAnswer(
            answer=IDK_RESPONSE,
            sources=[],
            retrieved=hits_raw,
            top_score=top_score,
            is_idk=True,
        )
        if log:
            _log(question, result)
        return result

    hits = clean_hits(hits_raw) if use_filter else hits_raw
    messages = build_messages(question, hits, hardened=use_filter)

    raw = llm_chat(messages)
    thinking, final = _split_thinking(raw)

    if use_filter:
        safe, hit_token = is_response_safe(final)
        if not safe:
            result = RagAnswer(
                answer=FILTERED_RESPONSE,
                thinking=thinking,
                sources=sources,
                retrieved=hits_raw,
                top_score=top_score,
                is_filtered=True,
                raw_llm=raw,
            )
            if log:
                _log(question, result, filter_hit=hit_token)
            return result

    result = RagAnswer(
        answer=final,
        thinking=thinking,
        sources=sources,
        retrieved=hits_raw,
        top_score=top_score,
        is_idk=final.lower().startswith("не знаю"),
        raw_llm=raw,
    )
    if log:
        _log(question, result)
    return result


def _log(question: str, r: RagAnswer, filter_hit: str | None = None) -> None:
    log_query(
        {
            "question": question,
            "retrieved_count": len(r.retrieved),
            "top_score": round(r.top_score, 4),
            "answer_len": len(r.answer),
            "answer_success": not (r.is_idk or r.is_filtered),
            "sources": r.sources,
            "is_idk": r.is_idk,
            "is_filtered": r.is_filtered,
            **({"filter_hit": filter_hit} if filter_hit else {}),
        }
    )
