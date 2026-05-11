"""Минимальный HTTP-клиент Ollama (`POST /api/chat`).

Не используем сторонние SDK — `requests` достаточно. Параметры по умолчанию
оптимизированы под фактоид-RAG: низкая температура, ограниченный контекст.
"""
from __future__ import annotations

from typing import Iterable

import requests

from src.config import OLLAMA_HOST, OLLAMA_MODEL


class OllamaError(RuntimeError):
    pass


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    host: str | None = None,
    temperature: float = 0.2,
    top_p: float = 0.9,
    num_ctx: int = 4096,
    num_predict: int = 1024,
    timeout: int = 120,
) -> str:
    payload = {
        "model": model or OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    url = f"{(host or OLLAMA_HOST).rstrip('/')}/api/chat"
    try:
        r = requests.post(url, json=payload, timeout=timeout)
    except requests.RequestException as e:
        raise OllamaError(f"Cannot reach Ollama at {url}: {e}") from e
    if r.status_code != 200:
        raise OllamaError(f"Ollama returned {r.status_code}: {r.text[:200]}")
    data = r.json()
    return data["message"]["content"]


def is_alive(host: str | None = None, timeout: int = 5) -> bool:
    url = f"{(host or OLLAMA_HOST).rstrip('/')}/api/tags"
    try:
        r = requests.get(url, timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def list_models(host: str | None = None) -> Iterable[str]:
    url = f"{(host or OLLAMA_HOST).rstrip('/')}/api/tags"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]
