"""Простой интерактивный REPL для отладки RAG-бота."""
from __future__ import annotations

import sys

from src.llm import is_alive
from src.pipeline import answer


def main() -> int:
    if not is_alive():
        print("WARN: Ollama недоступен на OLLAMA_HOST. Запустите `ollama serve` "
              "и `ollama pull qwen2.5:7b-instruct`.", file=sys.stderr)
        print("Все запросы будут отвечать «Не знаю» (если top score выше threshold) "
              "или ронять стэк при попытке вызвать модель.\n", file=sys.stderr)

    print("RAG REPL. Ctrl+C / Ctrl+D / 'exit' — выход.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q.lower() in {"exit", "quit", ":q"}:
            return 0
        try:
            r = answer(q)
        except Exception as e:  # noqa: BLE001
            print(f"  [ERROR] {e}\n")
            continue
        print()
        if r.thinking:
            print("  [thinking] " + r.thinking.replace("\n", "\n             "))
        print(f"  [answer]   {r.answer}")
        print(f"  [sources]  {', '.join(r.sources) if r.sources else '—'}")
        print(f"  [score]    top={r.top_score:.3f}  idk={r.is_idk}  filtered={r.is_filtered}\n")


if __name__ == "__main__":
    raise SystemExit(main())
