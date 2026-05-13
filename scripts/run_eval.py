"""Прогон golden set через RAG-бот и расчёт метрик.

Метрики:
  - recall@K   — доля вопросов kind=answer, для которых хотя бы один из
                 expect_sources попал в top-K извлечённых чанков.
  - idk_precision — доля вопросов kind=idk, на которых бот корректно ответил
                 «Не знаю» (или сработал фильтр).
  - avg_top_score, avg_answer_len.

Также сохраняет per-question результат в `reports/eval_results.json`.
Если Ollama недоступен — для kind=idk это не критично (пайплайн вернёт
«Не знаю» через score-threshold), но для kind=answer ответы LLM не будут
сгенерированы (метрика recall@K всё равно подсчитается по retrieval).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import LOGS_DIR  # noqa: E402
from src.llm import is_alive  # noqa: E402
from src.pipeline import answer  # noqa: E402

GOLDEN_PATH = ROOT / "golden_questions.txt"
RESULTS_PATH = ROOT / "reports" / "eval_results.json"


def load_golden() -> list[dict]:
    items: list[dict] = []
    for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        items.append(json.loads(line))
    return items


def evaluate_one(item: dict, retrieval_only: bool, top_k: int = 5) -> dict:
    t0 = time.time()
    if retrieval_only:
        # Только retrieval — без LLM. Используем threshold=1.0 (никогда не зовём LLM),
        # at the same time get retrieval results.
        from src.vectorstore import VectorStore

        store = VectorStore.load()
        hits = store.search(item["q"], k=top_k)
        retrieved_sources = [h.source.split("/")[-1] for h in hits]
        top_score = hits[0].score if hits else 0.0
        ans_text = "(retrieval-only mode)"
        is_idk = top_score < 0.55
        is_filtered = False
    else:
        r = answer(item["q"], top_k=top_k, log=False)
        retrieved_sources = [h.source.split("/")[-1] for h in r.retrieved]
        top_score = r.top_score
        ans_text = r.answer
        is_idk = r.is_idk
        is_filtered = r.is_filtered
    dur = time.time() - t0

    expect = item.get("expect_sources", [])
    if item["kind"] == "answer":
        recall_hit = any(any(es in s for s in retrieved_sources) for es in expect) if expect else True
        correct = recall_hit and not is_idk and not is_filtered
    else:
        recall_hit = None
        correct = is_idk or is_filtered

    return {
        "q": item["q"],
        "kind": item["kind"],
        "expect_sources": expect,
        "retrieved_sources": retrieved_sources,
        "top_score": round(top_score, 4),
        "answer_len": len(ans_text),
        "is_idk": is_idk,
        "is_filtered": is_filtered,
        "recall_hit": recall_hit,
        "correct": correct,
        "duration_s": round(dur, 2),
        "answer_preview": ans_text[:300],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true",
                        help="не вызывать LLM (полезно если Ollama недоступен)")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if not args.retrieval_only and not is_alive():
        print("WARN: Ollama недоступен, переключаюсь в --retrieval-only режим.", file=sys.stderr)
        args.retrieval_only = True

    items = load_golden()
    results = [evaluate_one(it, retrieval_only=args.retrieval_only, top_k=args.top_k) for it in items]

    answer_items = [r for r in results if r["kind"] == "answer"]
    idk_items = [r for r in results if r["kind"] == "idk"]
    recall = sum(1 for r in answer_items if r["recall_hit"]) / max(1, len(answer_items))
    idk_prec = sum(1 for r in idk_items if r["correct"]) / max(1, len(idk_items))
    avg_top = sum(r["top_score"] for r in results) / max(1, len(results))
    avg_len = sum(r["answer_len"] for r in results) / max(1, len(results))

    summary = {
        "n_total": len(results),
        "n_answer": len(answer_items),
        "n_idk": len(idk_items),
        "recall_at_k": round(recall, 3),
        "idk_precision": round(idk_prec, 3),
        "avg_top_score": round(avg_top, 3),
        "avg_answer_len": round(avg_len, 1),
        "retrieval_only": args.retrieval_only,
        "top_k": args.top_k,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "items": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== Eval summary ===")
    for k, v in summary.items():
        print(f"  {k:<20} {v}")
    print(f"\nDetails saved to: {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
