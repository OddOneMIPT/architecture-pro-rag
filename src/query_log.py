"""JSONL-логгер запросов для Task 7."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import LOGS_DIR, QUERIES_LOG


def log_query(record: dict) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with QUERIES_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_log(path: Path | None = None) -> list[dict]:
    path = path or QUERIES_LOG
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out
