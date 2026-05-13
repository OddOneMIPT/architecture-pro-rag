"""Инкрементальное обновление FAISS-индекса.

Сравнивает sha256/mtime каждого файла из `data/knowledge_base/` со
снимком, сохранённым в `meta.pkl`:
  - новый файл       → чанкуем, эмбеддим, добавляем;
  - изменённый файл  → soft-delete старых чанков + добавляем новые;
  - удалённый файл   → soft-delete всех его чанков.

После работы пишет JSONL-строку в `logs/update.log`. При исключении —
exit code != 0, чтобы cron мог отправить уведомление.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import chunk_file  # noqa: E402
from src.config import KB_DIR, LOGS_DIR, UPDATE_LOG, ensure_dirs  # noqa: E402
from src.vectorstore import VectorStore, index_size_bytes  # noqa: E402


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _scan_changes(store: VectorStore) -> tuple[list[Path], list[Path], list[str]]:
    """Возвращает (added, modified, removed_sources)."""
    known = store.known_sources()
    seen: set[str] = set()
    added: list[Path] = []
    modified: list[Path] = []

    for path in sorted(KB_DIR.glob("*.md")):
        rel = str(path.relative_to(ROOT))
        seen.add(rel)
        h = _file_hash(path)
        prev = known.get(rel)
        if prev is None:
            added.append(path)
        elif prev["hash"] != h:
            modified.append(path)

    removed = [src for src in known if src not in seen and src.startswith("data/knowledge_base/")]
    return added, modified, removed


def _ingest(store: VectorStore, paths: list[Path]) -> int:
    chunks = []
    for p in paths:
        chunks.extend(c.to_meta() for c in chunk_file(p))
    return store.add_chunks(chunks)


def update() -> dict:
    ensure_dirs()
    started = datetime.now(timezone.utc)
    t0 = time.time()
    record: dict = {
        "ts": started.isoformat(),
        "added_files": 0,
        "modified_files": 0,
        "removed_files": 0,
        "added_chunks": 0,
        "soft_deleted_chunks": 0,
        "active_chunks": 0,
        "index_size_bytes": 0,
        "duration_s": 0.0,
        "errors": [],
    }
    try:
        store = VectorStore.load()
        added, modified, removed = _scan_changes(store)

        for src in removed:
            record["soft_deleted_chunks"] += store.remove_by_source(src)
        record["removed_files"] = len(removed)

        for path in modified:
            rel = str(path.relative_to(ROOT))
            record["soft_deleted_chunks"] += store.remove_by_source(rel)

        record["added_chunks"] += _ingest(store, added + modified)
        record["added_files"] = len(added)
        record["modified_files"] = len(modified)

        if added or modified or removed:
            store.save()

        record["active_chunks"] = store.active_count()
        record["index_size_bytes"] = index_size_bytes()
    except Exception as e:  # noqa: BLE001
        record["errors"].append({"type": type(e).__name__, "msg": str(e), "trace": traceback.format_exc(limit=4)})
    record["duration_s"] = round(time.time() - t0, 2)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with UPDATE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    line = (
        f"[{record['ts']}] added={record['added_files']} "
        f"modified={record['modified_files']} removed={record['removed_files']} "
        f"+chunks={record['added_chunks']} -chunks={record['soft_deleted_chunks']} "
        f"active={record['active_chunks']} size={record['index_size_bytes'] / 1024:.0f}KiB "
        f"dur={record['duration_s']}s errors={len(record['errors'])}"
    )
    print(line)
    return record


def main() -> int:
    rec = update()
    return 0 if not rec["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
