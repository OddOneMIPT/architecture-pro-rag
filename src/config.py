from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _resolve(env: str, default: Path) -> Path:
    """Берёт путь из env-переменной; если он относительный — якорит к ROOT.

    Без этого скрипты вроде `update_index.py`, делающие `path.relative_to(ROOT)`,
    падают с ValueError при `KNOWLEDGE_BASE_DIR=data/knowledge_base` из `.env`.
    """
    val = os.getenv(env)
    if not val:
        return default
    p = Path(val)
    return p if p.is_absolute() else (ROOT / p).resolve()


DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
KB_DIR = _resolve("KNOWLEDGE_BASE_DIR", DATA_DIR / "knowledge_base")
TERMS_MAP_PATH = DATA_DIR / "terms_map.json"
INJECTION_PATH = DATA_DIR / "injection.txt"

INDEX_DIR = _resolve("INDEX_DIR", ROOT / "index")
INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE = INDEX_DIR / "meta.pkl"

LOGS_DIR = _resolve("LOGS_DIR", ROOT / "logs")
QUERIES_LOG = LOGS_DIR / "queries.jsonl"
UPDATE_LOG = LOGS_DIR / "update.log"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
EMBEDDING_DIM = 768

TOP_K = int(os.getenv("RAG_TOP_K", "5"))
SCORE_THRESHOLD = float(os.getenv("RAG_SCORE_THRESHOLD", "0.55"))

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
INTERFACE = os.getenv("INTERFACE", "telegram")


def ensure_dirs() -> None:
    for d in (RAW_DIR, KB_DIR, INDEX_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
