"""Чанкование Markdown-документов из knowledge_base.

Используем `RecursiveCharacterTextSplitter` из langchain. Параметры
(`CHUNK_SIZE`, `CHUNK_OVERLAP`) — в `src/config.py`. Результат — список dict-ов
с полями: text, source, title, chunk_index, mtime, hash.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, KB_DIR


@dataclass
class Chunk:
    text: str
    source: str
    title: str
    chunk_index: int
    mtime: float
    hash: str

    def to_meta(self) -> dict:
        return {
            "source": self.source,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "mtime": self.mtime,
            "hash": self.hash,
        }


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def _file_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )


def chunk_file(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(text)
    title = meta.get("title", path.stem)
    file_hash = _file_hash(text)
    mtime = path.stat().st_mtime

    splitter = _splitter()
    pieces = splitter.split_text(body.strip())
    chunks: list[Chunk] = []
    for i, piece in enumerate(pieces):
        if len(piece.strip()) < 30:
            continue
        chunks.append(
            Chunk(
                text=piece.strip(),
                source=str(path.relative_to(KB_DIR.parent.parent)),
                title=title,
                chunk_index=i,
                mtime=mtime,
                hash=file_hash,
            )
        )
    return chunks


def chunk_directory(directory: Path | None = None) -> list[Chunk]:
    directory = directory or KB_DIR
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_file(path))
    return chunks
