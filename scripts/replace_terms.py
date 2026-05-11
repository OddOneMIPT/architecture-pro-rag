"""Заменяет оригинальные термины Overwatch на вымышленные из вселенной Aetherwatch.

Применяется ко всем `*.md` в `data/knowledge_base/`. Замены делаются с
сохранением регистра первой буквы (Tracer → Glimmer, tracer → glimmer,
TRACER → GLIMMER), но без сложных морфологических преобразований —
английские тексты позволяют ограничиться word-boundary заменой.

После работы:
  - проверяется, что в файлах не осталось оригинальных терминов из словаря;
  - выводится сводка: число файлов, число замен по каждому термину.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import KB_DIR, TERMS_MAP_PATH  # noqa: E402


def load_map() -> dict[str, str]:
    raw = json.loads(TERMS_MAP_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def _match_case(original_match: str, replacement: str) -> str:
    if original_match.isupper() and len(original_match) > 1:
        return replacement.upper()
    if original_match[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement.lower()


_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


def _build_pattern(key: str) -> re.Pattern[str]:
    """Если ключ кириллический — допускаем суффикс склонения [а-яё]*.
    Если латинский — строгий word-boundary. Колоны/пробелы внутри ключа
    обрабатываются re.escape.
    """
    escaped = re.escape(key)
    if _CYRILLIC_RE.search(key):
        # стем + любой кириллический суффикс (Трейсер, Трейсера, Трейсером…)
        return re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9_])" + escaped + r"[А-Яа-яЁё]*(?![A-Za-zА-Яа-яЁё0-9_])",
            re.IGNORECASE,
        )
    return re.compile(
        r"(?<![A-Za-zА-Яа-яЁё0-9_])" + escaped + r"(?![A-Za-zА-Яа-яЁё0-9_])",
        re.IGNORECASE,
    )


def replace_in_text(text: str, mapping: dict[str, str]) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {k: 0 for k in mapping}
    keys = sorted(mapping, key=len, reverse=True)
    for key in keys:
        repl = mapping[key]
        pattern = _build_pattern(key)

        def _sub(m: re.Match[str]) -> str:
            counts[key] += 1
            return _match_case(m.group(0), repl)

        text = pattern.sub(_sub, text)
    return text, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="just verify no original terms remain")
    args = parser.parse_args()

    mapping = load_map()
    files = sorted(KB_DIR.glob("*.md"))
    if not files:
        print(f"No .md files in {KB_DIR}", file=sys.stderr)
        return 1

    total_counts: dict[str, int] = {k: 0 for k in mapping}
    files_modified = 0

    for path in files:
        original = path.read_text(encoding="utf-8")
        replaced, counts = replace_in_text(original, mapping)
        if replaced != original:
            files_modified += 1
            if not args.check:
                path.write_text(replaced, encoding="utf-8")
        for k, v in counts.items():
            total_counts[k] += v

    leftover: dict[str, list[str]] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        for key in mapping:
            if _build_pattern(key).search(text):
                leftover.setdefault(key, []).append(path.name)

    print(f"Files scanned: {len(files)}")
    print(f"Files {'would be ' if args.check else ''}modified: {files_modified}")
    print("\nReplacements per term:")
    for k, v in sorted(total_counts.items(), key=lambda kv: -kv[1]):
        if v > 0:
            print(f"  {k:<28} {v:>5}")

    if leftover:
        print("\nWARNING: original terms still present after replacement:")
        for k, files_list in leftover.items():
            print(f"  {k}: {files_list[:3]}{' ...' if len(files_list) > 3 else ''}")
        return 2

    print("\nOK: no original terms remain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
