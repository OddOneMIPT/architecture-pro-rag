"""Скачивает страницы Overwatch wiki и сохраняет их как Markdown.

Используется MediaWiki API (`action=parse`). Для каждой страницы:
  1. получает рендеренный HTML;
  2. чистит навигацию/инфобоксы/таблицы/сноски;
  3. конвертирует в простой Markdown (заголовки + параграфы + списки);
  4. сохраняет:
     - data/raw/<slug>.html  — оригинал, для последующих диффов;
     - data/knowledge_base/<slug>.md — для индексации.

Скрипт идемпотентен: уже скачанные файлы пропускаются (если они новее, чем
TTL_DAYS), повторный запуск можно использовать для добавления новых страниц.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests
from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import KB_DIR, RAW_DIR, ensure_dirs  # noqa: E402

API_URL_EN = "https://overwatch.fandom.com/api.php"
API_URL_RU = "https://overwatch.fandom.com/ru/api.php"
USER_AGENT = "QuantumForgeRAG/0.1 (educational; +https://github.com/practicum)"
DELAY_SECONDS = 1.0
TTL_DAYS = 7

# Английский набор оставлен для совместимости/диффа.
PAGES_EN: list[str] = [
    "Overwatch", "Tracer", "Reinhardt", "Mercy", "Soldier:_76", "Reaper",
    "Widowmaker", "Genji", "Hanzo", "Mei", "D.Va", "Winston", "Symmetra",
    "Lúcio", "Zenyatta", "Pharah", "Ana", "Bastion", "Brigitte", "Doomfist",
    "Sigma", "Sombra", "Roadhog", "Junkrat", "Torbjörn", "Zarya",
    "Watchpoint:_Gibraltar", "King's_Row", "Numbani", "Hanamura", "Eichenwalde",
    "Dorado", "Lijiang_Tower", "Volskaya_Industries", "Omnic", "Talon",
    "Blackwatch", "Null_Sector", "Vishkar_Corporation", "Omnic_Crisis",
    "Recall", "Pulse_Pistols", "SST_Laboratories", "Helix_Security_International",
]

# Русские страницы Overwatch wiki. Имена сверены с overwatch.fandom.com/ru/wiki/.
PAGES_RU: list[str] = [
    # Герои
    "Трейсер",
    "Райнхардт",
    "Ангел",
    "Солдат-76",
    "Жнец",
    "Роковая_Вдова",
    "Гэндзи",
    "Хандзо",
    "Мэй",
    "D.Va",
    "Уинстон",
    "Симметра",
    "Лусио",
    "Дзенъятта",
    "Фарра",
    "Ана",
    "Бастион",
    "Бригитта",
    "Кулак_Смерти",
    "Сигма",
    "Сомбра",
    "Турбосвин",
    "Крысавчик",
    "Торбьорн",
    "Заря",
    # Локации
    "Аванпост:_Гибралтар",
    "Кингс-Роу",
    "Нумбани",
    "Ханамура",
    "Айхенвальде",
    "Дорадо",
    "Башня_Лицзян",
    "Фабрики_Вольской",
    # Организации, события, технологии
    "Overwatch",
    "Overwatch_(организация)",
    "Омники",
    "Коготь",
    "Blackwatch",
    "Нуль-сектор",
    "Возврат",
    "Импульсные_Пистолеты",
    "Импульсная_Бомба",
    "Капитан_Халиль",
]


def api_url(lang: str) -> str:
    return API_URL_RU if lang == "ru" else API_URL_EN


def default_pages(lang: str) -> list[str]:
    return PAGES_RU if lang == "ru" else PAGES_EN


_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def slugify(title: str) -> str:
    s = title.replace("%27", "_").replace(":", "_").replace(" ", "_")
    s = s.replace("«", "_").replace("»", "_")
    out = []
    for ch in s.lower():
        if ch in _TRANSLIT:
            out.append(_TRANSLIT[ch])
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r"[^A-Za-z0-9._-]", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def fetch_page_html(title: str, session: requests.Session, lang: str = "en") -> str:
    params = {
        "action": "parse",
        "page": title,
        "format": "json",
        "prop": "text",
        "redirects": "1",
        "disabletoc": "1",
        "disableeditsection": "1",
    }
    r = session.get(api_url(lang), params=params, timeout=30, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"API error for {title}: {data['error']}")
    return data["parse"]["text"]["*"]


_NOISE_SELECTORS = [
    "aside",
    "aside.portable-infobox",
    "table.navbox",
    "table.infobox",
    "table.toccolours",
    "table.wikitable",
    "div.toc",
    "div.thumb",
    "div.gallery",
    "div.navbox",
    "div.notice",
    "div.references",
    "div.tabber",
    "ol.references",
    "div.printfooter",
    "span.mw-editsection",
    "sup.reference",
    "sup.noprint",
    "script",
    "style",
    "figure",
    "div.mw-empty-elt",
    "div.image",
    "div.floatright",
    "div.floatleft",
]


def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find("div", class_="mw-parser-output") or soup
    if not isinstance(container, Tag):
        return ""

    for selector in _NOISE_SELECTORS:
        for tag in container.select(selector):
            tag.decompose()

    # Pull infobox text in compact form before stripping it (already stripped above).
    lines: list[str] = []

    for el in container.children:
        if not isinstance(el, Tag):
            continue
        name = el.name
        if name in {"h2", "h3", "h4"}:
            level = {"h2": "##", "h3": "###", "h4": "####"}[name]
            text = el.get_text(" ", strip=True)
            if text and text.lower() not in {"contents", "references", "external links", "see also", "trivia", "gallery"}:
                lines.append(f"\n{level} {text}\n")
        elif name == "p":
            text = el.get_text(" ", strip=True)
            if text:
                lines.append(text)
        elif name in {"ul", "ol"}:
            for li in el.find_all("li", recursive=False):
                t = li.get_text(" ", strip=True)
                if t:
                    lines.append(f"- {t}")
        elif name == "blockquote":
            text = el.get_text(" ", strip=True)
            if text:
                lines.append(f"> {text}")

    md = "\n\n".join(lines)
    md = re.sub(r"\[\d+\]", "", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = _strip_empty_sections(md)
    return md.strip()


def _strip_empty_sections(md: str) -> str:
    """Drop headings that have no content between them and the next heading."""
    lines = md.split("\n")
    keep: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(#{2,4})\s+", line)
        if m:
            j = i + 1
            content_lines: list[str] = []
            while j < len(lines) and not re.match(r"^#{2,4}\s+", lines[j]):
                if lines[j].strip():
                    content_lines.append(lines[j])
                j += 1
            if content_lines:
                keep.append(line)
                keep.extend(lines[i + 1 : j])
            i = j
        else:
            keep.append(line)
            i += 1
    return "\n".join(keep)


def is_fresh(path: Path, ttl_days: int) -> bool:
    if not path.exists():
        return False
    age = (datetime.now(tz=timezone.utc).timestamp() - path.stat().st_mtime) / 86400.0
    return age < ttl_days


def write_markdown(slug: str, title: str, body: str, lang: str = "en") -> Path:
    out = KB_DIR / f"{slug}.md"
    base = "https://overwatch.fandom.com" + ("/ru" if lang == "ru" else "")
    source = f"{base}/wiki/{title}"
    front = (
        "---\n"
        f"title: {title.replace('_', ' ')}\n"
        f"slug: {slug}\n"
        f"lang: {lang}\n"
        f"source_url: {source}\n"
        f"fetched_at: {datetime.now(tz=timezone.utc).isoformat()}\n"
        "---\n\n"
        f"# {title.replace('_', ' ')}\n\n"
    )
    out.write_text(front + body + "\n", encoding="utf-8")
    return out


def write_raw(slug: str, html: str) -> Path:
    out = RAW_DIR / f"{slug}.html"
    out.write_text(html, encoding="utf-8")
    return out


def fetch_pages(pages: Iterable[str], force: bool = False, lang: str = "en") -> dict:
    ensure_dirs()
    session = requests.Session()
    stats = {"ok": 0, "skipped": 0, "lang": lang, "errors": []}
    for title in pages:
        slug = slugify(title)
        kb_path = KB_DIR / f"{slug}.md"
        if not force and is_fresh(kb_path, TTL_DAYS):
            print(f"[skip] {title} (recent: {kb_path.name})")
            stats["skipped"] += 1
            continue
        try:
            print(f"[fetch:{lang}] {title}")
            html = fetch_page_html(title, session, lang=lang)
            md = html_to_markdown(html)
            if len(md) < 100:
                raise RuntimeError(f"empty/too-short markdown for {title}")
            write_raw(slug, html)
            write_markdown(slug, title, md, lang=lang)
            stats["ok"] += 1
        except Exception as e:  # noqa: BLE001
            print(f"[error] {title}: {e}", file=sys.stderr)
            stats["errors"].append({"page": title, "error": str(e)})
        time.sleep(DELAY_SECONDS)

    summary_path = KB_DIR.parent / "fetch_summary.json"
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone. ok={stats['ok']}, skipped={stats['skipped']}, errors={len(stats['errors'])}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["en", "ru"], default="ru",
                        help="источник: 'en' (overwatch.fandom.com) или 'ru' (overwatch.fandom.com/ru). Default: ru")
    parser.add_argument("--force", action="store_true", help="ignore TTL, refetch everything")
    parser.add_argument("--pages", nargs="*", help="explicit page list (defaults to lang-specific PAGES_*)")
    args = parser.parse_args()
    pages = args.pages or default_pages(args.lang)
    stats = fetch_pages(pages, force=args.force, lang=args.lang)
    return 0 if not stats["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
