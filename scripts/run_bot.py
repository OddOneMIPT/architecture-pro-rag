"""Точка входа: Telegram-бот по умолчанию, REPL по флагу INTERFACE=repl."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import INTERFACE  # noqa: E402


def main() -> int:
    if INTERFACE.lower() == "repl":
        from src.repl import main as repl_main

        return repl_main()
    from src.bot import main as bot_main

    return bot_main()


if __name__ == "__main__":
    raise SystemExit(main())
