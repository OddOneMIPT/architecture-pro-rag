"""Telegram-бот на python-telegram-bot v21+ (async).

Команды:
  /start    — приветствие
  /help     — справка
  /sources  — показать ostatние источники последнего ответа (debug)
  любое сообщение — RAG-pipeline answer + ответ.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from telegram import Update, constants  # noqa: E402
from telegram.ext import (  # noqa: E402
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.config import OLLAMA_MODEL, TELEGRAM_BOT_TOKEN  # noqa: E402
from src.llm import is_alive  # noqa: E402
from src.pipeline import answer  # noqa: E402

logger = logging.getLogger(__name__)

WELCOME = (
    "🛰️ Aetherwatch Knowledge Bot\n\n"
    "Я отвечаю на вопросы про вселенную Aetherwatch (героев, локации, организации, технологии и события) "
    "на основе внутренней документации.\n\n"
    "Просто задайте вопрос. Команды:\n"
    "  /help     — справка\n"
    "  /sources  — показать источники последнего ответа"
)


async def start(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME)


async def help_cmd(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Примеры запросов:\n"
        "• Кто такая Glimmer и какие у неё способности?\n"
        "• Что такое Synthex Crisis?\n"
        "• Чем занимается Crimson Hand?\n"
        "• Где находится Skypoint: Helios?\n\n"
        "Если бот не нашёл ответа в базе — он честно скажет «Не знаю»."
    )


async def sources(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    last = ctx.user_data.get("last_sources") if ctx.user_data else None
    if not last:
        await update.message.reply_text("Источников пока нет — задайте вопрос.")
        return
    await update.message.reply_text("Источники последнего ответа:\n" + "\n".join(f"• {s}" for s in last))


async def on_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.message.text or "").strip()
    if not text:
        return
    if not is_alive():
        await update.message.reply_text(
            "⚠️ LLM (Ollama) недоступен. Проверьте, что `ollama serve` запущен и "
            f"модель `{OLLAMA_MODEL}` загружена."
        )
        return
    await update.message.chat.send_action(constants.ChatAction.TYPING)
    try:
        r = answer(text)
    except Exception as e:  # noqa: BLE001
        logger.exception("RAG pipeline error")
        await update.message.reply_text(f"Ошибка: {e}")
        return

    if ctx.user_data is not None:
        ctx.user_data["last_sources"] = r.sources

    body = r.answer
    if r.sources and not r.is_idk and not r.is_filtered:
        body += "\n\n📎 Источники: " + ", ".join(r.sources)

    flag = ""
    if r.is_filtered:
        flag = "🛡 (сработал фильтр)\n\n"
    elif r.is_idk:
        flag = "🤷 \n\n"

    await update.message.reply_text(flag + body)


def build_app(token: str | None = None) -> Application:
    token = token or TELEGRAM_BOT_TOKEN
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN не задан в .env")
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("sources", sources))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    return app


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    app = build_app()
    logger.info("Bot started. Waiting for messages…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
