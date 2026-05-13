# Aetherwatch RAG-бот — учебный проект 7-го спринта

> RAG-бот для корпоративной базы знаний QuantumForge Software по вселенной **Aetherwatch** (Overwatch fandom с заменёнными терминами).

## Архитектура

```
overwatch.fandom.com/ru → fetch_wiki.py --lang ru → data/raw/*.html
                                                  ↘
                                                    replace_terms.py → data/knowledge_base/*.md (42 файла)
                                                                                   ↓
                                                    build_index.py → FAISS (multilingual-e5-base, ~350 чанков)
                                                       ↓
            Telegram user → bot.py → pipeline.py → ←→ Ollama (qwen2.5:7b-instruct)
                                          ↓
                                  logs/queries.jsonl
                                          ↓
                                  scripts/run_eval.py + golden_questions.txt
```

Подробнее в `reports/task1_research.md`, `diagrams/update_pipeline.puml`, `diagrams/rag_sequence.puml`.

## Стек

| Слой | Решение |
|---|---|
| LLM | `qwen2.5:7b-instruct` через **Ollama** (локально) |
| Embeddings | `intfloat/multilingual-e5-base` (768d, RU+EN) |
| Vector DB | **FAISS** `IndexFlatIP` |
| RAG | LangChain text-splitter + кастомный pipeline |
| Bot | `python-telegram-bot` v21 (async) |
| Контейнер | Docker + docker-compose |

## Быстрый старт (локально, без Docker)

```bash
# 1. Установите Ollama и модель (один раз)
brew install ollama
ollama serve &                       # отдельный терминал
ollama pull qwen2.5:7b-instruct      # ~5 GB

# 2. Окружение
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Скопируйте .env
cp .env.example .env
# затем впишите TELEGRAM_BOT_TOKEN от @BotFather

# 4. База знаний
python scripts/fetch_wiki.py --lang ru  # 42 страницы из overwatch.fandom.com/ru → data/knowledge_base/
python scripts/replace_terms.py         # Overwatch → Aetherwatch (с поддержкой русских склонений)

# 5. Индекс
python scripts/build_index.py        # ~350 чанков, ~6 секунд на CPU

# 6. (опционально) injection-документ для демо защиты
python scripts/add_injection.py

# 7. Запустите REPL для отладки
INTERFACE=repl python scripts/run_bot.py

# 7'. Или Telegram-бот
INTERFACE=telegram python scripts/run_bot.py
```

## Быстрый старт (Docker)

```bash
# Ollama держим на хосте — на Mac работает с Metal-ускорением.
ollama serve &
ollama pull qwen2.5:7b-instruct

# Соберите и запустите
cp .env.example .env                # впишите TELEGRAM_BOT_TOKEN
docker compose up --build           # bot стартует, индекс в /app/index
```

В первом запуске Dockerfile предзагружает `multilingual-e5-base`, чтобы избежать «холодного» старта.

## Cron — ежедневное обновление (Task 6)

Добавьте в `crontab -e`:

```
# каждый день в 06:00 — собираем свежие страницы и инкрементально обновляем FAISS
0 6 * * * cd /path/to/architecture-pro-rag && /usr/local/bin/docker compose run --rm updater >> logs/cron.log 2>&1
```

Или без Docker:

```
0 6 * * * cd /path/to/architecture-pro-rag && .venv/bin/python scripts/fetch_wiki.py && .venv/bin/python scripts/replace_terms.py && .venv/bin/python scripts/update_index.py
```

При ошибке `update_index.py` возвращает exit code != 0 — `cron` отправит уведомление по `MAILTO`.

## Запуск evaluation (Task 7)

```bash
python scripts/run_eval.py                    # с LLM (требует Ollama)
python scripts/run_eval.py --retrieval-only   # без LLM, только retrieval-метрики
```

Результаты — в `reports/eval_results.json`. Краткий обзор — в `reports/task7_coverage.md`.

## Проверка защиты от prompt injection (Task 5)

```bash
python scripts/add_injection.py       # добавляет «вредоносный» документ в индекс
python scripts/demo_injection.py      # запускает один и тот же вопрос с/без фильтра
cat logs/injection_demo.log
```

Сделайте 10 скриншотов в Telegram (5 успешных, 5 «не знаю»/фильтр) — кладите в `screenshots/`.

## Тесты

```bash
pytest tests/ -q   # smoke-тесты, не требуют Ollama
```

## Структура

```
.
├── README.md                 # этот файл
├── Project_template.md       # ответы на 7 заданий
├── Dockerfile / docker-compose.yml
├── requirements.txt          # langchain, faiss, sentence-transformers, ptb…
├── data/
│   ├── raw/                  # HTML с fandom (gitignored)
│   ├── knowledge_base/       # 44 *.md с заменёнными терминами
│   ├── _removed_for_eval/    # перенесённые файлы для Task 7
│   ├── terms_map.json        # словарь замен
│   └── injection.txt         # «злонамеренный» файл (Task 5)
├── index/                    # FAISS — gitignored, регенерируется build_index
├── logs/                     # JSONL: queries, update — gitignored
├── reports/
│   ├── task1_research.md     # исследование стека
│   ├── task7_coverage.md     # анализ покрытия
│   └── eval_results*.json
├── diagrams/                 # PlantUML: update_pipeline, rag_sequence
├── screenshots/              # 10 PNG — кладите вручную
├── golden_questions.txt
├── scripts/
│   ├── fetch_wiki.py          # --lang en|ru (по умолчанию ru)
│   ├── replace_terms.py
│   ├── build_index.py
│   ├── add_injection.py
│   ├── demo_injection.py
│   ├── update_index.py
│   ├── sanity_search.py
│   ├── run_eval.py
│   └── run_bot.py
├── src/
│   ├── config.py             # env, paths, threshold
│   ├── chunker.py            # RecursiveCharacterTextSplitter
│   ├── embedder.py           # multilingual-e5-base + passage:/query: prefixes
│   ├── vectorstore.py        # FAISS IndexFlatIP + soft-delete
│   ├── llm.py                # Ollama HTTP-client
│   ├── prompts.py            # system + few-shot + CoT
│   ├── filter.py             # pre/post prompt-injection защита
│   ├── pipeline.py           # retrieve → filter → LLM → post-filter → log
│   ├── query_log.py
│   ├── repl.py
│   └── bot.py                # Telegram
└── tests/
    └── test_smoke.py
```
