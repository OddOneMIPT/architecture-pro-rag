FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-download embedding model в образ — иначе при первом запуске бот будет
# тянуть ~280 MB и стартовать минуту.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('intfloat/multilingual-e5-base')"

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# Volumes монтируются в compose — но подложим заглушки, чтобы образ был собран:
RUN mkdir -p /app/data /app/index /app/logs

CMD ["python", "scripts/run_bot.py"]
