FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /opt/service

COPY pyproject.toml .
COPY app/ app/

RUN uv pip install --system .
# Загружаем модель на этапе сборки Docker-образа
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sergeyzh/rubert-mini-frida')"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
