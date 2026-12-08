FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra serve
ENV PATH="/app/.venv/bin:$PATH" MODEL_DIR=/models/champion
EXPOSE 8000
# 4 workers share Redis state; the model is loaded in each worker process (fails fast if missing)
CMD ["uvicorn", "bidengine.serving.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
