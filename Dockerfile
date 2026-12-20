# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS runtime

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install --yes --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-default-groups --no-install-project \
    --python /usr/local/bin/python

COPY src/ ./src/

ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--help"]

FROM runtime AS development

RUN uv sync --locked --group dev --no-install-project \
    --python /usr/local/bin/python

FROM runtime AS production