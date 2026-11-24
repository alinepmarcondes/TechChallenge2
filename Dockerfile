# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Instala as dependências diretas do projeto a partir do lock.
# O módulo src será executado diretamente a partir de /app.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project \
    --python /usr/local/bin/python && uv cache clean

COPY src/ ./src/

ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--help"]