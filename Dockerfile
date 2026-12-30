# syntax=docker/dockerfile:1

FROM --platform=linux/amd64 python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.7 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM --platform=linux/amd64 python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    KB_DATA_DIR=/data/kb \
    KB_PORT=8080

RUN groupadd --gid 10001 cyberkb \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin cyberkb

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv

USER 10001:10001

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import json, os, sys, urllib.request; port = os.environ.get('KB_PORT', '8080'); response = urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3); data = json.load(response); sys.exit(0 if response.status == 200 and data.get('ready') is True else 1)"]

ENTRYPOINT ["cyberkb", "serve"]
