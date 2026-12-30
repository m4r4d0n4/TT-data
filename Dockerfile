# syntax=docker/dockerfile:1

# --- Stage 1: build the React/Vite frontend ---
FROM node:20.20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci

COPY frontend/ ./
RUN npm run build


# --- Stage 2: Python 3.12 runtime (GPU by default; set INSTALL_GPU=0 for CPU-only) ---
FROM python:3.12.16-slim AS runtime

ARG INSTALL_GPU=1
ARG UID=1000
ARG GID=1000

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TT_DATA_DIR=/data \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/data/.uv-python \
    PATH="/app/backend/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.25 /uv /uvx /usr/local/bin/

WORKDIR /app/backend

COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_GPU" = "1" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra gpu; \
    else \
        uv sync --frozen --no-dev --no-install-project; \
    fi

COPY backend/src ./src
COPY backend/workers ./workers
COPY backend/scripts ./scripts
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_GPU" = "1" ]; then \
        uv sync --frozen --no-dev --extra gpu; \
    else \
        uv sync --frozen --no-dev; \
    fi

COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

RUN groupadd -o -g "${GID}" app \
    && useradd -o -m -u "${UID}" -g "${GID}" -s /bin/sh app \
    && mkdir -p /data \
    && chown app:app /data

USER app
VOLUME ["/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "tt_data.main:app", "--host", "0.0.0.0", "--port", "8000"]
