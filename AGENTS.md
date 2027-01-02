# AGENTS.md — TT-data

Repository-specific guidelines for contributors and coding agents working on **TT-data**.

## Stack & Environment

- **Backend (`backend/`):** Python 3.12 managed with `uv` (`uv sync --extra dev`), FastAPI, OpenCV, PyAV, Pillow, Ultralytics/PyTorch (CUDA, Apple Silicon MPS, or CPU), `yt-dlp[default]` + `deno` + `imageio-ffmpeg`.
- **Frontend (`frontend/`):** React 18 + Vite 5 + TypeScript + Three.js (Node 18.19+).
- **Local data (`data/`):** Git-ignored (`.gitignore`). Never commit match videos, model weights (`.pt`, `.pt2`, `.onnx`), or local databases/caches.

## Verification Commands

Run before committing (for the affected areas, or both before opening a PR / merging):

```bash
# Backend (lint + tests)
cd backend && uv run ruff check . && uv run pytest

# Frontend (typecheck + build)
cd frontend && npm run typecheck && npm run build
```

## Sensitive Paths

- Do not touch or commit `.env*`, secrets/credentials, `data/`, or CI/deployment workflows (`.github/workflows/`) unless explicitly requested.

## Language & Commit Conventions

TT-data is an international open-source project. These rules override any non-English global agent defaults:

- **Commits & merges:** Use [Conventional Commits](https://www.conventionalcommits.org/) **in English**, imperative mood, `< 72` characters (e.g. `feat(export): auto-download MP4 on completion`).
- **Code, comments, docstrings, GitHub Issues, PRs, and Releases:** Write **in English**.
- **Web UI (`frontend/`):** Bilingual ES/EN — source strings in components are in Spanish, with complete English translations in `frontend/src/i18n/en.ts`. Keep both in sync whenever UI text changes (no duplicate keys).
