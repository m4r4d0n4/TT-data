# AGENTS.md — TT-data

Reglas específicas del repositorio **TT-data** (sobrescriben la sección **Proyecto** del `AGENTS.md` global).

## Stack y entorno

- **Backend (`backend/`):** Python 3.12 gestionado con `uv` (`uv sync --extra dev`), FastAPI, OpenCV, PyAV, Ultralytics/PyTorch (GPU RTX 3060 12 GB), `yt-dlp[default]` + `deno` + `imageio-ffmpeg`.
- **Frontend (`frontend/`):** React 18 + Vite 5 + TypeScript (compatible con Node 18.19+).
- **Datos locales (`data/`):** excluidos de git (`.gitignore`). Nunca commitear vídeos, pesos de modelos (`.pt`, `.onnx`) ni bases de datos SQLite.

## Comando de comprobación

Ejecutar antes de cada commit (según las zonas tocadas, o completo antes de validar/integrar):

```bash
# Backend (lint + tests)
cd backend && uv run ruff check . && uv run pytest

# Frontend (typecheck + build)
cd frontend && npm run typecheck && npm run build
```

## Ficheros o carpetas sensibles

- `.env*`, secretos/credenciales, `data/` (no debe rastrearse), ficheros de despliegue o CI (`.github/workflows/`).

## Límites

- **Límite de workers en paralelo:** `2`
- **Límite diario de hilos de Astra:** `5`
- **Cambio "grande" a partir de:** `150` líneas de diff

## Idioma de commits, código y GitHub (sobrescribe el `AGENTS.md` global)

Este proyecto es open-source con colaboradores internacionales, por lo que en **TT-data**:

- **Commits y merges:** formato Conventional Commits **en inglés**, en imperativo y `< 72` caracteres (ej. `feat(export): auto-download MP4 on completion`), incluyendo `Agent: neon | astra` (y `Validated-by: opus` en merges validados).
- **Código, comentarios, docstrings, Issues, PRs y Releases en GitHub:** **en inglés**.
- **Interfaz web:** bilingüe ES/EN (cadenas fuente en español con traducción completa en `frontend/src/i18n/en.ts`).
- **Conversación con el usuario:** en español.
