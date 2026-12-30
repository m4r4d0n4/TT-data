# TT-data — Diseño Técnico

Sistema local de análisis de partidos de tenis de mesa a partir de vídeos de YouTube (incluyendo directos largos de torneo) o archivos locales, optimizado para GPU local (NVIDIA RTX 3060 12 GB).

---

## 1. Flujo de usuario

1. **Importar vídeo fuente (`SourceVideo`):**
   - El usuario pega una URL de YouTube, sube un archivo o indica una ruta local.
   - Se genera un **proxy ligero (360p)** para navegar y buscar sin descargar gigabytes.
2. **Búsqueda de tus partidos (`player_finder.py`):**
   - Si el vídeo contiene varios partidos, el usuario se marca (y opcionalmente marca compañeros con la misma camiseta como *«No soy yo»*).
   - El buscador escanea el proxy con YOLO + firma visual y agrupa los intervalos candidatos `[start_sec, end_sec]`.
3. **Extracción selectiva (`ingest.py`, `steady.py`):**
   - Descarga/recorta en 1080p con audio únicamente los tramos elegidos y endereza el vídeo si la cámara se movió.
4. **Confirmación de mesa y marcador (`table.py`, `calibration.py`):**
   - Detecta automáticamente las 4 esquinas de la mesa y la red (`utt-table.pt2`) para confirmar en un clic, con ajuste manual y marcador opcional.
   - Calcula la homografía exacta a medidas oficiales ITTF (`274 × 152,5 cm`, 9 zonas por lado).
5. **Análisis completo y 3D en segundo plano (`analysis.py`, `story.py`, `scenes.py`):**
   - **Análisis base (`analysis.json` + `strokes.json`):** tracking neuronal de bola (`neural.py`, WASB) o clásico (`ball.py`), lectura del marcador físico/digital (`scoreboard.py`, `scoring.py`), pose (`pose.py`), corte de jugadas (`cut.py`) y clasificación de golpes (`strokes.py`, `gesture.py`).
   - **Reconstrucción de jugadas (`story.py`, `chain.py`, `flight.py`, `sound.py`, `shots.py`):** reconstruye cada rally en 3D incluso cuando la bola queda oculta, detecta al rival zurdo y calcula dónde entra o por dónde sale cada golpe.
   - **Informe táctico y tendencias (`report.py`, `spin.py`, `spin_v2.py`, `spin_pose.py`):** cruza marcador, turnos reglamentarios de saque, golpes, tiros y efecto 3D (física de vuelo + rebote con fricción, arranque neuronal BiGRU opcional y cascada de cinemática de pose 2D en NumPy puro, incluyendo saques). Cacheado por partido (`spins.json` incremental por jugada) y agregado entre partidos en `/api/trends/balls` (bolas recibidas + evolución).
   - **Escenas 3D (`scenes.py`, `spin.py`, `workers/bodies.py`, `workers/rackets.py`):** ajusta cuerpos 3D (Multi-HMR 2), palas (RacketVision) y efecto estimado de la bola; cede prioridad a los análisis y estadísticas de otros partidos.

---

## 2. Arquitectura del repositorio

```text
TT-data/
├── AGENTS.md
├── .dockerignore
├── Dockerfile                   # Build multietapa (frontend + backend GPU/CPU)
├── docker-compose.yml           # Arranque con GPU NVIDIA (CUDA)
├── docker-compose.cpu.yml       # Arranque solo CPU
├── LICENSE
├── README.md / README.es.md
├── docs/
│   ├── DESIGN.md
│   └── images/                  # Capturas anonimizadas/censuradas para los README
├── backend/
│   ├── pyproject.toml
│   ├── scripts/                 # Instaladores opcionales (install_models.py, table, wasb, bodies, rackets, spin)
│   ├── workers/                 # Procesos aislados de ajuste 3D (bodies.py, rackets.py, contact.py)
│   ├── experiments/spin_dl/     # Laboratorio sim-to-real y fusión pose 2D (aislado de producción)
│   ├── src/tt_data/
│   │   ├── main.py              # FastAPI: API REST, colas, caché de informes y estáticos
│   │   ├── config.py            # Rutas de datos (data/ o TT_DATA_DIR)
│   │   ├── models.py            # Esquemas Pydantic
│   │   ├── storage.py           # Persistencia JSON en data/state.json
│   │   ├── jobs.py              # Gestor de trabajos en segundo plano
│   │   ├── worker.py            # Lanzador cancelable/pausable de subprocesos pesados
│   │   └── pipeline/
│   │       ├── ingest.py        # yt-dlp (deno + imageio-ffmpeg), proxy y cortes 1080p
│   │       ├── steady.py        # Estabilización si la cámara se movió
│   │       ├── player_finder.py # Firma visual + búsqueda de partidos en vídeos largos
│   │       ├── table.py         # Detección automática de la mesa
│   │       ├── calibration.py   # Homografía ITTF y rectificación mesa/marcador
│   │       ├── scoreboard.py    # Lectura OCR de marcadores físicos y digitales
│   │       ├── scoring.py       # Secuencia de tantos, sets y cambios de lado
│   │       ├── ball.py / neural.py / occlusion.py / playback.py
│   │       ├── pose.py / gesture.py / strokes.py / cut.py
│   │       ├── analysis.py      # Orquestación y persistencia incremental por partido
│   │       ├── space.py / flight.py / sound.py / chain.py / story.py
│   │       ├── shots.py / report.py / spin.py / spin_v2.py / spin_pose.py / scenes.py / inline.py / reel.py
│   └── tests/
├── frontend/
│   ├── package.json             # React 18 + Vite 5 + TypeScript + Three.js
│   └── src/
│       ├── api/                 # Cliente REST tipado
│       ├── hooks/               # useClip, useJob
│       ├── util/                # ballTypes, title, time
│       ├── i18n/                # Bilingüe ES/EN transparente vía jsx-runtime
│       └── components/          # Library, BallTrends, SourceView, MatchView, LivePlayer, Report,
│                                # Highlights, Shots, Court, Strokes, Rallies3D, Scene3D, Calibrator
└── data/                        # Ignorado en git (sources/, matches/, weights/, tools/)
```

---

## 3. Convenciones de coordenadas

- **Coordenadas de imagen normalizadas** `[0, 1] × [0, 1]` para toda la calibración y overlays.
- **Sistema de coordenadas de mesa ITTF (`cm`):**
  - Eje `X`: ancho `0 .. 152.5 cm` (izquierda → derecha desde cámara).
  - Eje `Y`: largo `0 .. 274.0 cm` (`0` = fondo lejano, `137.0` = red, `274.0` = fondo cercano).
  - Eje `Z` (3D): altura sobre el tablero en `cm` (`0` = mesa, `15.25` = borde superior de la red, `-76` = suelo).
  - Orden estándar de las 4 esquinas de mesa: `far_left (0, 0)`, `far_right (152.5, 0)`, `near_right (152.5, 274.0)`, `near_left (0, 274.0)`.
