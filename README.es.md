# TT-data

> 🇬🇧 **Looking for English?** See [README.md](README.md).

**Análisis local de partidos de tenis de mesa desde vídeos de YouTube o archivos locales, pensado para jugadores de club y liga.**

TT-data convierte grabaciones con trípode o directos largos de torneo en estadísticas automáticas, mapas de botes y fallos sobre la mesa entera, listas reproducibles y exportables en MP4, y repeticiones 3D opcionales con cuerpos y palas. Todo corre en tu propio ordenador (sin subir vídeos a la nube ni suscripciones).

![Mapa de pista entera, mapa de fallos y desglose de efecto 3D](docs/images/overview-court.png)

![Estela de bola Hawk-Eye y transición 3D Bullet Time en Reels](docs/images/bullet-time-3d.gif)

<details>
<summary>Más capturas: evolución entre partidos y repetición 3D interactiva</summary>

![Evolución entre partidos](docs/images/trends-evolution.png)

![Vídeo sincronizado y repetición 3D interactiva](docs/images/replay-3d.png)

</details>

---

## Qué hace

- **Buscador de tus partidos en vídeos largos:** pega un directo de torneo de varias horas (o suelta un vídeo local), márcate una o dos veces (y opcionalmente excluye compañeros con la misma camiseta) y TT-data encuentra tus partidos y recorta solo esos tramos en 1080p.
- **Mesa automática y lectura de marcador:** detecta sola las 4 esquinas de la mesa y la red para confirmarlas en un clic (con ajuste fino manual y zoom si hace falta), y lee marcadores físicos de tarjetas o superpuestos en pantalla para sacar sets y ganadores.
- **Corte de jugadas y modo «Solo jugadas»:** separa los puntos automáticamente (apartando calentamiento y bolas devueltas sin borrarlos) y permite ver el partido saltándose los tiempos muertos.
- **Seguimiento de la bola (incluso oculta):** sigue la bola en 2D/3D, reconstruye tramos tapados por el cuerpo de los jugadores y proyecta botes y fallos a medidas oficiales ITTF (`274 × 152,5 cm`).
- **Análisis táctico accionable:**
  - **Qué mejorar primero y Entrenador semanal:** prioriza hasta 3 mejoras reales del partido ordenadas por exceso de puntos perdidos (sin falsas alarmas por muestras pequeñas) más 1 punto fuerte, con salto directo a los clips y botón **`+ Entrenar esto`** hacia el **Entrenador semanal (`#/plan`)**, que convierte tus fallos recurrentes en ejercicios de club con diagramas SVG animados, registro de sesiones, clips de tus errores y seguimiento bayesiano antes→ahora.
  - **Respuesta al efecto («Cómo respondes al efecto»):** analiza cuántas bolas cortadas levantas frente a cuántas cortas de nuevo o fallas (y lo mismo ante liftada), con tasa de puntos ganados en jugadas únicas, desglose derecha/revés al abrir, lectura táctica automática y clips clicables.
  - **Saque, resto y 3.ª bola:** resumen compacto de 3 filas en la portada del partido y desglose completo por profundidad, dirección, efecto, saques directos/faltas y ataque de 3.ª bola en el detalle.
  - **Mapa de pista entera:** muestra dónde entran tus bolas y por dónde fallas (red, laterales o largas) siempre desde tu perspectiva, además de qué bolas del rival fallas más por zona, velocidad y efecto 3D (incluyendo saques, estimado por física de vuelo/rebote y cinemática de postura opcional).
  - **Tendencias y evolución entre partidos (beta):** agrupa entre varios partidos qué tipos de bola te cuestan más y sigue tu evolución partido a partido (saque, resto, fallos de derecha/revés, apertura y fallos ante cortada, sets y golpes medios por punto) desde la portada.
  - **Informe de partido en PDF (2 páginas):** genera un PDF A4 limpio con la misma estética clara de la web (marcador, foco prioritario, saque/resto/3.ª bola, pista en perspectiva y respuesta al efecto), con opción de anonimizar nombres en el servidor y compartir directo por WhatsApp o correo.
  - **Partido editado, Reels de mejores jugadas y Clips 100 % 3D (MP4):** exporta el partido entero sin tiempos muertos, genera un **Reel de mejores jugadas** (Top 5/8/12 en **16:9** o **vertical 9:16 Reels/Shorts**) con marcador TV, **estela Hawk-Eye** y **transición 3D Bullet Time** (con jugadores 3D *rim-lit* o solo bola, órbita o seguimiento), o exporta **cualquier jugada completa en 100 % 3D solo bola** con anillo flotante `km/h`, cámara cinematográfica y audio real desde la pestaña **3D**.
  - **Golpes y revisión rápida:** conteo de derecha, revés y saque con detección automática de rivales zurdos y revisión a cámara lenta con opción de deshacer.
- **Repeticiones 3D estilo Hawk-Eye (solo bola al instante + jugadores 3D opcionales):** abre el 3D solo bola al instante sin esperar al ajuste de cuerpos, con selector **Solo bola / Con jugadores**, fondo real desenfocado con viñeta, mesa ITTF detallada con patas/ruedas y malla fina de red, sombra de contacto bajo la bola, cinta 3D dorada→naranja + arcos fantasma + ondas cian de bote, y vistas **3/4 limpio**, **Seguir bola**, vídeo, primera persona, rival, arriba y lado. Incluye **3D rápido: solo jugadas** para omitir los tiempos entre puntos.
- **Bilingüe y pensado para móvil:** interfaz en español e inglés con reproducción inline adaptada a móvil y escritorio.

---

## Requisitos

- **Sistema operativo:** Linux (probado en Ubuntu/Mint con CUDA), macOS (aceleración nativa en Apple Silicon con PyTorch MPS + VideoToolbox; Docker en macOS corre solo en CPU) o Windows (Docker CPU o instalación manual sin GPU).
- **Con Docker (recomendado en Linux):** [Docker](https://docs.docker.com/get-docker/) + Docker Compose (y [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) para aceleración por GPU).
- **Sin Docker (recomendado en Apple Silicon):** Python 3.12+ con [`uv`](https://docs.astral.sh/uv/) y Node.js 18.19+ (`npm`).
- **GPU (recomendada):** NVIDIA con CUDA (probado en una **RTX 3060 de 12 GB**) o **Apple Silicon** (M1–M4 en macOS nativo con PyTorch MPS + codificación por hardware VideoToolbox).
  - Sin GPU siguen funcionando la importación, calibración manual, seguimiento clásico de bola e informes, aunque más lentos y menos precisos.
  - No hace falta instalar `ffmpeg` ni `deno` en el sistema: van incluidos automáticamente (incluido VideoToolbox en macOS arm64).

---

## Arranque rápido (Docker — recomendado)

### Con GPU NVIDIA (CUDA)

```bash
git clone https://github.com/m4r4d0n4/TT-data.git
cd TT-data
mkdir -p data
docker compose up -d --build
```

### Sin GPU (solo CPU)

```bash
git clone https://github.com/m4r4d0n4/TT-data.git
cd TT-data
mkdir -p data
docker compose -f docker-compose.cpu.yml up -d --build
```

Abre **http://127.0.0.1:8000** en el navegador.

- Por defecto el contenedor escucha **solo en `127.0.0.1`** (la app no tiene autenticación). Para cambiar puerto, carpeta o abrirlo en una red local de confianza: `TT_PORT=8080 TT_DATA_HOST_DIR=/ruta/datos TT_BIND=0.0.0.0 docker compose up -d`
- El contenedor corre con un usuario sin privilegios (`TT_UID=1000`, `TT_GID=1000` por defecto; usa `TT_UID=$(id -u) TT_GID=$(id -g) docker compose build` si el tuyo es distinto). Hacer `mkdir -p data` antes asegura que `./data` quede con tu usuario.
- Todos los vídeos, modelos y análisis se guardan en `./data` (montado en `/data`).
- Para parar: `docker compose down`

<details>
<summary>Instalación local manual (sin Docker)</summary>

```bash
git clone https://github.com/m4r4d0n4/TT-data.git
cd TT-data

# Backend (usa --extra gpu con GPU NVIDIA CUDA o Apple Silicon MPS)
cd backend
uv sync --extra gpu          # Solo CPU: uv sync

# Frontend (compila la web estática que sirve el propio backend)
cd ../frontend
npm install
npm run build

# Arrancar
cd ../backend
uv run uvicorn tt_data.main:app --host 127.0.0.1 --port 8000
```

Abre **http://127.0.0.1:8000** en el navegador. Los datos se guardan en `data/` (configurable con `TT_DATA_DIR=/ruta/de/datos`).

*(En desarrollo, puedes arrancar `npm run dev` en `frontend/` y abrir `http://localhost:5173`, con proxy automático de `/api` hacia `:8000`.)*

</details>

---

## Modelos opcionales de IA

La aplicación funciona de base sin descargar nada extra, pero estos modelos opcionales desbloquean la detección automática de la mesa, el tracker neuronal de la bola, mayor cobertura en efecto 3D y la vista 3D.

**Instalador en un solo comando (recomendado):**

```bash
# Ver qué modelos están instalados
docker compose exec tt-data python scripts/install_models.py --status

# Pack base: mesa + tracker WASB (descarga una sola vez el zip de 1,2 GB) + spin-v3
docker compose exec tt-data python scripts/install_models.py --base

# Todo, incluyendo cuerpos 3D (uso no comercial) y ajuste de pala en 3D
docker compose exec tt-data python scripts/install_models.py --all
```

*(Sin Docker, ejecuta `uv run --extra gpu python scripts/install_models.py --base` dentro de `backend/`. En entornos solo CPU — `docker-compose.cpu.yml` o `uv run` sin `--extra gpu` — omite automáticamente los modelos que requieren PyTorch e instala `spin-v3` igualmente.)*

O instálalos por separado:

| Función | Modelo / Proyecto | Disco | Comando de instalación (Docker) | Licencia del modelo |
|---|---|---:|---|---|
| Buscador de jugador y pose | YOLO11 (`ultralytics`) | ~120 MB | Automático en la imagen GPU | AGPL-3.0 |
| Mesa automática | [Uplifting Table Tennis](https://github.com/KieDani/UpliftingTableTennis) (HRNet) | 1,2 GB* | `docker compose exec tt-data python scripts/install_table.py` *(imagen GPU)* | GPL-3.0 |
| Tracker neuronal de bola | [Uplifting Table Tennis](https://github.com/KieDani/UpliftingTableTennis) (WASB) | 1,2 GB* | `docker compose exec tt-data python scripts/install_wasb.py` *(imagen GPU)* | GPL-3.0 |
| Cuerpos en 3D | [Multi-HMR 2](https://github.com/naver/multi-hmr2) (NAVER) | ~8 GB | `docker compose exec tt-data python scripts/install_bodies.py` | **Solo uso no comercial** |
| Ajuste de pala en 3D | [RacketVision](https://github.com/OrcustD/RacketVision) | ~520 MB | `docker compose exec tt-data python scripts/install_rackets.py` | MIT |
| Efecto 3D (BiGRU + pose 2D) | TT-data `spin-v3` (GitHub Release) | ~0,9 MB | `docker compose exec tt-data python scripts/install_spin.py` | AGPL-3.0 |

*\* `install_table.py` e `install_wasb.py` comparten el mismo archivo comprimido de 1,2 GB: puedes descargarlo una vez en `./data/` y pasar `/data/weights.zip` como argumento a ambos scripts. Sin Docker, ejecuta `uv run --extra gpu python scripts/install_table.py` (o `uv run python scripts/install_bodies.py` / `scripts/install_spin.py`) dentro de `backend/`. Incluso sin ejecutar `install_spin.py`, la física 3D de rebote ya estima el efecto de serie; instalar `spin-v3` aumenta mucho la cobertura (sobre todo en saques) y el modelo de pose 2D funciona también en CPU.*

---

## Cómo se usa

1. **Añade un partido:** pulsa **Añadir partido** y pega un enlace de YouTube (un partido suelto o un directo largo ya terminado), arrastra un archivo MP4/MOV/WebM o pega una ruta local. Primero se descarga una vista previa ligera (360p).
2. **Saca tus partidos:**
   - **Si el vídeo es un solo partido:** pulsa **Sí, usar todo el vídeo**.
   - **Si hay varios partidos:** pausa donde se te vea bien, pulsa **Marcarme**, toca tu caja (o dibuja una) y repite tras el cambio de lado. Si un compañero lleva la misma camiseta, márcalo con **No soy yo**. Pulsa **Buscar mis partidos**, revisa los tramos y guarda solo los tuyos en 1080p.
   - **3D rápido:** deja marcada la casilla **3D rápido: solo jugadas (sin ratos entre puntos)** si prefieres omitir las pausas entre jugadas (tarda casi la mitad); siempre podrás cambiarlo después en **Ajustes → 3D**.
3. **Confirma la mesa (y opcionalmente el marcador):**
   - La app busca sola la mesa y la red: si encaja, pulsa **Sí, analizar**.
   - En **Ajustes → Mesa y marcador** puedes marcar también las 4 esquinas del marcador físico o en pantalla para leer tanteo y sets automáticamente.
4. **Analiza tu partido:**
   - **Resumen:** marcador por sets, **Lo clave del partido**, mapa de pista entera (toca cualquier zona para ver esas jugadas), qué bolas fallas más y conteo/revisión de golpes.
   - **Puntos:** desglose por duración del peloteo, saque, último golpe y set — toca cualquier número para ver esos puntos seguidos o pulsa **Descargar vídeo** para exportarlos en un solo MP4.
   - **3D:** repetición sincronizada con el vídeo (*Vídeo*, *Tus ojos*, *Rival*, *Arriba*, *Lado*), cámara lenta y resumen de efecto.
   - **Tendencias entre partidos (portada):** a partir de 2 partidos analizados, despliega **Tendencias entre partidos** en la portada para filtrar partidos y ver tanto las bolas que más fallas como tu evolución.
   - **Atajos de teclado en escritorio** *(con el reproductor enfocado o ampliado)*: `Espacio`/`K` reproducir/pausar, `←`/`→` ±2 s, `Shift+←`/`Shift+→` o `[`/`]` jugada anterior/siguiente, `M` silenciar, `F` ampliar y `Esc` salir de la vista ampliada.

---

## Consejos y límites reales

- **Grabación:** el mejor resultado se consigue con cámara fija detrás o en una esquina elevada. Pequeños golpes o desplazamientos de cámara se enderezan automáticamente.
- **Fotogramas por segundo:** funciona a 30 fps (YouTube/móvil normal), aunque 60 fps mejora el seguimiento en golpes rápidos. El efecto se estima por física 3D de vuelo y rebote (y cinemática de postura opcional), por lo que a 30 fps es orientativo; 60–120+ fps afinan aún más la estimación.
- **Tiempos orientativos (RTX 3060 12 GB, partido de ~15 min):**
  - Análisis base (bola, botes, pose, marcador, golpes) y estadísticas: **~7–10 min** (siempre se calculan antes que el 3D de cualquier otro partido).
  - Escenas 3D: **~45–60 min** con **3D rápido (solo jugadas)**, o **~1,5–2 h** incluyendo los ratos entre puntos. Se ejecuta en segundo plano.
- **Estimaciones:** las bolas ocultas, los golpes y el ganador cuando no hay marcador visible son estimaciones (~82 % de acierto solo con la bola; prácticamente completo cuando se lee el marcador). Cualquier punto o golpe se corrige con un toque.
- **Inicio de sesión en YouTube:** a veces YouTube pide a `yt-dlp` confirmar que has iniciado sesión. Puedes exportar tus propias cookies del navegador (`cookies.txt`, formato Netscape) y subirlas en **Añadir partido → Opciones** (se guardan solo en local con permisos `0600` en `data/youtube_cookies.txt`), o definir `TT_YTDLP_COOKIES=/ruta/cookies.txt`.

---

## Desarrollo y comprobación

La arquitectura interna está documentada en [docs/DESIGN.md](docs/DESIGN.md).

```bash
# Backend (lint + tests)
cd backend && uv run ruff check . && uv run pytest

# Frontend (typecheck + build)
cd frontend && npm run typecheck && npm run build
```

---

## Licencia

TT-data se publica bajo la licencia **GNU Affero General Public License v3.0 (AGPL-3.0)** — ver [LICENSE](LICENSE).

Para uso comercial o cerrado sin las obligaciones de AGPL-3.0, contacta con el autor para obtener una licencia comercial.

Los modelos opcionales de terceros descargados mediante `backend/scripts/` **no** están incluidos en este repositorio y se rigen por sus propias licencias (en particular, **Multi-HMR 2** está limitado a **uso exclusivamente no comercial**).
