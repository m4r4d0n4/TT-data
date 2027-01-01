# TT-data

> 🇪🇸 **¿Prefieres leer esto en español?** Consulta [README.es.md](README.es.md).

**Local table tennis match analysis from YouTube or local video — built for club and league players.**

TT-data turns raw tripod or tournament recordings into automatic match stats, full-court bounce and miss maps, clickable rally playlists, shareable MP4 highlight reels, and optional 3D replays with players and rackets. Everything runs locally on your own machine (no cloud uploads, no subscriptions).

![Full-court shot map, miss heat map and 3D spin breakdown](docs/images/overview-court.png)

![Hawk-Eye ball trail and 3D Bullet-Time highlight reel transition](docs/images/bullet-time-3d.gif)

<details>
<summary>More screenshots: cross-match evolution & interactive 3D replay</summary>

![Cross-match evolution dashboard](docs/images/trends-evolution.png)

![Synchronized video and interactive 3D replay](docs/images/replay-3d.png)

</details>

---

## Features

- **Long-video player finder:** Paste a multi-hour tournament YouTube stream (or drop a local video), mark yourself once or twice (and optionally exclude teammates in the same shirt), and TT-data finds your matches and cuts only those segments in 1080p.
- **Automatic table calibration & scoreboard reading:** Detects the table corners and net automatically for 1-click confirmation (with manual zoom adjustment if needed), and reads physical flip scoreboards or on-screen overlays to track sets and point winners.
- **Rally cutting & dead-time skip:** Separates points automatically (setting aside warm-up and dead balls without deleting them) and lets you watch matches in *"Rallies only"* mode.
- **Ball tracking (including hidden segments):** Tracks the ball in 2D/3D, reconstructs trajectories when occluded behind a player, and projects every bounce and miss onto official ITTF table coordinates (`274 × 152.5 cm`).
- **Actionable match insights:**
  - **What to work on first & Weekly Coach:** Ranks up to 3 concrete match priorities by excess points lost (avoiding small-sample noise) plus 1 key strength, each with 1-click clip review and a **`+ Train this`** shortcut into the **Weekly Coach (`#/plan`)**—which turns recurring match leaks into club drills with animated SVG court diagrams, session logging, inline error clips, and Bayesian Before→Now progress tracking.
  - **Spin response analysis («How you answer spin»):** See how often you lift vs. push back incoming backspin (and counter/block vs. chop incoming topspin), with unique-rally win rates, forehand/backhand opening split, automatic tactical takeaways, and clickable clips.
  - **Serve, receive & 3rd ball tactics:** Compact 3-row summary in Overview plus full breakdowns by depth, placement, spin, direct serve winners/faults, and 3rd-ball attacks in Detail.
  - **Full-court shot & miss map:** See every ball that lands in, hits the net, or goes wide/long from your perspective, plus which incoming opponent balls you miss most by zone, speed, and 3D spin (including serves, estimated from flight/bounce physics and optional pose kinematics).
  - **Cross-match trends & evolution (beta):** Aggregate your toughest incoming ball types across multiple matches and track match-to-match evolution (serve/return win %, forehand/backhand misses, backspin opening & miss rates, games, and rally length) directly from the home page.
  - **Shareable 2-page PDF match report:** Generate a clean, web-matched A4 PDF summary of any match (with optional backend anonymization, ES/EN support, perspective shot map, and spin-response breakdown) ready to send to your coach or teammates via WhatsApp or email.
  - **Condensed match, Best Rallies Reels & Full-3D Rally Clips (MP4):** Export the full match with all dead time cut out, automatically generate a **Best Rallies Reel** (Top 5/8/12 rallies in **16:9 landscape** or **9:16 vertical Reels/Shorts**) with a live TV scoreboard, **Hawk-Eye ball trail**, and **3D Bullet-Time transition** (sleek rim-lit 3D players or ball-only, orbit or ball-follow camera), or export **any single rally as a standalone 100% 3D ball-only MP4** with a floating `km/h` speed ring, cinematic camera, and real audio directly from the **3D** tab.
  - **Stroke breakdown & review:** Forehand, backhand, and serve counts with automatic left-handed opponent detection and quick slow-motion correction.
- **Clean Hawk-Eye 3D replays (instant ball-only + optional 3D players):** Opens clean ball-only 3D immediately without waiting for body fitting, with a **Ball only / With players** toggle, blurred real-gym backdrop, detailed ITTF table with undercarriage & fine net mesh, Gaussian ball contact shadow, speed-colored 3D trajectory ribbons + ghost arcs + cyan bounce ripples, and **Clean 3/4**, **Follow ball**, video, first-person, opponent, top, and side views. Includes a **Fast 3D (rallies only)** toggle to skip between-point walks.
- **Bilingual & mobile-friendly:** Built-in English and Spanish UI with inline canvas playback that works cleanly on phones as well as desktop.

---

## Requirements

- **OS:** Linux (tested on Ubuntu/Mint with NVIDIA CUDA), macOS (Apple Silicon native acceleration with PyTorch MPS + VideoToolbox; Docker on macOS runs CPU-only), or Windows (Docker CPU or manual CPU setup).
- **With Docker (recommended on Linux):** [Docker](https://docs.docker.com/get-docker/) + Docker Compose (and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for GPU acceleration).
- **Without Docker (recommended on Apple Silicon):** Python 3.12+ with [`uv`](https://docs.astral.sh/uv/) and Node.js 18.19+ (`npm`).
- **GPU (recommended):** NVIDIA GPU with CUDA (tested on an **RTX 3060 12 GB**) or **Apple Silicon** (M1–M4 via native macOS PyTorch MPS + VideoToolbox hardware encoding).
  - Without a GPU, video import, manual calibration, classic ball tracking, and reports still run on CPU, though slower and less accurate.
  - System `ffmpeg` and `deno` are **not** required: `imageio-ffmpeg` and PyPI `deno` are bundled automatically (including VideoToolbox on macOS arm64).

---

## Quick Start (Docker — recommended)

### With an NVIDIA GPU (CUDA)

```bash
git clone https://github.com/m4r4d0n4/TT-data.git
cd TT-data
mkdir -p data
docker compose up -d --build
```

### Without a GPU (CPU only)

```bash
git clone https://github.com/m4r4d0n4/TT-data.git
cd TT-data
mkdir -p data
docker compose -f docker-compose.cpu.yml up -d --build
```

Open **http://127.0.0.1:8000** in your browser.

- The container binds to **`127.0.0.1` only** by default (the app has no built-in authentication). To change the port, data folder, or expose it on a trusted LAN: `TT_PORT=8080 TT_DATA_HOST_DIR=/path/to/data TT_BIND=0.0.0.0 docker compose up -d`
- The container runs as a non-root user (`TT_UID=1000`, `TT_GID=1000` by default; override with `TT_UID=$(id -u) TT_GID=$(id -g) docker compose build` if yours differs). Running `mkdir -p data` first ensures `./data` stays owned by your user.
- All videos, models, and analyses persist in `./data` (mounted at `/data`).
- To stop: `docker compose down`

<details>
<summary>Manual local setup (without Docker)</summary>

```bash
git clone https://github.com/m4r4d0n4/TT-data.git
cd TT-data

# Backend (add --extra gpu for NVIDIA CUDA or Apple Silicon MPS)
cd backend
uv sync --extra gpu          # CPU-only: uv sync

# Frontend (build static UI served by the backend)
cd ../frontend
npm install
npm run build

# Run
cd ../backend
uv run uvicorn tt_data.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. All data is stored in `data/` (override with `TT_DATA_DIR=/path/to/data`).

*(For frontend hot-reload during development, run `npm run dev` inside `frontend/` and open `http://localhost:5173`, which proxies `/api` to `:8000`.)*

</details>

---

## Optional AI Models

The core app runs out of the box, and installing these optional models unlocks automatic table detection, neural ball tracking, improved 3D spin coverage, and 3D replays.

**One-command installer (recommended):**

```bash
# Check installed vs missing models
docker compose exec tt-data python scripts/install_models.py --status

# Base pack: table + WASB ball tracker (downloads the 1.2 GB archive once) + spin-v3
docker compose exec tt-data python scripts/install_models.py --base

# Everything, including 3D bodies (non-commercial) and 3D rackets
docker compose exec tt-data python scripts/install_models.py --all
```

*(Without Docker, run `uv run --extra gpu python scripts/install_models.py --base` inside `backend/`. On CPU-only setups — `docker-compose.cpu.yml` or `uv run` without `--extra gpu` — PyTorch-only models are skipped automatically and `spin-v3` still installs.)*

Or install individual models one by one:

| Feature | Model / Project | Disk | Install command (Docker) | Model License |
|---|---|---:|---|---|
| Player finder & pose | YOLO11 (`ultralytics`) | ~120 MB | Auto-downloaded in GPU image | AGPL-3.0 |
| Auto table detection | [Uplifting Table Tennis](https://github.com/KieDani/UpliftingTableTennis) (HRNet) | 1.2 GB* | `docker compose exec tt-data python scripts/install_table.py` *(GPU image)* | GPL-3.0 |
| Neural ball tracking | [Uplifting Table Tennis](https://github.com/KieDani/UpliftingTableTennis) (WASB) | 1.2 GB* | `docker compose exec tt-data python scripts/install_wasb.py` *(GPU image)* | GPL-3.0 |
| 3D player bodies | [Multi-HMR 2](https://github.com/naver/multi-hmr2) (NAVER) | ~8 GB | `docker compose exec tt-data python scripts/install_bodies.py` | **Non-Commercial only** |
| 3D racket refinement | [RacketVision](https://github.com/OrcustD/RacketVision) | ~520 MB | `docker compose exec tt-data python scripts/install_rackets.py` | MIT |
| 3D spin (BiGRU + 2D pose) | TT-data `spin-v3` (GitHub Release) | ~0.9 MB | `docker compose exec tt-data python scripts/install_spin.py` | AGPL-3.0 |

*\* `install_table.py` and `install_wasb.py` share the same 1.2 GB weights zip — you can download it once into `./data/` and pass `/data/weights.zip` as an argument to both scripts. Without Docker, run `uv run --extra gpu python scripts/install_table.py` (or `uv run python scripts/install_bodies.py` / `scripts/install_spin.py`) inside `backend/`. Even without `install_spin.py`, 3D bounce physics already estimates spin out of the box; installing `spin-v3` improves coverage (especially on serves), and the 2D pose model works on CPU too.*

---

## How to Use

1. **Add a match:** Click **Add a match** and paste a YouTube link (a single match or a finished multi-hour tournament live stream), drop an MP4/MOV/WebM file, or enter a local path. TT-data downloads a lightweight 360p preview first.
2. **Choose your match(es):**
   - **Single match video:** Click **Yes, use the whole video**.
   - **Long tournament video:** Pause where you are visible, click **Mark me**, tap your bounding box (or draw one), and repeat once after changing ends. If a teammate wears the same shirt, mark them with **Not me**. Click **Find my matches**, review the detected segments, and click **Save match** to cut only your matches in 1080p.
   - **Fast 3D toggle:** Keep **Fast 3D: rallies only** checked to skip animating dead time between points (almost 2× faster); you can toggle it later in **Settings → 3D**.
3. **Confirm the table (and optional scoreboard):**
   - TT-data proposes the 4 table corners and net automatically — click **Yes, analyse** if it lines up.
   - Optionally mark the 4 corners of a physical flip scoreboard or TV overlay in **Settings → Table and scoreboard** so point winners and game scores are read automatically.
4. **Explore your match:**
   - **Overview:** Match score, key takeaways, full-court ball/miss map (tap any zone to watch those rallies), toughest incoming balls, and stroke summary/review.
   - **Points:** Breakdown by rally length, server, last stroke, and game — tap any number to replay those points back-to-back or click **Download video** to export them as a single MP4 clip.
   - **3D:** Interactive 3D replay synchronized with the video (*Video*, *Your eyes*, *Opponent*, *Top*, *Side*), slow motion, and spin summary.
   - **Trends across matches (home page):** Once you have 2+ analysed matches, open **Trends across matches** on the home screen to filter matches and compare both your hardest incoming ball types and your match-to-match evolution.
   - **Desktop keyboard shortcuts** *(when the player is focused or expanded)*: `Space` / `K` play-pause, `←` / `→` ±2 s, `Shift+←` / `Shift+→` or `[` / `]` previous/next rally, `M` mute, `F` expand, `Esc` exit expanded view.

---

## Practical Notes & Limitations

- **Camera setup:** Works best with a fixed camera behind or at an elevated corner of the table. Slight camera bumps are straightened automatically.
- **Frame rate:** Works at 30 fps (standard YouTube/phone video), though 60 fps improves fast ball tracking. Spin is estimated from 3D flight/bounce physics (plus optional pose kinematics) and stays approximate at 30 fps — 60–120+ fps improves precision further.
- **Processing times (RTX 3060 12 GB, ~15 min match):**
  - Base analysis (ball, bounces, pose, scoreboard, strokes) & stats: **~7–10 min** (runs first for every queued match).
  - 3D replays: **~45–60 min** with **Fast 3D (rallies only)**, or **~1.5–2 h** including between-point walks. Runs in the background automatically.
- **Estimates:** Occluded ball trajectories, stroke types, and winners without a visible scoreboard are estimates (~82% winner accuracy from ball alone without a scoreboard; near-complete when a scoreboard is readable). Any point winner or stroke label can be corrected in 1 tap.
- **YouTube sign-in prompts:** YouTube occasionally asks `yt-dlp` to confirm you're signed in. You can export your own browser cookies (`cookies.txt`, Netscape format) and upload them in **Add a match → Options** (saved locally with `0600` permissions in `data/youtube_cookies.txt`), or pass `TT_YTDLP_COOKIES=/path/to/cookies.txt`.

---

## Development & Tests

Architecture details are documented in [docs/DESIGN.md](docs/DESIGN.md).

```bash
# Backend lint + tests
cd backend && uv run ruff check . && uv run pytest

# Frontend typecheck + production build
cd frontend && npm run typecheck && npm run build
```

---

## License

TT-data is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).

If you want to use TT-data in a proprietary or commercial product without the obligations of AGPL-3.0, please contact the author for a commercial license.

Optional third-party models downloaded via `backend/scripts/` are **not** bundled in this repository and remain subject to their respective licenses (notably **Multi-HMR 2**, which is restricted to **non-commercial use only**).
