# Changelog

All notable changes to **TT-data** are documented here. This project follows [Semantic Versioning](https://semver.org/):
- `0.X.0` — new user-facing features or major pipeline upgrades.
- `0.X.Y` — bug fixes, performance tweaks, and small polish.

## [0.4.2] — 2027-01-02

### Added
- **Offline instant Demo Match (`POST /api/demo`):** one-click «Load demo match» / «Try demo» button in the library that generates a complete, realistic 3-set club match (`2–1`: `11–8`, `8–11`, `11–7`, 56 rallies) in ~4 seconds on CPU with zero internet, GPU, or ML weights required — including playable H.264 + AAC video, tactical priorities, incoming-spin response, 2-page PDF report, and all 56 rallies ready in ball-only 3D.
- **Apple Silicon (macOS) Phase 3 acceleration for 3D workers (PR #5 by `@egze`):** standalone `cuda → mps → cpu` helper (`workers/_device.py`) enabling MPS FP32 inference in `workers/bodies.py` (**3.2×** faster on M4 with LBS skinning & CPU Adam fitting) and `workers/racket_net.py` / `workers/rackets.py` (**12.8×** faster on M4 while keeping `float64` wrist IK on CPU), with 16 GB Mac memory batch caps (`batch=4` / `batch=8`) and Linux/CUDA untouched.
- **Frontend unit test runner (`npm test`, PR #4 by `@albertogomcas`):** lightweight zero-dependency `node --test` suite starting with `frontend/tests/useClip.test.mjs`.

### Fixed
- **Automatic MP4 download on export completion:** fixed a React polling cleanup race in `ExportMatch.tsx` so Reel and Full Match exports immediately show the download button and trigger automatic MP4 download as soon as rendering finishes (no page reload needed), and extended 3D clip blob URL lifetime in `client.ts`.
- **Pause on each rally during manual winner review (PR #4 by `@albertogomcas`):** «Completar» now pauses cleanly at the end of each rally without spilling into the next serve, replays the same rally on Play/seek, and disables navigation while saving.

### Docs
- Rewrote `AGENTS.md` in English for international open-source contributors, standardizing English Conventional Commits, code/docstrings, and GitHub communication.

## [0.4.1] — 2027-01-01

### Added
- **Apple Silicon (macOS) Phase 1 acceleration (PR #2 by `@egze`):** shared `cuda → mps → cpu` PyTorch device helper (`device.py`), native MPS acceleration for WASB ball tracking, YOLO pose, and player finder (FP32 default with exact parity, MPS batch cap at 8 + `torch.mps.empty_cache()` keeping Metal memory comfortable on 16 GB Macs), `/api/health` reporting Apple Silicon MPS, and `h264_videotoolbox` hardware encoding (`codec.py`) across `ingest`, `reel`, and `broadcast` (including `build_3d_rally_video`) with automatic `libx264` fallback. Linux/CUDA behavior remains unchanged.

### Fixed
- **English UI localization (PR #3 by `@egze`):** fixed untranslated backend job progress messages (`JobBar`), match status labels (`Library`, `SegmentList`), split JSX labels (`Calibrator`, `LivePlayer`), singular/plural forms (`ExportMatch`, `Shots`), and added ~30 missing English entries in `en.ts`.

## [0.4.0] — 2026-12-31

### Added
- **Standalone Full-3D Rally Clip Exporter (MP4, 16:9 & 9:16 vertical):** export any rally directly from the **3D** tab (`POST /api/matches/{id}/scenes/{rally}/export`) as a clean 100% 3D ball-only Hawk-Eye video featuring a floating circular `km/h` speed ring above the ball, **Cinematic** (clean 3/4 wide → close-up ball-follow over the net → pull-back), **Clean 3/4**, or **Follow ball** camera choreography, optional `0.55×` slow-motion, optional 3D players, and synced real rally audio.
- **Instant Ball-Only 3D (`plan.json`) & «Ball only / With players» toggle:** ball-only 3D replays now open immediately once `story.json` finishes (even without the 3D body model installed or while bodies are still processing), with a 1-click toggle to show/hide 3D players once ready.
- **Clean Hawk-Eye 3D aesthetic (Web Three.js & MP4 Reels):** replaces the flat teal floor with a deeply blurred, warm vignetted club-video backdrop, detailed matte-blue ITTF table with diagonal metal undercarriage & wheels, translucent fine net mesh with real front/back occlusion, soft Gaussian ball contact shadow on the tabletop, speed-colored gold→orange 3D trajectory ribbons, last 2 subtle ghost arcs, last 4 cyan bounce markers with expanding perspective ripples, and new **Clean 3/4** & **Follow ball** camera views.
- **Sleek studio rim-lit 3D player models:** upgrades 3D player silhouettes in both Three.js and MP4 Bullet-Time zooms to satin graphite bodies with emerald/coral team jerseys, Fresnel contour rim lighting, and grounded foot shadows (`style_3d="players"` by default on Bullet-Time zooms, with a **Ball only** option and **Orbit / Follow** camera selector in *Export & share*).

## [0.3.0] — 2026-12-31

### Added
- **Shareable 2-page PDF match report:** pure-Pillow A4 PDF export matching TT-data's quiet light web aesthetic (editorial score & set header, KPI strip, prioritized focus areas, serve/receive/3rd-ball summary, exact perspective court shot map, incoming-spin response breakdown, and stroke/rally duel bars) with backend anonymization, ES/EN localization, and mobile `navigator.share` / desktop download under *Export & share*.
- **Weekly Personalized Coach (`#/plan`):** aggregates recurring weaknesses across your matches into up to 3 actionable club drills with light-aesthetic animated SVG court diagrams, inline error clip review, practice session logging, `+ Train this` shortcuts directly from match priorities and spin-response notes, and exact Beta-Binomial Before→Now progress tracking (`data/training_plan.json`).
- **Spin Response Analysis («How you answer spin»):** classifies every incoming opponent backspin and topspin ball into *lift/topspin*, *push/chop back*, or *miss* (`net / out / no touch`), computes unique-rally point win rates and forehand/backhand opening counts, surfaces automatic tactical readings with clickable clips, replaces the Page 2 PDF 3×3 heatmap (falling back cleanly when spin isn't available), and tracks backspin opening & miss trends across matches in *Your evolution*.

## [0.2.1] — 2026-12-31

### Added
- **Hawk-Eye ball trail & bounce rings on exported MP4s:** optional glowing 3D-projected ball comet trail (with automatic fallback to WASB 2D detections) and expanding bounce impact rings on the table, enabled by default on Best Rallies Reels and optional on condensed full-match exports.
- **Epic 3D Bullet-Time transition (`show_3d`):** on the climax strike of a highlight reel, seamlessly crossfades out of the exact real camera into the reconstructed 3D arena (full skinned players, rackets, blue table, net, and glowing 3D ball trajectory ribbon), sweeps through a 118° slow-motion camera orbit with a subtle synthesized audio bed, and morphs back into real footage with synced audio — rendered purely in NumPy + OpenCV with zero extra dependencies.

## [0.2.0] — 2026-12-31

### Added
- **Best Rallies Reels (16:9 & 9:16 vertical):** automatically ranks the longest, fastest, and most clutch rallies of a match, lets you preview them in-app, and exports a shareable MP4 reel in landscape (`16:9`) or portrait (`9:16` `1080×1920` with full court centered over a blurred backdrop) with the live match scorebug.
- **Condensed match MP4 export with TV scorebug:** cuts out all dead time into a single continuous match video with a broadcast-style bottom-left scoreboard (editable player names, sets, live point updates, and automatic serve indicator dot).
- **«What to work on first» & Serve / Receive / 3rd Ball tactics:** deterministic tactical breakdown (`opening`) and Bayesian excess-loss priority ranking (`focus` + `strength`) with deduplication, minimum coverage checks, and 1-click clip playback.
- **Automatic initial-side suggestion & «You (start)» badge:** pre-fills your starting side during calibration using saved player references and paints a clickable pill right on your end of the table.

### Performance
- **~3.5–4× faster GPU match analysis:** batched FP16 pose estimation (`BATCH=16`, `960 px`) in a single uniform pass plus `BATCH=16` WASB ball tracking with threaded frame prefetch.
- **~3–4× faster 3D story reconstruction:** multi-process CPU rally solving (`story.prepare`) with LPT scheduling, single-threaded BLAS/OpenCV per worker, exact bit-for-bit parity, and POSIX process-group cleanup.

### Fixed
- **Deciding-set 5-point change of ends:** absorbs the scoreboard mirror flip at 5 points (e.g. `5-4 → 4-4 → 4-5`) without splitting the deciding set.

## [0.1.0] — 2026-12-30

- Initial public release (AGPL-3.0): long-video player finder, automatic table & scoreboard calibration, 2D/3D ball tracking, Spin v3 (physics + BiGRU + pose cascade), cross-match evolution, 1-click clip reel export, interactive Three.js 3D replay (with Fast 3D mode), YouTube `cookies.txt` support, unified model installer, and GPU/CPU Docker setup.
