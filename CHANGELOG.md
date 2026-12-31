# Changelog

All notable changes to **TT-data** are documented here. This project follows [Semantic Versioning](https://semver.org/):
- `0.X.0` — new user-facing features or major pipeline upgrades.
- `0.X.Y` — bug fixes, performance tweaks, and small polish.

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
