"""FastAPI application: sources, player finder, selective extraction and calibration."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from tt_data import device
from tt_data.config import Settings
from tt_data.jobs import JobManager, ProgressCallback
from tt_data.models import (
    BBox,
    CalibrationConfig,
    CalibrationResult,
    CoachPinRequest,
    CoachSessionRequest,
    CreateSourceRequest,
    CreateSourceResponse,
    DetectedPerson,
    Export3DRallyRequest,
    ExportHighlightsRequest,
    ExportMatchRequest,
    ExportPdfRequest,
    ExtractMatchRequest,
    ExtractMatchResponse,
    FindPlayerRequest,
    HealthResponse,
    JobStatus,
    MatchSegment,
    PlayerSegmentCandidate,
    Point2D,
    RallyWinner,
    RecomputeSegmentsRequest,
    ReelRequest,
    RenameMatchRequest,
    ScanResult,
    ScanSample,
    ScoreboardSide,
    SourceVideo,
    StrokeLabel,
    UpdateSegmentsRequest,
    YouTubeCookiesRequest,
)
from tt_data.pipeline import calibration as calib_mod
from tt_data.pipeline import ingest, steady
from tt_data.pipeline import player_finder as pf
from tt_data.pipeline.frames import encode_jpeg, iter_samples, read_frame
from tt_data.storage import Store

logger = logging.getLogger(__name__)

JPEG = "image/jpeg"


def _gpu_info() -> tuple[bool, str | None]:
    return device.gpu_info()


def create_app(
    settings: Settings | None = None, detector: pf.PersonDetector | None = None
) -> FastAPI:
    settings = settings or Settings.from_data_dir()
    store = Store(settings)
    jobs = JobManager(max_workers=2)
    # One match at a time on the GPU, without holding up imports.
    analyses = JobManager(max_workers=1)
    analysis_jobs: dict[str, tuple[str, str]] = {}
    analysis_lock = threading.Lock()
    # The 3D takes long: it waits whenever there is something to analyse.
    builds = JobManager(max_workers=1)
    build_jobs: dict[str, tuple[str, str]] = {}
    untold_matches: set[str] = set()  # their numbers go before the 3D of any other
    exports = JobManager(max_workers=1)
    export_jobs: dict[tuple[str, str], str] = {}
    export_lock = threading.Lock()
    coach_lock = threading.Lock()
    demo_lock = threading.Lock()
    reel_sem = threading.Semaphore(2)
    body_model = settings.data_dir / "tools" / "bodies"  # see scripts/install_bodies.py
    table_model = settings.data_dir / "weights" / "utt-table.pt2"  # see scripts/install_table.py
    table_lock = threading.Lock()
    racket_model = settings.data_dir / "tools" / "rackets"  # see scripts/install_rackets.py
    stopping = threading.Event()
    labels_lock = threading.Lock()
    report_cache: dict[str, tuple[tuple, dict]] = {}
    report_lock = threading.Lock()
    person_detector = detector or pf.PersonDetector(settings.data_dir / "weights" / "yolo11n.pt")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # noqa: ANN202
        shutil.rmtree(settings.data_dir / "tmp_reels", ignore_errors=True)
        _recover_interrupted(store)
        # Finish pending analyses so every prepared match can be watched straight away.
        for match in store.list_matches():
            if match.status == "ready" and match.calibration:
                try:
                    if not start_analysis(match.id):
                        start_scenes(match.id)
                except (HTTPException, OSError):
                    logger.exception("No se pudo analizar %s", match.id)
        yield
        stopping.set()
        exports.shutdown()
        analyses.shutdown()
        builds.shutdown()
        jobs.shutdown()

    app = FastAPI(title="TT-data", version="0.4.1", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store
    app.state.jobs = jobs
    app.state.detector = person_detector

    # --- helpers -----------------------------------------------------------------------

    def get_source_or_404(source_id: str) -> SourceVideo:
        src = store.get_source(source_id)
        if not src:
            raise HTTPException(404, "Vídeo fuente no encontrado")
        return src

    def get_match_or_404(match_id: str) -> MatchSegment:
        match = store.get_match(match_id)
        if not match:
            raise HTTPException(404, "Partido no encontrado")
        return match

    def ready_proxy(source_id: str) -> Path:
        src = get_source_or_404(source_id)
        path = store.source_proxy_path(source_id)
        if not src.proxy_ready or not path.exists():
            raise HTTPException(409, "El proxy todavía no está listo")
        return path

    def ready_match_video(match_id: str) -> Path:
        match = get_match_or_404(match_id)
        path = store.match_video_path(match_id)
        if match.status != "ready" or not path.exists():
            raise HTTPException(409, "El vídeo del partido todavía no está listo")
        return path

    def frame_response(path: Path, t: float, max_width: int | None) -> Response:
        try:
            frame, actual = read_frame(path, t)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"No se pudo leer el frame: {exc}") from exc
        return Response(
            encode_jpeg(frame, max_width=max_width),
            media_type=JPEG,
            headers={"X-Frame-Time": f"{actual:.3f}", "Cache-Control": "max-age=3600"},
        )

    def analysis_input(match_id: str) -> tuple[Path, Path, tuple, float, tuple]:
        path = ready_match_video(match_id)
        match = get_match_or_404(match_id)
        cfg = match.calibration
        if not cfg:
            raise HTTPException(422, "Marca primero la mesa")
        config = (
            tuple((p.x, p.y) for p in cfg.table_corners),
            tuple((p.x, p.y) for p in cfg.scoreboard_corners or []),
            cfg.player_handedness == "right",
        )
        source = store.get_source(match.source_id)
        proxy = store.source_proxy_path(match.source_id) if source else None
        marks = tuple(
            (proxy, m.reference_time_sec, (m.bbox.x1, m.bbox.y1, m.bbox.x2, m.bbox.y2))
            for m in (source.player_references if source and proxy.exists() else [])
            if not m.excluded
        )
        player = (marks, cfg.player_initial_side)
        return path, path.with_name("analysis.json"), config, match.duration_sec, player

    def stored_analysis(match_id: str) -> dict | None:
        from tt_data.pipeline import analysis

        path, dest, config, _, player = analysis_input(match_id)
        return analysis.load(path, dest, config, player)

    def start_analysis(match_id: str) -> JobStatus | None:
        """Queue the analysis unless it is stored or already under way."""
        from tt_data.pipeline import analysis

        path, dest, config, duration, player = analysis_input(match_id)
        if analysis.load(path, dest, config, player):
            return None
        wanted = analysis.signature(path, config)

        def work(progress: ProgressCallback) -> dict:
            def check(value: float) -> None:
                current = store.get_match(match_id)
                if stopping.is_set() or not current or not current.calibration:
                    raise analysis.Cancelled("Análisis cancelado")
                if analysis.signature(path, analysis_input(match_id)[2]) != wanted:
                    raise analysis.Cancelled("La mesa ha cambiado")
                progress(value, "Analizando el partido")

            check(0)
            weights = settings.data_dir / "weights"
            result = analysis.run(path, dest, weights, config, duration, check, player)
            start_scenes(match_id)
            return {"rallies": len(result["rallies"])}

        with analysis_lock:
            job_id, made_for = analysis_jobs.get(match_id, ("", ""))
            job = analyses.get(job_id)
            if job and made_for == wanted and job.status in ("queued", "running"):
                return job
            job = analyses.submit("analysis", work, "En cola: hay otro partido analizándose")
            analysis_jobs[match_id] = (job.job_id, wanted)
            return job

    def analysing() -> bool:
        with analysis_lock:
            states = [analyses.get(job_id) for job_id, _ in analysis_jobs.values()]
        return any(job and job.status in ("queued", "running") for job in states)

    def scenes_input(match_id: str) -> tuple[Path, dict] | None:
        """Folder of the 3D rallies and what they are made from, None before the analysis."""
        from tt_data.pipeline import analysis, scenes, story

        data = stored_analysis(match_id)
        if not data:
            return None
        path, dest, config, _, _ = analysis_input(match_id)
        cfg = get_match_or_404(match_id).calibration
        posts = [(p.x, p.y) for p in cfg.net_posts or []]
        folder = dest.with_name("scenes")
        told = story.signature(data["signature"], posts)
        return folder, dict(
            folder=str(folder),
            match=str(dest.parent),
            story=told,
            points=analysis.read_points(dest, board_left(match_id)),
            video=str(path),
            corners=config[0],
            posts=posts,
            hand=cfg.player_handedness,
            signature=scenes.signature(told),
        )

    def not_points(match_id: str) -> set[int]:
        """Rallies that are not points, such as the warm-up."""
        from tt_data.pipeline import analysis, report

        winners = analysis.read_points(analysis_input(match_id)[1], "far")["winners"]
        return report.not_points(stored_analysis(match_id), winners)

    def scenes_pending(match_id: str, folder: Path, signature: str) -> list[int] | None:
        """What is still to be done, None if not even the plan is ready."""
        from tt_data.pipeline import scenes

        index = scenes.read(folder, signature)
        if not index or not scenes.spun(index):
            return None
        match = store.get_match(match_id)
        include_gaps = match.scenes_gaps if match else True
        return scenes.pending(folder, index, not_points(match_id), include_gaps=include_gaps)

    def loose_rackets(folder: Path) -> list[int]:
        """Finished rallies whose rackets can still be corrected with the video."""
        from tt_data.pipeline import scenes

        return scenes.loose(folder) if (racket_model / "ready").exists() else []

    def start_scenes(match_id: str) -> JobStatus | None:
        """Queue the stories of the rallies and, if the body model is installed, their 3D."""
        from tt_data import worker
        from tt_data.pipeline import scenes as scenes_mod
        from tt_data.pipeline import story

        given = scenes_input(match_id)
        if not given:
            return None
        folder, config = given
        wanted = config["signature"]
        full = (body_model / "ready").exists()

        def untold() -> bool:
            return story.read(folder.parent, config["story"]) is None

        def planned() -> bool:
            return scenes_pending(match_id, folder, wanted) is not None

        def drawn() -> bool:
            left = scenes_pending(match_id, folder, wanted)
            return left == [] and not loose_rackets(folder)

        if not untold() and (drawn() if full else planned()):
            return None

        def check() -> None:
            current = store.get_match(match_id)
            if stopping.is_set() or not current or not current.calibration:
                raise worker.Stopped("3D cancelado")
            now = scenes_input(match_id)
            if not now or now[1]["signature"] != wanted:
                raise worker.Stopped("El partido ha cambiado")

        def urgent() -> bool:
            return analysing() or bool(untold_matches - {match_id})

        def later() -> dict:
            """Back to the end of the queue."""
            with analysis_lock:
                build_jobs[match_id] = (builds.submit("scenes", work, "En cola").job_id, wanted)
            return {}

        def work(progress: ProgressCallback) -> dict:
            try:
                return advance(progress)
            finally:
                untold_matches.discard(match_id)

        def advance(progress: ProgressCallback) -> dict:
            while True:
                while analysing():
                    progress(0, "En pausa: hay un partido analizándose")
                    check()
                    stopping.wait(2)
                check()
                if untold():
                    command = worker.teller(folder.parent, config)
                    with suppress(worker.Postponed):
                        worker.run(command, check, analysing, progress, message="Siguiendo la bola")
                    continue
                if untold_matches - {match_id}:
                    return later()
                left = scenes_pending(match_id, folder, wanted)
                if not full and left is not None:
                    return {}
                rackets = loose_rackets(folder) if full else []
                if left == [] and not rackets:
                    return {}
                match = store.get_match(match_id)
                started_gaps = match.scenes_gaps if match else True
                running_gaps = bool(left and any(n >= scenes_mod.GAP for n in left))

                def pause_or_changed(
                    expected: bool = started_gaps, has_gaps: bool = running_gaps
                ) -> bool:
                    if urgent():
                        return True
                    current = store.get_match(match_id)
                    if not current or current.scenes_gaps == expected:
                        return False
                    return has_gaps and not current.scenes_gaps

                try:
                    if left is None:
                        command = worker.planner(folder, config)
                    elif left:
                        command = worker.bodies(body_model, folder, left)
                    else:
                        command = worker.rackets(body_model, racket_model, folder, rackets)
                    worker.run(command, check, pause_or_changed, progress)
                except worker.Postponed:
                    continue

        with analysis_lock:
            job_id, made_for = build_jobs.get(match_id, ("", ""))
            job = builds.get(job_id)
            if job and made_for == wanted and job.status in ("queued", "running"):
                return job
            if untold():
                untold_matches.add(match_id)
            job = builds.submit("scenes", work, "En cola")
            build_jobs[match_id] = (job.job_id, wanted)
            return job

    # --- health / jobs -----------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        gpu, name = _gpu_info()
        return HealthResponse(
            gpu_available=gpu, gpu_name=name, person_detector=person_detector.available
        )

    @app.get("/api/settings/youtube-cookies")
    def get_youtube_cookies() -> dict:
        path, source = ingest.cookies_status(settings.data_dir)
        return dict(configured=path is not None, source=source)

    @app.put("/api/settings/youtube-cookies")
    def put_youtube_cookies(req: YouTubeCookiesRequest) -> dict:
        try:
            ingest.save_cookies_file(settings.data_dir, req.content)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        path, source = ingest.cookies_status(settings.data_dir)
        return dict(configured=path is not None, source=source)

    @app.delete("/api/settings/youtube-cookies")
    def delete_youtube_cookies() -> dict:
        ingest.delete_cookies_file(settings.data_dir)
        path, source = ingest.cookies_status(settings.data_dir)
        return dict(configured=path is not None, source=source)

    @app.get("/api/jobs/{job_id}", response_model=JobStatus)
    def get_job(job_id: str) -> JobStatus:
        job = jobs.get(job_id) or analyses.get(job_id) or exports.get(job_id)
        if not job:
            raise HTTPException(404, "Trabajo no encontrado")
        return job

    @app.post("/api/demo", response_model=MatchSegment)
    def create_demo_match() -> MatchSegment:
        """Create or return the instant offline demo match (stats, spin, 3D & PDF)."""
        from tt_data.pipeline import demo as demo_mod

        with demo_lock:
            try:
                match = demo_mod.ensure_demo_match(store)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to prepare demo match", exc_info=True)
                raise HTTPException(500, "No se pudo preparar el partido de demo") from exc
        with report_lock:
            report_cache.pop(match.id, None)
        return match

    # --- sources -----------------------------------------------------------------------

    @app.get("/api/sources", response_model=list[SourceVideo])
    def list_sources() -> list[SourceVideo]:
        return store.list_sources()

    @app.post("/api/sources", response_model=CreateSourceResponse, status_code=201)
    def create_source(req: CreateSourceRequest) -> CreateSourceResponse:
        value = req.url.strip()
        source_id = uuid.uuid4().hex[:10]
        if ingest.is_youtube_url(value):
            source = SourceVideo(
                id=source_id, kind="youtube", url=value, title=value, duration_sec=0
            )
        else:
            local = Path(value).expanduser()
            if not local.is_file():
                raise HTTPException(400, "Ni URL de YouTube ni fichero local existente")
            source = SourceVideo(
                id=source_id,
                kind="local",
                url=str(local.resolve()),
                title=local.name,
                duration_sec=0,
            )
        store.upsert_source(source)
        job = jobs.submit("import", lambda p: _import_source(store, source_id, req.proxy_height, p))
        return CreateSourceResponse(source=source, job=job)

    @app.post("/api/upload", status_code=201)
    async def upload(request: Request, name: str = Query(max_length=255)) -> CreateSourceResponse:
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Envía un archivo de vídeo")
        suffix = Path(name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".webm", ".m4v"}:
            raise HTTPException(415, "Elige un vídeo MP4, MOV, M4V o WebM")
        sid = uuid.uuid4().hex[:10]
        target = store.source_dir(sid) / ("original" + suffix)
        size = 0
        try:
            with target.open("xb") as out:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 8 * 1024**3:
                        raise HTTPException(413, "El vídeo supera 8 GB")
                    out.write(chunk)
            if not size:
                raise HTTPException(422, "Vídeo vacío")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        source = SourceVideo(
            id=sid, kind="local", url=str(target), title=Path(name).name, duration_sec=0
        )
        store.upsert_source(source)
        job = jobs.submit("import", lambda p: _import_source(store, sid, 360, p))
        return CreateSourceResponse(source=source, job=job)

    @app.get("/api/sources/{source_id}", response_model=SourceVideo)
    def get_source(source_id: str) -> SourceVideo:
        return get_source_or_404(source_id)

    @app.delete("/api/sources/{source_id}", status_code=204)
    def delete_source(source_id: str) -> Response:
        if not store.delete_source(source_id):
            raise HTTPException(404, "Vídeo fuente no encontrado")
        return Response(status_code=204)

    @app.get("/api/sources/{source_id}/proxy")
    def source_proxy(source_id: str) -> FileResponse:
        return FileResponse(ready_proxy(source_id), media_type="video/mp4")

    @app.get("/api/sources/{source_id}/frame")
    def source_frame(
        source_id: str,
        t: Annotated[float, Query(ge=0)] = 0.0,
        w: Annotated[int | None, Query(ge=64, le=3840)] = None,
    ) -> Response:
        return frame_response(ready_proxy(source_id), t, w)

    @app.get("/api/sources/{source_id}/people", response_model=list[DetectedPerson])
    def source_people(
        source_id: str, t: Annotated[float, Query(ge=0)] = 0.0
    ) -> list[DetectedPerson]:
        """People detected on a proxy frame, so the user can click the player instead of drawing."""
        if not person_detector.available:
            return []
        frame, _ = read_frame(ready_proxy(source_id), t)
        h, w = frame.shape[:2]
        people = [
            DetectedPerson(bbox=BBox.from_px(box, w, h), confidence=conf)
            for box, conf in person_detector.detect_scored(frame)
        ]
        return sorted(people, key=lambda p: -p.confidence)

    @app.post("/api/sources/{source_id}/find-player", response_model=JobStatus, status_code=202)
    def find_player(source_id: str, req: FindPlayerRequest) -> JobStatus:
        ready_proxy(source_id)

        def mark(src: SourceVideo) -> None:
            src.player_references = list(req.references)
            src.player_handedness = req.handedness

        store.update_source(source_id, mark)
        return jobs.submit(
            "find-player", lambda p: _find_player(store, person_detector, source_id, req, p)
        )

    @app.get("/api/sources/{source_id}/scan", response_model=ScanResult)
    def get_scan(source_id: str) -> ScanResult:
        get_source_or_404(source_id)
        path = store.source_scan_path(source_id)
        if not path.exists():
            raise HTTPException(404, "Todavía no se ha buscado al jugador en este vídeo")
        return ScanResult.model_validate_json(path.read_text(encoding="utf-8"))

    @app.post("/api/sources/{source_id}/segments/recompute", response_model=SourceVideo)
    def recompute_segments(source_id: str, req: RecomputeSegmentsRequest) -> SourceVideo:
        scan = get_scan(source_id)
        src = get_source_or_404(source_id)
        segments = _segments_from_scan(
            scan, src, req.similarity_threshold, req.merge_gap_sec, req.min_segment_sec
        )
        # Keep intervals the user already turned into matches.
        kept = [s for s in src.detected_segments if s.match_id]

        def apply(s: SourceVideo) -> None:
            s.detected_segments = kept + segments
            s.scan_params = (s.scan_params or {}) | req.model_dump()

        return store.update_source(source_id, apply)  # type: ignore[return-value]

    @app.put("/api/sources/{source_id}/segments", response_model=SourceVideo)
    def update_segments(source_id: str, req: UpdateSegmentsRequest) -> SourceVideo:
        src = get_source_or_404(source_id)
        for seg in req.segments:
            if src.duration_sec and seg.end_sec > src.duration_sec + 1:
                raise HTTPException(422, f"El tramo {seg.id} termina después del final del vídeo")

        def apply(s: SourceVideo) -> None:
            s.detected_segments = sorted(req.segments, key=lambda x: x.start_sec)

        return store.update_source(source_id, apply)  # type: ignore[return-value]

    # --- matches -----------------------------------------------------------------------

    @app.get("/api/matches", response_model=list[MatchSegment])
    def list_matches(source_id: str | None = None) -> list[MatchSegment]:
        items = store.list_matches()
        return [m for m in items if source_id is None or m.source_id == source_id]

    @app.post("/api/matches", response_model=ExtractMatchResponse, status_code=201)
    def extract_match(req: ExtractMatchRequest) -> ExtractMatchResponse:
        src = get_source_or_404(req.source_id)
        if src.duration_sec and req.end_sec > src.duration_sec + 1:
            raise HTTPException(422, "El tramo termina después del final del vídeo")
        match = MatchSegment(
            id=uuid.uuid4().hex[:10],
            source_id=src.id,
            segment_id=req.segment_id,
            name=req.name,
            start_sec=req.start_sec,
            end_sec=min(req.end_sec, src.duration_sec) if src.duration_sec else req.end_sec,
            duration_sec=req.end_sec - req.start_sec,
            max_height=req.max_height,
            handedness=req.handedness,
            scenes_gaps=req.scenes_gaps,
            player_reference=req.player_reference,
        )
        store.upsert_match(match)
        if req.segment_id:

            def link(s: SourceVideo) -> None:
                for seg in s.detected_segments:
                    if seg.id == req.segment_id:
                        seg.match_id = match.id
                        seg.review = "accepted"

            store.update_source(src.id, link)
        job = jobs.submit("extract", lambda p: _extract_match(store, match.id, req.precise_cuts, p))
        return ExtractMatchResponse(match=match, job=job)

    @app.get("/api/matches/{match_id}", response_model=MatchSegment)
    def get_match(match_id: str) -> MatchSegment:
        return get_match_or_404(match_id)

    @app.patch("/api/matches/{match_id}", response_model=MatchSegment)
    def rename_match(match_id: str, req: RenameMatchRequest) -> MatchSegment:
        before = get_match_or_404(match_id)

        def update(match: MatchSegment) -> None:
            if req.name is not None:
                match.name = req.name
            if req.scenes_gaps is not None:
                match.scenes_gaps = req.scenes_gaps

        updated = store.update_match(match_id, update) or get_match_or_404(match_id)
        if (
            req.scenes_gaps is not None
            and req.scenes_gaps != before.scenes_gaps
            and updated.status == "ready"
            and updated.calibration
        ):
            start_scenes(match_id)
        return updated

    @app.delete("/api/matches/{match_id}", status_code=204)
    def delete_match(match_id: str) -> Response:
        match = get_match_or_404(match_id)
        store.delete_match(match_id)
        with report_lock:
            report_cache.pop(match_id, None)

        def unlink(s: SourceVideo) -> None:
            for seg in s.detected_segments:
                if seg.match_id == match_id:
                    seg.match_id = None

        store.update_source(match.source_id, unlink)
        return Response(status_code=204)

    @app.get("/api/matches/{match_id}/video")
    def match_video(match_id: str) -> FileResponse:
        return FileResponse(ready_match_video(match_id), media_type="video/mp4")

    @app.post("/api/matches/{match_id}/reel")
    def export_reel(match_id: str, req: ReelRequest) -> FileResponse:
        """Cut and concatenate selected rallies into a shareable MP4 highlight reel."""
        from tt_data.pipeline import reel

        video = ready_match_video(match_id)
        if not reel_sem.acquire(timeout=1.0):
            raise HTTPException(
                429, "Ya se están preparando otros vídeos. Espera unos segundos."
            )
        reel_root = settings.data_dir / "tmp_reels"
        reel_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="tt-reel-", dir=reel_root))
        out_path = tmp_dir / "reel.mp4"
        try:
            reel.build_reel(
                video,
                [(c.start_sec, c.end_sec) for c in req.clips],
                out_path,
            )
        except ValueError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.warning("Reel export failed for match %s", match_id, exc_info=True)
            raise HTTPException(500, "No se pudo generar el vídeo") from exc
        finally:
            reel_sem.release()
        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=reel.safe_filename(req.title),
            background=BackgroundTask(shutil.rmtree, tmp_dir, True),
        )

    def _load_trail_overlays(
        match_id: str, rep: dict, video: Path, match: MatchSegment
    ) -> dict | None:
        from tt_data.pipeline import broadcast, overlay, story

        data = stored_analysis(match_id)
        if not data:
            return None
        told = None
        given = scenes_input(match_id)
        if given:
            folder, config = given
            told = story.read(folder.parent, config["story"])
        raw_trail = data.get("trail")
        if told is None and not raw_trail and not rep.get("shots"):
            return None
        if match.width and match.height:
            width, height = match.width, match.height
        else:
            width, height, _, _ = broadcast._probe_video(video)
        return overlay.build_rally_overlays(
            rep,
            told=told,
            sides=data.get("sides"),
            raw_trail=raw_trail,
            width=width,
            height=height,
        )

    @app.post("/api/matches/{match_id}/export", response_model=JobStatus)
    def start_export_match(match_id: str, req: ExportMatchRequest) -> JobStatus:
        """Build a condensed match MP4 (rallies only) with an optional live TV scorebug."""
        from tt_data.pipeline import broadcast

        video = ready_match_video(match_id)
        match = get_match_or_404(match_id)
        rep = report_of(match_id)
        try:
            broadcast.timeline_of(rep, match.duration_sec or 0.0, show_score=req.show_score)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        dest = store.match_dir(match_id) / "export.mp4"
        tmp_root = settings.data_dir / "tmp_reels"
        filename = broadcast.export_filename(match.name)
        player_name = req.player_name.strip() or "Tú"
        rival_name = req.rival_name.strip() or "Rival"

        def work(progress: ProgressCallback) -> dict:
            def check_cancelled() -> None:
                if stopping.is_set() or not store.get_match(match_id):
                    raise RuntimeError("Exportación cancelada")

            overlays = None
            if req.show_trail:
                try:
                    overlays = _load_trail_overlays(match_id, rep, video, match)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not load trail overlays for %s", match_id, exc_info=True)

            scenes_dir = store.match_dir(match_id) / "scenes" if req.show_3d else None
            meta = broadcast.build_match_video(
                video,
                rep,
                dest,
                player_name=player_name,
                rival_name=rival_name,
                show_score=req.show_score,
                show_trail=req.show_trail,
                show_3d=req.show_3d,
                style_3d=req.style_3d,
                camera_3d=req.camera_3d,
                overlays=overlays,
                scenes_dir=scenes_dir,
                progress=progress,
                check_cancelled=check_cancelled,
                tmp_root=tmp_root,
            )
            return meta | dict(filename=filename)

        with export_lock:
            existing_id = export_jobs.get((match_id, "full"))
            existing = exports.get(existing_id) if existing_id else None
            if existing and existing.status in ("queued", "running"):
                return existing
            dest.unlink(missing_ok=True)
            job = exports.submit("export", work, "En cola para exportar el partido")
            export_jobs[(match_id, "full")] = job.job_id
            return job

    @app.get("/api/matches/{match_id}/export/status")
    def export_match_status(match_id: str) -> dict:
        from tt_data.pipeline import broadcast

        match = get_match_or_404(match_id)
        dest = store.match_dir(match_id) / "export.mp4"
        with export_lock:
            job_id = export_jobs.get((match_id, "full"))
            job = exports.get(job_id) if job_id else None
        ready = dest.is_file()
        return dict(
            job=job.model_dump() if job else None,
            ready=ready,
            filename=broadcast.export_filename(match.name) if ready else None,
            size_bytes=dest.stat().st_size if ready else None,
        )

    @app.get("/api/matches/{match_id}/export")
    def download_export_match(match_id: str) -> FileResponse:
        from tt_data.pipeline import broadcast

        match = get_match_or_404(match_id)
        dest = store.match_dir(match_id) / "export.mp4"
        if not dest.is_file():
            raise HTTPException(404, "Todavía no se ha generado el vídeo editado")
        return FileResponse(
            dest,
            media_type="video/mp4",
            filename=broadcast.export_filename(match.name),
        )

    @app.get("/api/matches/{match_id}/highlights/preview")
    def preview_highlights(
        match_id: str,
        top_n: Annotated[int, Query(ge=3, le=20)] = 8,
        only_won: bool = True,
    ) -> dict:
        from tt_data.pipeline import broadcast

        match = get_match_or_404(match_id)
        rep = report_of(match_id)
        try:
            items = broadcast.rank_best_rallies(
                rep, top_n=top_n, only_won=only_won, duration=match.duration_sec or 0.0
            )
        except ValueError:
            items = []
        return dict(
            items=items,
            duration_sec=round(sum(it["duration_sec"] for it in items), 1),
        )

    @app.post("/api/matches/{match_id}/highlights/export", response_model=JobStatus)
    def start_export_highlights(match_id: str, req: ExportHighlightsRequest) -> JobStatus:
        """Build a short best-rallies reel (16:9 or 9:16 vertical) with optional TV scorebug."""
        from tt_data.pipeline import broadcast

        video = ready_match_video(match_id)
        match = get_match_or_404(match_id)
        rep = report_of(match_id)
        try:
            ranked = broadcast.rank_best_rallies(
                rep, top_n=req.top_n, only_won=req.only_won, duration=match.duration_sec or 0.0
            )
            if not ranked:
                raise ValueError("No hay jugadas válidas para exportar")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        dest = store.match_dir(match_id) / "highlights.mp4"
        tmp_root = settings.data_dir / "tmp_reels"
        filename = broadcast.highlights_filename(match.name, vertical=req.vertical)
        player_name = req.player_name.strip() or "Tú"
        rival_name = req.rival_name.strip() or "Rival"

        def work(progress: ProgressCallback) -> dict:
            def check_cancelled() -> None:
                if stopping.is_set() or not store.get_match(match_id):
                    raise RuntimeError("Exportación cancelada")

            overlays = None
            if req.show_trail:
                try:
                    overlays = _load_trail_overlays(match_id, rep, video, match)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not load trail overlays for %s", match_id, exc_info=True)

            scenes_dir = store.match_dir(match_id) / "scenes" if req.show_3d else None
            meta = broadcast.build_highlights_video(
                video,
                rep,
                dest,
                top_n=req.top_n,
                only_won=req.only_won,
                player_name=player_name,
                rival_name=rival_name,
                show_score=req.show_score,
                vertical=req.vertical,
                show_trail=req.show_trail,
                show_3d=req.show_3d,
                style_3d=req.style_3d,
                camera_3d=req.camera_3d,
                overlays=overlays,
                scenes_dir=scenes_dir,
                progress=progress,
                check_cancelled=check_cancelled,
                tmp_root=tmp_root,
            )
            return meta | dict(filename=filename)

        with export_lock:
            existing_id = export_jobs.get((match_id, "highlights"))
            existing = exports.get(existing_id) if existing_id else None
            if existing and existing.status in ("queued", "running"):
                return existing
            dest.unlink(missing_ok=True)
            job = exports.submit("highlights", work, "En cola para crear el reel")
            export_jobs[(match_id, "highlights")] = job.job_id
            return job

    @app.get("/api/matches/{match_id}/highlights/status")
    def export_highlights_status(match_id: str) -> dict:
        from tt_data.pipeline import broadcast

        match = get_match_or_404(match_id)
        dest = store.match_dir(match_id) / "highlights.mp4"
        with export_lock:
            job_id = export_jobs.get((match_id, "highlights"))
            job = exports.get(job_id) if job_id else None
        ready = dest.is_file()
        filename = (
            broadcast.highlights_filename(match.name, vertical=broadcast.is_vertical_mp4(dest))
            if ready
            else None
        )
        return dict(
            job=job.model_dump() if job else None,
            ready=ready,
            filename=filename,
            size_bytes=dest.stat().st_size if ready else None,
        )

    @app.get("/api/matches/{match_id}/highlights/download")
    def download_export_highlights(match_id: str) -> FileResponse:
        from tt_data.pipeline import broadcast

        match = get_match_or_404(match_id)
        dest = store.match_dir(match_id) / "highlights.mp4"
        if not dest.is_file():
            raise HTTPException(404, "Todavía no se ha generado el reel de mejores jugadas")
        return FileResponse(
            dest,
            media_type="video/mp4",
            filename=broadcast.highlights_filename(
                match.name, vertical=broadcast.is_vertical_mp4(dest)
            ),
        )

    @app.get("/api/matches/{match_id}/frame")
    def match_frame(
        match_id: str,
        t: Annotated[float, Query(ge=0)] = 0.0,
        w: Annotated[int | None, Query(ge=64, le=3840)] = None,
    ) -> Response:
        return frame_response(ready_match_video(match_id), t, w)

    @app.get("/api/matches/{match_id}/table")
    def find_table(match_id: str) -> dict:
        """Where the table seems to be, or nothing if it has to be marked by hand."""
        from tt_data.pipeline import strokes, table

        path = ready_match_video(match_id)
        match = get_match_or_404(match_id)
        kept = path.with_name("table.json")
        with table_lock:
            if kept.is_file():
                payload = json.loads(kept.read_text(encoding="utf-8"))
            else:
                try:
                    found = table.search(path, table.looker(table_model))
                except table.Unavailable:
                    return dict(found=None)
                payload = dict(found=found)
                kept.write_text(json.dumps(payload), encoding="utf-8")
        found = payload.get("found")
        if found and found.get("corners"):
            source = store.get_source(match.source_id)
            proxy = store.source_proxy_path(match.source_id) if source else None
            refs = tuple(
                (proxy, m.reference_time_sec, (m.bbox.x1, m.bbox.y1, m.bbox.x2, m.bbox.y2))
                for m in (source.player_references if source and proxy and proxy.exists() else [])
                if not m.excluded
            )
            if refs:
                try:
                    side = strokes.guess_initial_side(
                        path,
                        found["corners"],
                        refs,
                        settings.data_dir / "weights",
                        match.duration_sec,
                    )
                except Exception:  # noqa: BLE001
                    logger.warning("Could not guess initial side for match %s", match_id)
                    side = None
                if side:
                    return dict(payload, player_side=side)
        return payload

    @app.put("/api/matches/{match_id}/calibration", response_model=CalibrationResult)
    def save_calibration(match_id: str, cfg: CalibrationConfig) -> CalibrationResult:
        match = get_match_or_404(match_id)
        width, height = match.width or 1920, match.height or 1080
        result = _calibration_result(cfg, width, height)
        ordered = [Point2D(x=p.x, y=p.y) for p in result.table_corners_ordered]
        store.set_match_calibration(match_id, cfg.model_copy(update={"table_corners": ordered}))
        if match.status == "ready":
            start_analysis(match_id)
        return result

    @app.post("/api/matches/{match_id}/calibration/preview")
    def calibration_preview(
        match_id: str,
        cfg: Annotated[CalibrationConfig, Body()],
        kind: Literal["table", "overlay", "scoreboard"] = "table",
    ) -> Response:
        path = ready_match_video(match_id)
        frame, _ = read_frame(path, cfg.frame_time_sec)
        h, w = frame.shape[:2]
        try:
            if kind == "scoreboard":
                if not cfg.scoreboard_corners:
                    raise ValueError("Faltan las esquinas del marcador")
                img = calib_mod.rectify_quad(frame, [(p.x, p.y) for p in cfg.scoreboard_corners])
            else:
                corners = calib_mod.clockwise_from_first([(p.x, p.y) for p in cfg.table_corners])
                cal = calib_mod.TableCalibration.from_corners(corners, w, h)
                img = (
                    calib_mod.rectify_table(frame, cal)
                    if kind == "table"
                    else calib_mod.overlay_table(frame, cal)
                )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(encode_jpeg(img, max_width=1280), media_type=JPEG)

    @app.post("/api/matches/{match_id}/scoreboard")
    def scoreboard(match_id: str) -> list[dict]:
        from tt_data.pipeline.scoreboard import scan

        path = ready_match_video(match_id)
        cfg = get_match_or_404(match_id).calibration
        if not cfg or not cfg.scoreboard_corners:
            raise HTTPException(422, "Calibra primero el marcador")
        if data := stored_analysis(match_id):
            return data["scores"]
        try:
            return scan(path, [(p.x, p.y) for p in cfg.scoreboard_corners])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/matches/{match_id}/bounces")
    def bounces(match_id: str, start: float = Query(0, ge=0)) -> list[dict]:
        from tt_data.pipeline import playback, pose

        path = ready_match_video(match_id)
        match = get_match_or_404(match_id)
        if not match.calibration or start >= match.duration_sec:
            raise HTTPException(422, "Calibra la mesa y selecciona un instante del vídeo")
        if data := stored_analysis(match_id):
            return [b for b in data["bounces"] if start <= b["time"] < start + 30]
        corners = [(p.x, p.y) for p in match.calibration.table_corners]
        try:
            weights = settings.data_dir / "weights"
            events, learned = playback.track_ball(
                path, corners, start, start + 30, weights / "utt-wasb.pt2"
            )
            if learned:
                return events
            skeletons = []
            for event in events:
                if not event.get("estimated"):
                    try:
                        image, _ = read_frame(path, event["time"])
                        people = [p["joints"] for p in pose.estimate(image, weights, True)]
                    except (ImportError, OSError, RuntimeError):
                        return events
                    skeletons.append(dict(time=event["time"], people=people))
            return playback.filter_events(events, skeletons)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/matches/{match_id}/pose")
    def pose(match_id: str, t: float = Query(ge=0)) -> list[dict]:
        from tt_data.pipeline.pose import estimate

        path = ready_match_video(match_id)
        match = get_match_or_404(match_id)
        if t >= match.duration_sec:
            raise HTTPException(422, "Instante fuera del partido")
        image, _ = read_frame(path, t)
        hand = match.calibration.player_handedness if match.calibration else match.handedness
        try:
            return estimate(image, settings.data_dir / "weights", hand == "right")
        except (ImportError, OSError, RuntimeError) as exc:
            raise HTTPException(
                503, "Pose no disponible. Comprueba el extra gpu y los pesos de YOLO."
            ) from exc

    @app.post("/api/matches/{match_id}/analysis")
    def analyse(match_id: str) -> dict:
        """Start the analysis if needed. ``job`` is null once it is ready to watch.

        Of the rallies, only those that are points: they are used to jump from one to the next.
        """
        job = start_analysis(match_id)
        data = None if job else stored_analysis(match_id)
        if not data:
            return {"job": job, "rallies": []}
        start_scenes(match_id)
        others = not_points(match_id)
        return {
            "job": None,
            "rallies": [r for i, r in enumerate(data["rallies"]) if i not in others],
        }

    @app.get("/api/matches/{match_id}/strokes")
    def strokes(match_id: str) -> list[dict]:
        from tt_data.pipeline import analysis

        data = stored_analysis(match_id)
        if not data:
            raise HTTPException(409, "El partido todavía se está analizando")
        return analysis.labelled(data, analysis_input(match_id)[1])

    @app.put("/api/matches/{match_id}/strokes/label", status_code=204)
    def label_stroke(match_id: str, label: StrokeLabel) -> Response:
        from tt_data.pipeline import analysis

        with labels_lock:
            analysis.save_label(analysis_input(match_id)[1], label.model_dump())
        with report_lock:
            report_cache.pop(match_id, None)
        return Response(status_code=204)

    @app.delete("/api/matches/{match_id}/strokes/label", status_code=204)
    def unlabel_stroke(match_id: str, t: float = Query(ge=0)) -> Response:
        from tt_data.pipeline import analysis

        with labels_lock:
            analysis.delete_label(analysis_input(match_id)[1], t)
        with report_lock:
            report_cache.pop(match_id, None)
        return Response(status_code=204)

    def _file_stamp(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def report_of(match_id: str) -> dict:
        from tt_data.pipeline import analysis, report, story
        from tt_data.pipeline import spin as spin_mod

        data = stored_analysis(match_id)
        if not data:
            raise HTTPException(409, "El partido todavía se está analizando")
        match = get_match_or_404(match_id)
        dest = analysis_input(match_id)[1]
        left = board_left(match_id)
        folder, config = scenes_input(match_id)
        story_path = folder.parent / "story.json"
        stamp = (
            data.get("signature"),
            config["story"],
            left,
            _file_stamp(dest),
            _file_stamp(dest.with_name("strokes.json")),
            _file_stamp(story_path),
            _file_stamp(dest.with_name("labels.json")),
            _file_stamp(dest.with_name("points.json")),
            _file_stamp(dest.with_name("spins.json")),
        )
        with report_lock:
            cached = report_cache.get(match_id)
        if cached and cached[0] == stamp:
            made = cached[1]
            has_story = stamp[5] is not None and made["shots"] is not None
        else:
            points = analysis.read_points(dest, left)
            told = story.read(folder.parent, config["story"])
            spins = None
            if told is not None:
                results = report.outcomes(data, points, told)
                spins = spin_mod.load_or_compute(
                    folder.parent,
                    told,
                    data,
                    results,
                    match.width or 1920,
                    match.height or 1080,
                )
            made = report.build(data, analysis.labelled(data, dest), points, told, spins=spins)
            has_story = told is not None
            stamp = (*stamp[:8], _file_stamp(dest.with_name("spins.json")))
            with report_lock:
                if len(report_cache) >= 16 and match_id not in report_cache:
                    report_cache.pop(next(iter(report_cache)))
                report_cache[match_id] = (stamp, made)
        with analysis_lock:
            job = builds.get(build_jobs.get(match_id, ("", ""))[0])
        busy = not has_story and job and job.status in ("queued", "running")
        return made | dict(following=job.progress if busy else None)

    def board_left(match_id: str) -> str:
        return get_match_or_404(match_id).calibration.scoreboard_left_side

    @app.get("/api/matches/{match_id}/report")
    def get_report(match_id: str) -> dict:
        return report_of(match_id)

    @app.post("/api/matches/{match_id}/report/pdf")
    def export_report_pdf(match_id: str, req: ExportPdfRequest) -> Response:
        """Generate a shareable 2-page A4 PDF summary for coaches and club groups."""
        from tt_data.pipeline import pdf_report

        match = get_match_or_404(match_id)
        rep = report_of(match_id)
        pdf_bytes = pdf_report.build_match_pdf(
            rep,
            match_name=match.name,
            player_name=req.player_name,
            rival_name=req.rival_name,
            anonymize=req.anonymize,
            lang=req.lang,
        )
        fname = pdf_report.pdf_filename(match.name, anonymize=req.anonymize)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.get("/api/trends/balls")
    def ball_trends() -> dict:
        """Received opponent balls and compact evolution stats per match."""
        from tt_data.pipeline import report as report_mod
        from tt_data.pipeline import shots as shots_mod

        items = []
        for match in store.list_matches():
            if match.status != "ready" or not match.calibration:
                continue
            try:
                rep = report_of(match.id)
            except HTTPException:
                continue
            except Exception:  # noqa: BLE001
                logger.warning("Skipping match %s in ball trends", match.id, exc_info=True)
                continue
            balls = shots_mod.faced(rep["shots"]) if rep.get("shots") else []
            stats = report_mod.match_summary(rep)
            if balls or stats["points_total"] > 0:
                items.append(dict(id=match.id, name=match.name, balls=balls, stats=stats))
        return dict(matches=items)

    def _coach_matches() -> list[tuple[str, str, dict]]:
        """Return chronological ``(id, name, report)`` tuples for all analyzed matches."""
        rows: list[tuple[str, str, str, dict]] = []
        for match in store.list_matches():
            if match.status != "ready" or not match.calibration:
                continue
            try:
                rep = report_of(match.id)
            except HTTPException:
                continue
            except Exception:  # noqa: BLE001
                logger.warning("Skipping match %s in coach plan", match.id, exc_info=True)
                continue
            rows.append((match.created_at, match.id, match.name, rep))
        rows.sort(key=lambda r: (r[0], r[1]))
        return [(mid, name, rep) for _, mid, name, rep in rows]

    @app.get("/api/coach/plan")
    def get_coach_plan(lang: Literal["es", "en"] = "es") -> dict:
        from tt_data.pipeline import coach

        matches_rep = _coach_matches()
        plan_path = settings.data_dir / "training_plan.json"
        with coach_lock:
            return coach.build_plan_view(plan_path, matches_rep, lang=lang)

    @app.post("/api/coach/plan/refresh")
    def refresh_coach_plan(lang: Literal["es", "en"] = "es") -> dict:
        from tt_data.pipeline import coach

        matches_rep = _coach_matches()
        plan_path = settings.data_dir / "training_plan.json"
        with coach_lock:
            return coach.build_plan_view(plan_path, matches_rep, refresh=True, lang=lang)

    @app.post("/api/coach/drills/pin")
    def pin_coach_drill(req: CoachPinRequest, lang: Literal["es", "en"] = "es") -> dict:
        from tt_data.pipeline import coach

        matches_rep = _coach_matches()
        plan_path = settings.data_dir / "training_plan.json"
        meta = req.meta.model_dump() if req.meta is not None else None
        with coach_lock:
            try:
                return coach.pin_drill(plan_path, matches_rep, req.pattern_id, meta, lang=lang)
            except coach.PlanFullError as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/coach/drills/{drill_id}")
    def dismiss_coach_drill(drill_id: str, lang: Literal["es", "en"] = "es") -> dict:
        from tt_data.pipeline import coach

        matches_rep = _coach_matches()
        plan_path = settings.data_dir / "training_plan.json"
        with coach_lock:
            try:
                return coach.dismiss_drill(plan_path, matches_rep, drill_id, lang=lang)
            except coach.DrillNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc

    @app.post("/api/coach/drills/{drill_id}/session")
    def log_coach_session(
        drill_id: str, req: CoachSessionRequest, lang: Literal["es", "en"] = "es"
    ) -> dict:
        from tt_data.pipeline import coach

        matches_rep = _coach_matches()
        plan_path = settings.data_dir / "training_plan.json"
        with coach_lock:
            try:
                return coach.log_session(
                    plan_path, matches_rep, drill_id, req.hits, req.total, lang=lang
                )
            except coach.DrillNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc

    @app.put("/api/matches/{match_id}/report/winner")
    def set_winner(match_id: str, body: RallyWinner) -> dict:
        from tt_data.pipeline import analysis

        dest = analysis_input(match_id)[1]
        with labels_lock:
            analysis.save_winner(dest, board_left(match_id), body.time, body.winner)
        with report_lock:
            report_cache.pop(match_id, None)
        return report_of(match_id)

    @app.put("/api/matches/{match_id}/report/side")
    def set_side(match_id: str, body: ScoreboardSide) -> dict:
        from tt_data.pipeline import analysis

        dest = analysis_input(match_id)[1]
        with labels_lock:
            analysis.save_left(dest, body.left)
        with report_lock:
            report_cache.pop(match_id, None)
        return report_of(match_id)

    @app.get("/api/matches/{match_id}/scenes")
    def scenes(match_id: str) -> dict:
        """Rallies in 3D, the ones still to come and why the rest are not possible."""
        from tt_data.pipeline import scenes as scenes_mod

        nothing = dict(
            rallies=[],
            gaps=[],
            spins=[],
            ready=[],
            ball_ready=[],
            bodies_ready=False,
            bodies_installed=False,
            pending=0,
            state="none",
        )
        given = scenes_input(match_id)
        if not given:
            return nothing
        folder, config = given
        installed = (body_model / "ready").exists()
        index = scenes_mod.read(folder, config["signature"])
        with analysis_lock:
            job = builds.get(build_jobs.get(match_id, ("", ""))[0])
        busy = bool(job and job.status in ("queued", "running"))
        state = "working" if busy else "failed" if job and job.status == "failed" else "done"
        if index is None:
            return nothing | dict(
                bodies_installed=installed,
                state="missing" if not installed else state if job else "none",
            )
        others = not_points(match_id)
        include_gaps = get_match_or_404(match_id).scenes_gaps
        left = scenes_mod.pending(folder, index, others, include_gaps=include_gaps)
        ready = sorted(scenes_mod.finished(folder))
        ball_ready = scenes_mod.ball_ready(index)
        bodies_ready = (folder / "bodies.json").is_file()
        rallies = [r | dict(point=r["rally"] not in others) for r in index["rallies"]]
        return dict(
            rallies=rallies,
            gaps=index["gaps"],
            spins=index.get("spins", {}).get("strokes", []),
            ready=ready,
            ball_ready=ball_ready,
            bodies_ready=bodies_ready,
            bodies_installed=installed,
            pending=len(left) if installed else 0,
            state=state,
        )

    def scene_file(match_id: str, name: str) -> FileResponse:
        file = analysis_input(match_id)[1].with_name("scenes") / f"{name}.json"
        if not file.is_file():
            raise HTTPException(404, "Esa jugada no está en 3D")
        return FileResponse(file, media_type="application/json")

    @app.get("/api/matches/{match_id}/scenes/bodies")
    def scene_bodies(match_id: str) -> FileResponse:
        return scene_file(match_id, "bodies")

    @app.get("/api/matches/{match_id}/scenes/{rally}")
    def scene(match_id: str, rally: int):
        from tt_data.pipeline import scenes as scenes_mod

        folder = analysis_input(match_id)[1].with_name("scenes")
        file = folder / f"{rally}.json"
        if file.is_file():
            return FileResponse(file, media_type="application/json")
        ball = scenes_mod.ball_scene(folder, rally)
        if ball is not None:
            return ball
        raise HTTPException(404, "Esa jugada no está en 3D")

    @app.post("/api/matches/{match_id}/scenes/{rally}/export")
    def export_3d_rally(match_id: str, rally: int, req: Export3DRallyRequest) -> FileResponse:
        """Render a full standalone 3D Hawk-Eye MP4 clip of one rally (with optional km/h ring)."""
        from tt_data.pipeline import broadcast

        match = get_match_or_404(match_id)
        video = ready_match_video(match_id)
        scenes_dir = store.match_dir(match_id) / "scenes"
        if not scenes_dir.is_dir():
            raise HTTPException(404, "Esa jugada no está en 3D")
        if not reel_sem.acquire(timeout=1.0):
            raise HTTPException(
                429, "Ya se están preparando otros vídeos. Espera unos segundos."
            )
        reel_root = settings.data_dir / "tmp_reels"
        reel_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="tt-3dclip-", dir=reel_root))
        out_path = tmp_dir / "rally_3d.mp4"
        try:
            broadcast.build_3d_rally_video(
                video,
                scenes_dir,
                rally,
                out_path,
                vertical=req.vertical,
                camera_mode=req.camera_mode,
                show_speed=req.show_speed,
                slow_mo=req.slow_mo,
                include_players=req.include_players,
                tmp_root=reel_root,
            )
        except ValueError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise HTTPException(404, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.warning(
                "3D rally clip export failed for %s rally %s", match_id, rally, exc_info=True
            )
            raise HTTPException(500, "No se pudo generar el vídeo") from exc
        finally:
            reel_sem.release()
        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=broadcast.rally_3d_filename(match.name, rally, vertical=req.vertical),
            background=BackgroundTask(shutil.rmtree, tmp_dir, True),
        )

    @app.get("/api/matches/{match_id}/playback")
    def playback(match_id: str, block: int = Query(ge=0)) -> dict:
        from tt_data.pipeline import analysis

        data = stored_analysis(match_id)
        if not data:
            raise HTTPException(409, "El partido todavía se está analizando")
        data = data | {"strokes": analysis.labelled(data, analysis_input(match_id)[1])}
        return analysis.window(data, block * analysis.BLOCK)

    @app.get("/api/matches/{item_id}/video/inline")
    @app.get("/api/sources/{item_id}/proxy/inline")
    def inline_media(request: Request, item_id: str, second: int | None = Query(None, ge=0)):
        from tt_data.pipeline import inline

        path = (
            ready_proxy(item_id)
            if request.url.path.startswith("/api/sources/")
            else ready_match_video(item_id)
        )
        if second is None:
            return FileResponse(inline.audio(path), media_type="audio/mp4")
        try:
            return Response(
                inline.sheet(path, second),
                media_type=JPEG,
                headers={"Cache-Control": "private, max-age=3600"},
            )
        except ValueError as exc:
            raise HTTPException(404, "Fotograma fuera del vídeo") from exc

    # --- static frontend (production build) -------------------------------------------

    dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")

    return app


# --- job bodies ------------------------------------------------------------------------


def _recover_interrupted(store: Store) -> None:
    """Jobs live in memory: anything left running by a previous process has failed."""
    for src in store.list_sources():
        if src.proxy_status in ("pending", "downloading"):

            def fail(s: SourceVideo) -> None:
                s.proxy_status = "failed"
                s.error = "Importación interrumpida (reinicio del servidor)"

            store.update_source(src.id, fail)
    for match in store.list_matches():
        if match.status == "extracting":

            def fail_m(m: MatchSegment) -> None:
                m.status = "failed"
                m.error = "Extracción interrumpida (reinicio del servidor)"

            store.update_match(match.id, fail_m)


def _import_source(
    store: Store, source_id: str, proxy_height: int, progress: ProgressCallback
) -> dict:
    src = store.get_source(source_id)
    assert src is not None
    proxy = store.source_proxy_path(source_id)
    try:
        store.update_source(source_id, lambda s: setattr(s, "proxy_status", "downloading"))
        if src.kind == "youtube":
            cookiefile, _ = ingest.cookies_status(store.settings.data_dir)
            progress(0.02, "Leyendo metadatos de YouTube")
            meta = ingest.fetch_metadata(src.url, cookiefile=cookiefile)

            def apply_meta(s: SourceVideo) -> None:
                s.url, s.video_id, s.title = meta.url, meta.video_id, meta.title
                s.duration_sec, s.thumbnail_url = meta.duration_sec, meta.thumbnail_url
                s.max_height, s.fps = meta.max_height, meta.fps

            store.update_source(source_id, apply_meta)
            ingest.download_proxy(
                src.url,
                proxy,
                height=proxy_height,
                progress=progress,
                cookiefile=cookiefile,
            )
        else:
            progress(0.05, f"Generando proxy {proxy_height}p del fichero local")
            info = ingest.probe_video(Path(src.url))

            def apply_local(s: SourceVideo) -> None:
                s.duration_sec, s.fps, s.max_height = info.duration_sec, info.fps, info.height

            store.update_source(source_id, apply_local)
            ingest.make_local_proxy(Path(src.url), proxy, height=proxy_height)
        probe = ingest.probe_video(proxy)

        def done(s: SourceVideo) -> None:
            s.proxy_status, s.proxy_ready, s.error = "ready", True, None
            s.proxy_width, s.proxy_height = probe.width, probe.height
            if not s.duration_sec:
                s.duration_sec = probe.duration_sec

        store.update_source(source_id, done)
        return {"source_id": source_id}
    except Exception as exc:
        error = str(exc)

        def failed(s: SourceVideo) -> None:
            s.proxy_status, s.error = "failed", error

        store.update_source(source_id, failed)
        raise


def _segments_from_scan(
    scan: ScanResult, src: SourceVideo, threshold: float, merge_gap: float, min_segment: float
) -> list[PlayerSegmentCandidate]:
    intervals = pf.build_intervals(
        [s.t for s in scan.samples],
        [s.score for s in scan.samples],
        threshold=threshold,
        merge_gap_sec=merge_gap,
        min_segment_sec=min_segment,
        sample_interval_sec=scan.sample_interval_sec,
        duration_sec=src.duration_sec or None,
    )
    return [
        PlayerSegmentCandidate(
            id=uuid.uuid4().hex[:8],
            start_sec=iv.start_sec,
            end_sec=iv.end_sec,
            avg_score=iv.avg_score,
            max_score=iv.max_score,
            sample_count=iv.sample_count,
            thumbnail_time_sec=iv.best_time_sec,
        )
        for iv in intervals
    ]


def _find_player(
    store: Store,
    detector: pf.PersonDetector,
    source_id: str,
    req: FindPlayerRequest,
    progress: ProgressCallback,
) -> dict:
    src = store.get_source(source_id)
    assert src is not None
    proxy = store.source_proxy_path(source_id)
    progress(0.01, "Preparando firma visual del jugador")
    marks = []
    excluded = []
    for ref in req.references:
        frame, _ = read_frame(proxy, ref.reference_time_sec)
        h, w = frame.shape[:2]
        target = excluded if ref.excluded else marks
        target.append((frame, ref.bbox.to_px(w, h)))
    use_detector = detector if detector.available else None
    model = pf.build_model(marks, use_detector, excluded)
    progress(0.03, f"Firma lista ({len(model.positives)} ref., {len(model.negatives)} negativos)")
    results = pf.scan_video(
        iter_samples(proxy, req.sample_interval_sec),
        model,
        use_detector,
        duration_sec=src.duration_sec,
        progress=progress,
    )
    fh, fw = src.proxy_height or 360, src.proxy_width or 640
    scan = ScanResult(
        source_id=source_id,
        sample_interval_sec=req.sample_interval_sec,
        detector="yolo" if use_detector else "sliding-window",
        samples=[
            ScanSample(
                t=round(r.time_sec, 3),
                score=round(r.score, 4),
                bbox=BBox.from_px(r.box, fw, fh) if r.box else None,
            )
            for r in results
        ],
    )
    store.source_scan_path(source_id).write_text(scan.model_dump_json(), encoding="utf-8")
    segments = _segments_from_scan(
        scan, src, req.similarity_threshold, req.merge_gap_sec, req.min_segment_sec
    )
    kept = [s for s in src.detected_segments if s.match_id]

    def apply(s: SourceVideo) -> None:
        s.detected_segments = kept + segments
        s.scan_params = req.model_dump(exclude={"references"})

    store.update_source(source_id, apply)
    return {"segments": len(segments), "samples": len(results), "detector": scan.detector}


def _extract_match(
    store: Store, match_id: str, precise_cuts: bool, progress: ProgressCallback
) -> dict:
    match = store.get_match(match_id)
    assert match is not None
    src = store.get_source(match.source_id)
    assert src is not None
    dest = store.match_video_path(match_id)
    try:
        if src.kind == "youtube":
            cookiefile, _ = ingest.cookies_status(store.settings.data_dir)
            ingest.download_section(
                src.url,
                dest,
                match.start_sec,
                match.end_sec,
                max_height=match.max_height,
                precise_cuts=precise_cuts,
                progress=progress,
                cookiefile=cookiefile,
            )
        else:
            progress(0.1, "Recortando el fichero local")
            ingest.cut_local_section(Path(src.url), dest, match.start_sec, match.end_sec)
        try:
            steady.straighten(dest, progress)
        except Exception:  # noqa: BLE001
            logger.exception("No se pudo comprobar si la cámara se movió")
        probe = ingest.probe_video(dest)

        def done(m: MatchSegment) -> None:
            m.status, m.error = "ready", None
            m.width, m.height, m.fps = probe.width, probe.height, probe.fps
            m.duration_sec = probe.duration_sec or m.duration_sec

        store.update_match(match_id, done)
        (store.match_dir(match_id) / "match.json").write_text(
            json.dumps(
                {"source_url": src.url, "start_sec": match.start_sec, "end_sec": match.end_sec}
            ),
            encoding="utf-8",
        )
        return {"match_id": match_id, "width": probe.width, "height": probe.height}
    except Exception as exc:
        error = str(exc)

        def failed(m: MatchSegment) -> None:
            m.status, m.error = "failed", error

        store.update_match(match_id, failed)
        raise


def _calibration_result(cfg: CalibrationConfig, width: int, height: int) -> CalibrationResult:
    try:
        corners = calib_mod.clockwise_from_first([(p.x, p.y) for p in cfg.table_corners])
        cal = calib_mod.TableCalibration.from_corners(corners, width, height)
        if cfg.scoreboard_corners:
            calib_mod.validate_quad(
                calib_mod.norm_to_px(
                    calib_mod.order_by_position([(p.x, p.y) for p in cfg.scoreboard_corners]),
                    width,
                    height,
                )
            )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    net = (
        calib_mod.net_height_px(cal, [(p.x, p.y) for p in cfg.net_posts]) if cfg.net_posts else None
    )
    return CalibrationResult(
        reprojection_error_px=cal.reprojection_error_px(corners),
        net_height_px=net,
        table_corners_ordered=[Point2D(x=x, y=y) for x, y in corners],
    )


app = create_app()
