"""In-process background job manager with thread-safe progress updates."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tt_data.models import JobStatus

ProgressCallback = Callable[[float, str], None]
JobCallable = Callable[[ProgressCallback], dict[str, Any] | None]


class JobManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tt-job")
        self._lock = threading.RLock()
        self._jobs: dict[str, JobStatus] = {}

    def submit(self, kind: str, fn: JobCallable, initial_message: str = "En cola") -> JobStatus:
        job_id = uuid.uuid4().hex[:12]
        status = JobStatus(job_id=job_id, kind=kind, status="queued", message=initial_message)
        with self._lock:
            self._jobs[job_id] = status

        def _update(progress: float, message: str) -> None:
            with self._lock:
                job = self._jobs[job_id]
                job.status = "running"
                job.progress = max(0.0, min(1.0, float(progress)))
                job.message = message

        def _runner() -> None:
            _update(0.01, "Iniciando...")
            try:
                result = fn(_update)
                with self._lock:
                    job = self._jobs[job_id]
                    job.status = "completed"
                    job.progress = 1.0
                    job.message = "Completado"
                    job.result = result
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job = self._jobs[job_id]
                    job.status = "failed"
                    job.error = str(exc)
                    job.message = f"Error: {exc}"

        self._executor.submit(_runner)
        return status.model_copy(deep=True)

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
