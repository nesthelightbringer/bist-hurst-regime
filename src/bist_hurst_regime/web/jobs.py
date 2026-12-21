"""Thread-safe background scan job manager and process-wide fetch lock."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from ..data.calendar import now_istanbul
from ..scanner.config import ScanConfig
from ..scanner.scan import RegimeScanner, ScanCancelledError

# Serializes Yahoo/provider fetches across scan jobs and ticker detail requests
FETCH_LOCK = threading.Lock()

JobState = Literal["queued", "running", "done", "failed", "cancelled"]


@dataclass
class ScanJob:
    job_id: str
    state: JobState
    done: int
    total: int
    phase: str
    started_at: str
    started_mono: float
    finished_mono: float | None = None
    scan_id: str | None = None
    error: str | None = None
    cancel_requested: bool = False

    def to_status_dict(self) -> dict[str, object]:
        end_m = self.finished_mono if self.finished_mono is not None else time.monotonic()
        return {
            "job_id": self.job_id,
            "state": self.state,
            "done": self.done,
            "total": self.total,
            "phase": self.phase,
            "started_at": self.started_at,
            "elapsed_s": round(max(0.0, end_m - self.started_mono), 2),
            "scan_id": self.scan_id,
            "error": self.error,
        }


def _sanitize_error(exc: Exception) -> str:
    msg = str(exc).replace("\r", " ").replace("\n", " ").strip()
    if not msg:
        msg = exc.__class__.__name__
    return msg[:240]


class JobStore:
    """In-memory thread-safe scan job store (single worker, LRU 20 jobs)."""

    def __init__(
        self,
        scanner_factory: Callable[[], RegimeScanner],
        *,
        max_jobs: int = 20,
        on_scan_complete: Callable[[], None] | None = None,
    ) -> None:
        self._scanner_factory = scanner_factory
        self._max_jobs = max_jobs
        self._on_scan_complete = on_scan_complete
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, ScanJob] = OrderedDict()
        self._active_job_id: str | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bhr-scan")

    def submit(self, cfg: ScanConfig, *, now: datetime | None = None) -> tuple[str | None, str | None]:
        """Submit a new scan job.

        Returns ``(new_job_id, None)`` on success, or ``(None, running_job_id)``
        if a scan is already active (HTTP 409).
        """
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.state in ("queued", "running"):
                    return (None, active.job_id)

            job_id = uuid.uuid4().hex[:12]
            job = ScanJob(
                job_id=job_id,
                state="queued",
                done=0,
                total=0,
                phase="queued",
                started_at=now_istanbul(now).isoformat(timespec="seconds"),
                started_mono=time.monotonic(),
            )
            self._jobs[job_id] = job
            while len(self._jobs) > self._max_jobs:
                oldest_id, oldest = next(iter(self._jobs.items()))
                if oldest_id == job_id:
                    break
                self._jobs.pop(oldest_id)
            self._active_job_id = job_id

        self._executor.submit(self._run_job, job_id, cfg, now)
        return (job_id, None)

    def get(self, job_id: str) -> dict[str, object] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_status_dict() if job is not None else None

    def cancel(self, job_id: str) -> dict[str, object] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.state in ("queued", "running"):
                job.cancel_requested = True
                if job.state == "queued":
                    job.state = "cancelled"
                    job.phase = "cancelled"
                    job.finished_mono = time.monotonic()
                    if self._active_job_id == job_id:
                        self._active_job_id = None
            return job.to_status_dict()

    def shutdown(self) -> None:
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.state in ("queued", "running"):
                    active.cancel_requested = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run_job(self, job_id: str, cfg: ScanConfig, now: datetime | None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.cancel_requested:
                if job is not None:
                    job.state = "cancelled"
                    job.phase = "cancelled"
                    job.finished_mono = time.monotonic()
                if self._active_job_id == job_id:
                    self._active_job_id = None
                return
            job.state = "running"
            job.phase = "starting"

        def progress_cb(done: int, total: int, phase: str) -> None:
            with self._lock:
                j = self._jobs.get(job_id)
                if j is None:
                    raise ScanCancelledError("job evicted")
                if j.cancel_requested:
                    raise ScanCancelledError("cancelled by user")
                j.done = done
                j.total = total
                j.phase = phase

        try:
            scanner = self._scanner_factory()
            while not FETCH_LOCK.acquire(timeout=0.25):
                progress_cb(0, 0, "waiting:data")
            try:
                result = scanner.run(cfg, now=now, progress_cb=progress_cb)
            finally:
                FETCH_LOCK.release()
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j.state = "done"
                    j.phase = "done"
                    j.scan_id = result.scan_id
                    j.finished_mono = time.monotonic()
                if self._active_job_id == job_id:
                    self._active_job_id = None
            if self._on_scan_complete is not None:
                self._on_scan_complete()
        except ScanCancelledError:
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j.state = "cancelled"
                    j.phase = "cancelled"
                    j.finished_mono = time.monotonic()
                if self._active_job_id == job_id:
                    self._active_job_id = None
        except Exception as exc:
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j.state = "failed"
                    j.phase = "failed"
                    j.error = _sanitize_error(exc)
                    j.finished_mono = time.monotonic()
                if self._active_job_id == job_id:
                    self._active_job_id = None
