"""Pydantic request and response schemas for the web REST API."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TimeframeEnum(str, Enum):
    D = "D"
    W = "W"
    M = "M"
    H1 = "1H"


class ScanRequest(BaseModel):
    """Validated payload for ``POST /api/scans``."""

    index: Literal["XU100", "XU050", "XU030"] = "XU100"
    sector: str | None = Field(default=None, max_length=12)
    timeframes: list[TimeframeEnum] = Field(
        default_factory=lambda: [TimeframeEnum.D, TimeframeEnum.W],
        min_length=1,
        max_length=4,
    )
    null_mode: Literal["wild", "gaussian"] = "wild"
    n_boot: int = Field(default=299, ge=99, le=1999)
    window: int | None = Field(default=None, ge=64, le=2000)
    experimental: bool = False

    @model_validator(mode="after")
    def _check_experimental(self) -> ScanRequest:
        if TimeframeEnum.H1 in self.timeframes and not self.experimental:
            raise ValueError("Timeframe '1H' requires experimental=true")
        return self


class JobStatusResponse(BaseModel):
    """Status snapshot for ``GET /api/scans/{job_id}``."""

    job_id: str
    state: Literal["queued", "running", "done", "failed", "cancelled"]
    done: int
    total: int
    phase: str
    started_at: str
    elapsed_s: float
    scan_id: str | None = None
    error: str | None = None
