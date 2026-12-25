"""The job folders of ``results/jobs`` that go into the tables of the nine-model comparison.

LFM3-VL-2B was run after those tables were closed. Its folder is with the others because the search drivers read a job's
records there, but its tables are separate (``search/lfm3.py``, ``results/protocol_lfm3.md``), so it is skipped here.
"""

from __future__ import annotations

from pathlib import Path

LATER_JOBS = ("lfm3-vl-2b",)


def dirs(results: Path) -> list[Path]:
    """Sorted job folders without the later jobs."""
    jobs = Path(results) / "jobs"
    return [d for d in sorted(jobs.iterdir()) if d.name not in LATER_JOBS] if jobs.exists() else []


def glob(results: Path, pattern: str) -> list[Path]:
    """Sorted ``jobs.glob(pattern)`` without the files of the later jobs."""
    jobs = Path(results) / "jobs"
    return [p for p in sorted(jobs.glob(pattern)) if p.relative_to(jobs).parts[0] not in LATER_JOBS]
