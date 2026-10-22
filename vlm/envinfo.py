"""The environment a run was made in, for its record."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "pixi.lock"


def environment() -> dict:
    """Pixi environment name and lock hash, or ``pre-pixi`` for runs from before the lock file."""
    name = os.environ.get("PIXI_ENVIRONMENT_NAME")
    if name and LOCK.exists():
        return {"pixi_environment": name, "pixi_lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest()}
    return {"pixi_lock_sha256": "pre-pixi", "packages": "cloud/requirements.txt (+ cloud/requirements-cnn.txt for cnn/), "
            "as listed in the job's pip_freeze.txt"}
