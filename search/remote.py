"""The shell commands that start a module on a job VM.

A job with ``pixi`` in ``runs/<job>/environment.txt`` runs its steps as pixi tasks from the lock file. The first jobs
predate the lock. They have no such file and keep their pinned environment in ``~/env``.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# module -> (pixi environment, task) in pixi.toml
TASKS = {
    "vlm.train_lora": ("vlm", "train"),
    "vlm.evaluate": ("vlm", "evaluate"),
    "vlm.serve": ("vlm", "serve"),
    "search.program_run": ("search", "program-run"),
    "vlm.train_requests": ("vlm", "train-requests"),
    "cnn.harness": ("jax", "harness"),
    "encoders.run": ("jax", "encoder-train"),
    "encoders.evaluate": ("jax", "encoder-evaluate"),
    "baseline.train": ("vlm", "baseline-recorded"),
    "baseline.rescore": ("vlm", "baseline-rescore"),
}
PIXI = "~/.pixi/bin/pixi run --frozen"


def uses_pixi(job: str) -> bool:
    try:
        return (REPO / "runs" / job / "environment.txt").read_text().split()[0] == "pixi"
    except (OSError, IndexError):
        return False


def mark_pixi(job: str):
    (REPO / "runs" / job).mkdir(parents=True, exist_ok=True)
    (REPO / "runs" / job / "environment.txt").write_text("pixi\n")


def python(job: str, args: str) -> str:
    """The shell command for ``python <args>`` on a VM of ``job``; ``args`` starts with ``-m <module>``."""
    if not uses_pixi(job):   # ~/env has PyTorch and no JAX, so the baseline's Keras code runs on the torch backend
        return ("env KERAS_BACKEND=torch " if args.startswith("-m baseline.") else "") + f"~/env/bin/python {args}"
    m = re.match(r"-m (\S+)(.*)", args, re.S)
    if not m or m.group(1) not in TASKS:
        raise ValueError(f"no pixi task for: python {args[:60]}")
    env, task = TASKS[m.group(1)]
    return f"{PIXI} -e {env} {task}{m.group(2)}"


def setup_command(job: str, envs: str) -> str:
    """The shell command that installs the environments of ``job`` on a new VM."""
    if uses_pixi(job):
        return f"cd ~ && bash galaxy/cloud/setup_pixi.sh {envs} > ~/setup.log 2>&1"
    return "cd ~ && bash galaxy/cloud/setup_vm.sh > ~/setup.log 2>&1"
