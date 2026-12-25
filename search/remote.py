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


def mark_pixi(job: str, env: str | None = None, like: str | None = None):
    """Write the ``environment.txt`` of a job that runs from the lock file.

    Some models need another library release. The second line then names the pixi environment that replaces ``vlm``,
    from ``env`` or copied from the job ``like``.
    """
    folder = REPO / "runs" / job
    folder.mkdir(parents=True, exist_ok=True)
    if env is None:
        env = vlm_env(like) if like else vlm_env(job)
    (folder / "environment.txt").write_text("pixi\n" + ("" if env == "vlm" else env + "\n"))


def vlm_env(job: str) -> str:
    """The pixi environment for the ``vlm`` tasks of ``job``: the second line of ``environment.txt``, else ``vlm``."""
    try:
        words = (REPO / "runs" / job / "environment.txt").read_text().split()
    except OSError:
        return "vlm"
    return words[1] if len(words) > 1 and words[0] == "pixi" else "vlm"


def python(job: str, args: str) -> str:
    """The shell command for ``python <args>`` on a VM of ``job``; ``args`` starts with ``-m <module>``."""
    if not uses_pixi(job):   # ~/env has PyTorch and no JAX, so the baseline's Keras code runs on the torch backend
        return ("env KERAS_BACKEND=torch " if args.startswith("-m baseline.") else "") + f"~/env/bin/python {args}"
    m = re.match(r"-m (\S+)(.*)", args, re.S)
    if not m or m.group(1) not in TASKS:
        raise ValueError(f"no pixi task for: python {args[:60]}")
    env, task = TASKS[m.group(1)]
    if env == "vlm":
        env = vlm_env(job)
    return f"{PIXI} -e {env} {task}{m.group(2)}"


def setup_command(job: str, envs: str) -> str:
    """The shell command that installs the environments of ``job`` on a new VM."""
    if uses_pixi(job):
        envs = " ".join(vlm_env(job) if e == "vlm" else e for e in envs.split())
        return f"cd ~ && bash galaxy/cloud/setup_pixi.sh {envs} > ~/setup.log 2>&1"
    return "cd ~ && bash galaxy/cloud/setup_vm.sh > ~/setup.log 2>&1"
