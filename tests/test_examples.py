"""The scripts of the example gallery run on what the repository holds, without labels, and write nothing.

matplotlib is in the docs environment (docs/pixi.toml), not in the test environment, so the runs skip there.
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((REPO / "examples").glob("plot_*.py"))
SOURCES = sorted([*(REPO / "examples").rglob("*.py"), REPO / "examples" / "README.rst"])
NEEDED = ("matplotlib", "numpy", "pandas")


def snapshot() -> dict:
    """Size and time of change of every file an example could plausibly write to."""
    files = (p for folder in ("examples", "results", "search") for p in (REPO / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts)
    state = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    state["top level"] = sorted(p.name for p in REPO.iterdir())
    return state


def test_there_are_examples():
    assert len(EXAMPLES) >= 9


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_home_path_and_no_labels(path):
    text = path.read_text()
    assert not re.search(r"/home/|/Users/|~/", text), f"{path.name} names a home path"
    assert not re.search(r"parquet|GZ2_DIR", text, re.IGNORECASE), f"{path.name} reads the labels"


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs_and_writes_nothing(path, tmp_path):
    missing = [name for name in NEEDED if importlib.util.find_spec(name) is None]
    if missing:
        pytest.skip(f"not installed: {', '.join(missing)}")
    env = os.environ | {"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("GALAXY_RESULTS", None)  # the examples read the repository's own results/
    before = snapshot()
    # run from an empty folder: the script has to find results/ from its own location, and may not leave a file behind
    run = subprocess.run([sys.executable, str(path)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, f"{path.name} failed:\n{run.stderr[-2000:]}"
    assert not list(tmp_path.iterdir()), f"{path.name} wrote into the working folder"
    assert snapshot() == before, f"{path.name} changed a file of the repository"
