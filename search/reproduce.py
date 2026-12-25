"""Rebuild every table from ``results/`` and the dataset labels, and compare with the tables in the repository.

    python -m search.reproduce                  rebuild in a temporary folder and compare
    python -m search.reproduce --keep FOLDER    leave the rebuilt tables in FOLDER

Runs on a CPU without model weights or a ``runs/`` folder. It needs the dataset for the labels (``pixi run fetch-data``,
or ``GZ2_DIR`` if it lies somewhere else).

The modules in ``MODULES`` write into a scratch folder that links to the inputs in ``results/``. Each table is compared
with ``results/tables`` byte for byte, and all of them match on the platform they were made on (linux-64, locked
versions). A file that differs is compared cell by cell: text must be equal, numbers may differ by ``TOLERANCE``
(relative, absolute below 1), since another processor or numeric library may sum in another order.

The exit status is 1 if any file differs by more than that.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
# In the order they run. None of them may open runs/ (tests/test_results_only.py).
MODULES = (
    "search.tables",
    "search.analysis",
    "search.posttraining",   # before search.approaches, which reads its table
    "search.prompt_compare",   # full-test scores of the prompt rows
    "search.approaches",
    "search.cost_plan",
    "search.program_tables",   # program searches, variants A and B
    "search.proposer_tables",   # file searches with the plain and the optimised proposer (variant C)
    "search.analyses",   # counting-noise floor and the rest of protocol_analyses.md
    "search.reselection",   # re-selection bootstrap of the program searches (protocol_analyses.md, Revision 2)
    "search.ladder_summary",   # this and the next four: protocol_ladder.md
    "search.ladder_vs_2018",
    "search.ladder_cost",
    "search.ladder_disagreement",
    "search.ladder_detail",
    "search.lfm3",   # protocol_lfm3.md
)
# folders of results/ the modules read
INPUTS = ("jobs", "predictions", "lfm3")
TOLERANCE = 1e-9


def number(text: str):
    try:
        return float(text)
    except ValueError:
        return None


def compare(ours: Path, rebuilt: Path) -> str | None:
    """None if two CSV files agree within the tolerance, else the first difference."""
    with open(ours, newline="") as fa, open(rebuilt, newline="") as fb:
        a, b = list(csv.reader(fa)), list(csv.reader(fb))
    if a[0] != b[0]:
        return "the columns differ"
    if len(a) != len(b):
        return f"{len(a) - 1} rows in the repository, {len(b) - 1} rebuilt"
    for n, (ra, rb) in enumerate(zip(a[1:], b[1:]), start=1):
        for column, x, y in zip(a[0], ra, rb):
            if x == y:
                continue
            u, v = number(x), number(y)
            if u is None or v is None or not abs(u - v) <= TOLERANCE * max(1.0, abs(u), abs(v)):
                return f"row {n}, column {column}: {x!r} in the repository, {y!r} rebuilt"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--keep", metavar="FOLDER", help="leave the rebuilt tables in this folder (it is emptied first)")
    args = ap.parse_args()
    start = time.time()
    if not os.environ.get("GZ2_DIR"):   # use the labels `pixi run fetch-data` left
        from vlm import data

        os.environ["GZ2_DIR"] = str(data.data_root())
    scratch = Path(args.keep).resolve() if args.keep else Path(tempfile.mkdtemp(prefix="rebuilt_tables_"))
    if args.keep:
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True)
    try:
        for name in INPUTS:
            if (RESULTS / name).exists():
                os.symlink(RESULTS / name, scratch / name, target_is_directory=True)
        env = dict(os.environ, GALAXY_RESULTS=str(scratch))
        for module in MODULES:
            done = subprocess.run([sys.executable, "-m", module], cwd=REPO, env=env, capture_output=True, text=True)
            if done.returncode:
                print(done.stdout[-2000:], done.stderr[-4000:], sep="\n")
                print(f"{module} failed: nothing compared")
                return 1
        ours = {p.name for p in (RESULTS / "tables").glob("*.csv")}
        rebuilt = {p.name for p in (scratch / "tables").glob("*.csv")}
        identical, close, differing = [], [], []
        for name in sorted(ours | rebuilt):
            if name not in rebuilt:
                differing.append((name, "in the repository, not rebuilt"))
            elif name not in ours:
                differing.append((name, "rebuilt, not in the repository"))
            elif (RESULTS / "tables" / name).read_bytes() == (scratch / "tables" / name).read_bytes():
                identical.append(name)
            else:
                why = compare(RESULTS / "tables" / name, scratch / "tables" / name)
                (close if why is None else differing).append((name, why))
        print(f"{len(identical)} tables identical byte for byte")
        for name, _ in close:
            print(f"within {TOLERANCE} of the repository's numbers, not identical bytes: {name}")
        for name, why in differing:
            print(f"DIFFERS: {name}: {why}")
        print(f"{'every table reproduced' if not differing else str(len(differing)) + ' tables differ'}; {time.time() - start:.0f} seconds")
        return 1 if differing else 0
    finally:
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
