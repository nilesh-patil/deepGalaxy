"""The modules that write the tables read ``results/`` and the dataset labels, and open nothing under ``runs/``.

Each module of ``search.reproduce.MODULES`` is checked twice. Its source may name no path under ``runs/`` outside
docstrings, and a run with a scratch results folder may not open or list anything there (seen by an audit hook). The
second check rebuilds the tables that need labels only if GZ2_DIR is set.
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from search import reproduce

REPO = Path(__file__).resolve().parent.parent
RUNS_PATH = re.compile(r"(?<![\w.])runs(/|$)")

WATCH = r"""
import os, runpy, sys
repo, module = sys.argv[1], sys.argv[2]
watched = {os.path.join(repo, "runs"), os.path.realpath(os.path.join(repo, "runs"))}
seen = []
def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        full = os.path.abspath(os.path.join(repo, path))
        for p in (full, os.path.realpath(full)):
            if any(p == w or p.startswith(w + os.sep) for w in watched):
                seen.append(path)
sys.addaudithook(hook)
sys.argv = [module]
try:
    runpy.run_module(module, run_name="__main__")
except SystemExit as e:
    if e.code not in (0, None):
        raise
except FileNotFoundError:
    pass
print("OPENED_UNDER_RUNS", sorted(set(seen)))
"""


def run_watched(module: str, results: Path, cwd: Path = REPO) -> str:
    env = dict(os.environ, GALAXY_RESULTS=str(results), PYTHONPATH=os.pathsep.join([str(cwd), str(REPO)]))
    done = subprocess.run([sys.executable, "-c", WATCH, str(REPO), module], cwd=REPO, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return [line for line in done.stdout.splitlines() if line.startswith("OPENED_UNDER_RUNS")][-1]


def strings_outside_docstrings(tree: ast.AST):
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            docstrings.add(id(node.body[0].value))
    keys = set()   # x["runs"] and x.get("runs") are allowed, they read a key of a record
    is_key = lambda n: isinstance(n, ast.Constant) and n.value == "runs"   # noqa: E731
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and is_key(node.slice):
            keys.add(id(node.slice))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" \
                and node.args and is_key(node.args[0]):
            keys.add(id(node.args[0]))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings | keys:
            yield node


def flagged(source: str) -> list[str]:
    return [n.value for n in strings_outside_docstrings(ast.parse(source)) if RUNS_PATH.search(n.value)]


def test_only_the_record_key_runs_is_exempt_and_a_path_used_as_a_key_is_still_caught():
    assert flagged('r = result["runs"]\ns = result.get("runs") or {}') == []
    assert flagged('x = PATHS["runs/x.json"]') == ["runs/x.json"]
    assert flagged('x = PATHS.get("runs/y.json")') == ["runs/y.json"]
    assert flagged('x = REPO / "runs"') == ["runs"]                      # the bare word can be a path too


@pytest.mark.parametrize("module", reproduce.MODULES)
def test_source_names_no_path_under_runs(module):
    path = REPO / (module.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text())
    named = [f"line {n.lineno}: {n.value[:60]!r}" for n in strings_outside_docstrings(tree) if RUNS_PATH.search(n.value)]
    names = [f"line {n.lineno}: {n.id}" for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "RUNS"]
    assert not named and not names, f"{path.name} names runs/: {named + names}"


@pytest.fixture(scope="module")
def scratch_results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    for name in reproduce.INPUTS:
        if (REPO / "results" / name).exists():
            os.symlink(REPO / "results" / name, out / name, target_is_directory=True)
    return out


def test_no_module_opens_runs(scratch_results):
    if not (REPO / "results" / "jobs").exists():
        pytest.skip("no results/ in this checkout")
    for module in reproduce.MODULES:   # in order, later modules read tables of earlier ones
        assert run_watched(module, scratch_results) == "OPENED_UNDER_RUNS []", module
    assert (scratch_results / "tables" / "stages.csv").exists()


def test_the_watch_sees_a_read_under_runs(tmp_path):
    """Opening a file under runs/ and listing the folder are both caught."""
    package = tmp_path / "leaky"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "opens.py").write_text(
        "from pathlib import Path\n"
        f"open(Path({str(REPO)!r}) / 'runs' / 'no_such_job' / 'record.json')\n")
    (package / "lists.py").write_text(
        "from pathlib import Path\n"
        f"list((Path({str(REPO)!r}) / 'runs').glob('*/state.json'))\n")
    assert "no_such_job" in run_watched("leaky.opens", tmp_path, cwd=tmp_path)
    if (REPO / "runs").exists():   # listing a missing folder opens nothing
        assert run_watched("leaky.lists", tmp_path, cwd=tmp_path) != "OPENED_UNDER_RUNS []"
