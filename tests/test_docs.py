"""Links, paths, tasks, tables, scores, figures and checksums named in the markdown files."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from search import readme_figures

REPO = Path(__file__).resolve().parents[1]
PROTOCOLS = sorted((REPO / "results").glob("protocol_*.md"))
PAGES = [*(REPO / name for name in ("README.md", "DATA_LICENCE.md", "THIRD_PARTY.md", "weights/README.md", "results/README.md")),
         *sorted(p for p in (REPO / "docs").rglob("*.md") if not {"_build", ".pixi", "gallery"} & set(p.relative_to(REPO).parts))]
FENCE = re.compile(r"^```.*?^```", re.M | re.S)
TOP_LEVEL = {"baseline", "cloud", "cnn", "docs", "encoders", "examples", "extra", "results", "search", "tests", "transformer", "vlm", "weights"}


def page_id(path: Path) -> str:
    return str(path.relative_to(REPO))


def anchors(path: Path) -> set[str]:
    """The anchors GitHub gives the headings of a page."""
    heads = re.findall(r"^#+ (.+)$", FENCE.sub("", path.read_text()), re.M)
    return {re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", h).lower()).replace(" ", "-") for h in heads}


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_links_lead_somewhere(page):
    text = FENCE.sub("", page.read_text())
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset)="([^"]+)"', text)
    for target in targets:
        if target.startswith("http"):
            here = re.match(r"https://github\.com/nilesh-patil/deepGalaxy/(?:blob|tree)/master/([^#]*)", target)
            assert not here or (REPO / here.group(1)).exists(), f"{page_id(page)}: {target}"
            continue
        if target.startswith("/") or "gallery/" in target:  # the example gallery is written when the site is built
            continue
        name, _, anchor = target.partition("#")
        file = (page.parent / name).resolve() if name else page
        assert file.exists(), f"{page_id(page)}: {target}"
        if anchor:
            assert anchor in anchors(file), f"{page_id(page)}: {target}"


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_named_paths_exist(page):
    """`folder/file` in code style, for the folders of this repository."""
    for name in re.findall(r"`([\w./-]+/[\w./-]*)`", FENCE.sub("", page.read_text())):
        if name.split("/")[0] in TOP_LEVEL:
            assert (REPO / name).exists(), f"{page_id(page)}: {name}"


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_tasks_exist(page):
    pixi = tomllib.loads((REPO / "pixi.toml").read_text())
    tasks = {"default": set(pixi["tasks"])} | {env: set(f.get("tasks", {})) for env, f in pixi["feature"].items()}
    site = set(tomllib.loads((REPO / "docs" / "pixi.toml").read_text())["tasks"])
    for task in re.findall(r"pixi run --manifest-path docs/pixi\.toml(?: --frozen)? ([\w-]+)", page.read_text()):
        assert task == "python" or task in site, f"{page_id(page)}: {task} is not a task of docs/pixi.toml"
    for options, env, task in re.findall(r"pixi run((?: --frozen| -e (\w+))*) (\w[\w-]*)", page.read_text()):
        if task != "python":
            assert task in tasks[env or "default"], f"{page_id(page)}: pixi run{options} {task}"


def test_every_page_is_in_a_menu():
    """Each page of the website is named in the toctree of its folder's index."""
    for page in PAGES:
        if "docs" not in page.parent.parts or page.name == "index.md":
            continue
        menu = "\n".join(re.findall(r"^```\{toctree\}.*?^```", (page.parent / "index.md").read_text(), re.M | re.S))
        assert re.search(rf"\b{re.escape(page.stem)}\b", menu), f"{page_id(page)} is in no toctree"


def test_every_table_is_listed():
    listed = set(re.findall(r"`(\w+\.csv)`", (REPO / "results" / "README.md").read_text()))
    there = {f.name for f in (REPO / "results" / "tables").glob("*.csv")}
    assert there - listed == set() and len(there) == 75


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_named_tables_exist(page):
    there = {f.name for f in (REPO / "results").rglob("*.csv")}
    for name in re.findall(r"`(\w+\.csv)`", page.read_text()):
        assert name in there, f"{page_id(page)}: {name}"


def test_scores_of_the_results_table():
    """Rows of the README's table that name a record show its full-test score to four decimals."""
    with open(REPO / "results" / "tables" / "approaches.csv", newline="") as f:
        scores = {(r["job"], r["stage"]): r["test_rmse"] for r in csv.DictReader(f) if r["order"] != "11"}
    rows = re.findall(r"^\|.*?\|\W*(0\.\d{4})\W*\| `([\w-]+)` `(\w+)` \|$", (REPO / "README.md").read_text(), re.M)
    assert len(rows) == 11
    for shown, job, stage in rows:
        assert f"{float(scores[job, stage]):.4f}" == shown, (job, stage)


def test_scores_of_the_front_page():
    """The four scores beside the chart, and the galaxies of the viewer."""
    shown = re.findall(r"<dt>(0\.\d{3})</dt>", (REPO / "docs" / "index.md").read_text())
    with open(REPO / "results" / "tables" / "approaches.csv", newline="") as f:
        scores = {(r["job"], r["stage"]): r["test_rmse"] for r in csv.DictReader(f) if r["order"] != "11"}
    runs = [("baseline", "recomputed_bn_best"), ("enc-siglip2", "f"), ("cnn-search", "shared_f_moredata_all_kept")]
    assert shown == [f"{x:.3f}" for x in (readme_figures.references()["average"], *(float(scores[r]) for r in runs))]

    folder = REPO / "docs" / "_static" / "galaxies"
    table = json.loads((folder / "galaxies.json").read_text())
    assert {g["image"] for g in table["galaxies"]} == {p.name for p in folder.glob("*.jpg")} and len(table["galaxies"]) == 24
    assert all((REPO / p).exists() for p in table["predictions"])


def test_figures_are_drawn_from_the_tables():
    for name, text in readme_figures.render().items():
        assert (readme_figures.OUT / name).read_text() == text, f"{name}: run `pixi run readme-figures`"


def test_protocols_are_as_listed():
    listed = dict(re.findall(r"\(((?:protocol_)\w+\.md)\) \|.*\| `([0-9a-f]{64})` \|", (REPO / "results" / "README.md").read_text()))
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PROTOCOLS} == listed


def test_number_of_test_files():
    """The README says how many there are."""
    said = int(re.search(r"\| (\d+) test files \|", (REPO / "README.md").read_text()).group(1))
    assert said == len(list((REPO / "tests").glob("test_*.py")))


def test_weight_files_are_as_counted():
    """The number of files in Git LFS given in weights/README.md (skipped outside a git checkout)."""
    run = subprocess.run(["git", "ls-files", "weights"], cwd=REPO, capture_output=True, text=True)
    if run.returncode or not run.stdout:
        pytest.skip("not a git checkout")
    large = [f for f in run.stdout.split() if f.endswith((".safetensors", ".pt", ".npz", ".h5"))]
    assert len(large) == 34
