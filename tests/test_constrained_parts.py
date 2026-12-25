"""Joining the parts of a constrained-format pass (``vlm.constrained --merge``), on a small made-up split."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")   # vlm.constrained imports it, the joining does not use it

from vlm import constrained   # noqa: E402
from vlm.data import N_ANSWERS   # noqa: E402
from vlm.score import score   # noqa: E402

N = 12


class Split:
    def __init__(self, _name):
        rng = np.random.default_rng(3)
        self.ids = [f"g{i:03d}" for i in range(N)]
        self.targets = rng.random((N, N_ANSWERS))
        self.votes = rng.integers(5, 60, size=(N, 10))   # votes per question

    def __len__(self):
        return N


def values():
    rng = np.random.default_rng(4)
    return {k: np.round(rng.random((N, N_ANSWERS)), 6) for k in ("grid", "expected")}


def write_part(folder, split, start, stop, **changed):
    folder.mkdir()
    readings = values()
    with open(folder / "predictions.jsonl", "w") as fh:
        for i in range(start, stop):
            fh.write(json.dumps({"id": split.ids[i], **{k: v[i].tolist() for k, v in readings.items()}}) + "\n")
    same = {k: "x" for k in constrained.SAME_IN_EVERY_PART}
    same.update({"split": "made_up", "n": N, **changed})
    record = {**same, "part": {"start": start, "stop": stop}, "load_seconds": 1.0, "peak_gpu_gb_reserved": 2.0 + start,
              "pass": {"seconds": float(stop - start), "cache": True, "cache_check": "ok", "projection_check": "ok",
                       "batch_size": 4, "mean_probability_of_chosen_number": 0.5},
              "repeat_of_first": None, "result": None, "ids_read": {"distinct_ids": stop - start}, "environment": {}}
    (folder / "record.json").write_text(json.dumps(record))
    return str(folder)


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(constrained.data, "GalaxySplit", Split)
    return Split("made_up")


def test_joined_parts_score_as_the_whole(tmp_path, split):
    parts = [write_part(tmp_path / f"p{i}", split, a, b) for i, (a, b) in enumerate([(0, 5), (5, 6), (6, N)])]
    record = constrained.merge(parts, tmp_path / "whole")
    for key, array in values().items():
        assert record["result"][key]["rmse"] == score(array, split.targets, split.votes)["rmse"]
    rows = [json.loads(line) for line in (tmp_path / "whole" / "predictions.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == split.ids
    assert record["pass"]["seconds"] == N and len(record["pass"]["parts"]) == 3
    assert record["peak_gpu_gb_reserved"] == 8.0
    assert [p["distinct_ids"] for p in record["ids_read"]["by_part"]] == [5, 1, 6]


@pytest.mark.parametrize("edges", [[(0, 5), (6, N)], [(0, 5), (5, N - 1)], [(5, N), (0, 5)], [(1, 5), (5, N)],
                                   [(0, 7), (5, N)]])
def test_parts_that_do_not_cover_the_split_once_are_refused(tmp_path, split, edges):
    parts = [write_part(tmp_path / f"p{i}", split, a, b) for i, (a, b) in enumerate(edges)]
    with pytest.raises(SystemExit):
        constrained.merge(parts, tmp_path / "whole")


def test_parts_of_another_pass_are_refused(tmp_path, split):
    parts = [write_part(tmp_path / "p0", split, 0, 5), write_part(tmp_path / "p1", split, 5, N, prompt="another")]
    with pytest.raises(SystemExit):
        constrained.merge(parts, tmp_path / "whole")


def test_galaxies_out_of_order_inside_the_parts_are_refused(tmp_path, split):
    parts = [write_part(tmp_path / "p0", split, 0, 5), write_part(tmp_path / "p1", split, 5, N)]
    lines = (tmp_path / "p1" / "predictions.jsonl").read_text().splitlines()
    (tmp_path / "p1" / "predictions.jsonl").write_text("\n".join(lines[::-1]) + "\n")
    with pytest.raises(SystemExit):
        constrained.merge(parts, tmp_path / "whole")
