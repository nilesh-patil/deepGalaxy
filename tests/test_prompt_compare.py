"""Comparisons of the prompt and program rows, on made-up numbers."""

import numpy as np

from search import prompt_compare as pc
from search import posttraining as pt
from vlm.data import N_ANSWERS, QUESTION_SLICES


def test_verdict_needs_the_whole_interval_on_one_side():
    assert pc.verdict(-0.003, -0.001) == "better"
    assert pc.verdict(0.001, 0.003) == "worse"
    assert pc.verdict(-0.001, 0.001) == "not told apart"
    assert pc.verdict(-0.001, 0.0) == "not told apart"


def test_every_named_comparison_has_known_rows_and_one_primary_split():
    for first, second, role, split in pc.COMPARISONS:
        assert first in pc.ROWS and (second in pc.ROWS or second in ("f", pc.MEAN))
        assert (role == "primary") == (split is not None) and split in (None, "test_subset", "test")
    assert [c[:2] for c in pc.COMPARISONS if c[2] == "primary"] == [("p", "d"), ("t", "f")]


def test_head_final_takes_the_start_with_the_lower_validation_score():
    recorded = {("a", "f"): 0.28, ("a", "f_second_start"): 0.18, ("b", "f"): 0.17}
    assert pc.head_final("a", recorded) == "f_second_start" and pc.head_final("b", recorded) == "f"
    assert pc.head_final("c", recorded) == "f"


def test_constant_score_replaces_every_answer_by_its_mean(monkeypatch):
    rng = np.random.default_rng(0)
    targets = rng.uniform(0, 1, size=(50, N_ANSWERS)).astype(np.float32)
    votes = np.full((50, len(QUESTION_SLICES)), 9, dtype=np.int32)
    monkeypatch.setattr(pt, "labels", lambda split: (targets, votes))
    pred = rng.uniform(0, 1, size=targets.shape)
    pred[0, 0] = np.nan
    constant = np.tile(pt.filled(pred).mean(axis=0), (50, 1))
    assert pc.constant_rmse(pred, "test") == pt.rmse(constant, "test")
    assert pc.constant_rmse(constant, "test") == pt.rmse(constant, "test")


def test_a_row_that_cannot_exist_says_why():
    assert "no adapter" in pc.NOT_RUN[("qwen35-9b", "b")]
    assert all(job in pc.JOBS and row in pc.ROWS for job, row in pc.NOT_RUN)
