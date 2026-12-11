"""Tests of search/posttraining.py on made-up numbers, without the dataset."""

import numpy as np
import pytest

from search import analysis, posttraining as pt
from vlm.data import N_ANSWERS, QUESTION_SLICES


def test_projection_lands_on_the_simplex_and_leaves_its_points_alone():
    rng = np.random.default_rng(0)
    x = rng.normal(0.3, 0.6, size=(500, 6))
    p = pt.project_block(x)
    assert (p >= 0).all() and np.allclose(p.sum(1), 1.0, atol=1e-12)
    inside = rng.dirichlet(np.ones(4), size=50)
    assert np.allclose(pt.project_block(inside), inside, atol=1e-12)


def test_projection_is_the_nearest_point():
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 0.5, size=(40, 3))
    p = pt.project_block(x)
    others = rng.dirichlet(np.ones(3), size=4000)
    for i in range(len(x)):
        assert ((x[i] - p[i]) ** 2).sum() <= ((x[i] - others) ** 2).sum(1).min() + 1e-12
    assert np.allclose(pt.project_block(np.array([[0.5, 0.5, 0.5]])), [[1 / 3, 1 / 3, 1 / 3]])
    assert np.allclose(pt.project_block(np.array([[1.2, 0.1]])), [[1.0, 0.0]])
    assert np.allclose(pt.project_block(np.array([[0.0, 0.0, 0.0, 0.0]])), [[0.25] * 4])


def test_project_treats_every_question_separately():
    rng = np.random.default_rng(2)
    pred = rng.uniform(0, 1, size=(20, N_ANSWERS))
    out = pt.project(pred)
    for sl in QUESTION_SLICES.values():
        assert np.allclose(out[:, sl].sum(1), 1.0) and np.allclose(out[:, sl], pt.project_block(pred[:, sl]))


def test_filled_is_the_scorer_rule():
    pred = np.full((2, N_ANSWERS), 0.4)
    pred[0, 0], pred[1, 3], pred[1, 4] = np.nan, 1.7, -0.2
    out = pt.filled(pred)
    assert out[0, 0] == pytest.approx(1 / 3) and out[1, 3] == 1.0 and out[1, 4] == 0.0 and out[0, 5] == 0.4


def labels(n, rng):
    targets = rng.uniform(0, 1, size=(n, N_ANSWERS)).astype(np.float32)
    votes = np.full((n, len(QUESTION_SLICES)), 20, dtype=np.int32)
    votes[: n // 4, 1] = 0                                   # a question that a quarter of the rows never got
    targets[: n // 4, QUESTION_SLICES["disk-edge-on"]] = np.nan
    return targets, votes


def test_lines_recover_a_linear_distortion_and_skip_uncounted_cells():
    rng = np.random.default_rng(3)
    targets, votes = labels(400, rng)
    truth = np.nan_to_num(targets.astype(np.float64), nan=0.5)
    pred = 0.5 * truth + 0.2
    pred[:100, 3] = 0.9                                       # cells of that question must not enter the fit
    lines = pt.fit_lines(pred, targets, votes)
    for k, (a, b, cells) in enumerate(lines):
        assert a == pytest.approx(2.0, abs=1e-6) and b == pytest.approx(-0.4, abs=1e-6)
        assert cells == (300 if k in (3, 4) else 400)
    fixed = pt.apply_lines(pred, lines)
    mask = pt.counted(targets, votes)
    assert np.allclose(fixed[mask], truth[mask], atol=1e-6) and fixed.min() >= 0 and fixed.max() <= 1


def test_a_line_without_enough_data_is_the_identity():
    rng = np.random.default_rng(4)
    targets, votes = labels(8, rng)
    votes[:, 0] = 0
    votes[:2, 0] = 5                                         # two counted cells for the first question
    pred = rng.uniform(0, 1, size=targets.shape)
    pred[:, 29] = 0.3                                        # an answer with equal predictions
    lines = pt.fit_lines(pred, targets, votes)
    assert lines[0][:2] == (1.0, 0.0) and lines[0][2] == 2 and lines[29][:2] == (1.0, 0.0)


def test_pairs_give_what_the_paired_bootstrap_gives(monkeypatch):
    rng = np.random.default_rng(5)
    targets, votes = labels(120, rng)
    monkeypatch.setattr(pt, "labels", lambda split: (targets, votes))
    monkeypatch.setattr(analysis, "N_RESAMPLES", 400)
    preds = [rng.uniform(0, 1, size=targets.shape) for _ in range(4)]
    pairs, rows = pt.Pairs(), [{}, {}]
    pairs.add("test", rows[0], preds[0], preds[1])
    pairs.add("test", rows[1], preds[2], preds[3])
    pairs.items["test"] = [(r, sa, sb, c) for r, sa, sb, c in pairs.items["test"]]
    cells = pairs.items["test"][0][3]
    boot = analysis.resampled_rmse(np.stack([x for _, sa, sb, _ in pairs.items["test"] for x in (sa, sb)]), cells, 400, 0)
    for i, (a, b) in enumerate(((preds[0], preds[1]), (preds[2], preds[3]))):
        want = analysis.paired_bootstrap(a, b, targets, votes, 400, 0)
        got = analysis.summarise(want["delta"], boot[2 * i] - boot[2 * i + 1])
        assert got == want


def test_nothing_that_chooses_can_open_a_test_array():
    for split in ("test", "test_subset"):
        with pytest.raises(AssertionError):
            pt._val("cnn-search", "f", split)


def test_member_rules(monkeypatch):
    val = {("baseline", "recomputed_bn_best"): 0.197, ("baseline", "recomputed_bn_final"): 0.200,
           ("lfm25-vl-16b", "f"): 0.1783, ("smolvlm-256m", "f"): 0.1784, ("enc-siglip2", "f"): 0.1786,
           ("qwen35-08b", "f"): 0.2789, ("qwen35-08b", "f_second_start"): 0.1799, ("cnn-search", "f"): 0.1910,
           ("enc-dinov3", "f"): 0.1943, ("tf-search", "f"): 0.2206, ("qwen35-2b", "f"): 0.1783}
    pool = {("cnn-search", "f_bestval_kept"): 0.1740, ("cnn-search", "shared_f_bestval_kept"): 0.1739,
            ("cnn-search", "shared_f_bestval_seed1_kept"): 0.1742, ("tf-search", "shared_f_bestval_kept"): 0.1782,
            ("tf-search", "shared_f_bestval_seed1_kept"): 0.1778, ("enc-dinov3", "f_bestval_kept"): 0.1750}
    monkeypatch.setattr(pt, "recorded", lambda split: val if split == "val" else pool)
    have = {k: {"val", "test", "test_subset"} for k in val} | {k: {"val_pool", "test", "test_subset"} for k in pool}
    e = pt.ensembles(have)
    # the tie goes by job name
    assert e["E1"]["members"] == [("lfm25-vl-16b", "f"), ("qwen35-2b", "f"), ("smolvlm-256m", "f")]
    assert ("qwen35-08b", "f_second_start") in e["E2"]["members"] and ("qwen35-08b", "f") not in e["E2"]["members"]
    assert ("tf-search", "f") not in e["E2"]["members"] and len(e["E2"]["members"]) == 7
    # tf-search is not in E2
    assert e["E3"]["members"] == [("lfm25-vl-16b", "f"), ("enc-siglip2", "f"), ("cnn-search", "f")]
    assert e["E4"]["members"] == [("cnn-search", "shared_f_bestval_kept"), ("cnn-search", "shared_f_bestval_seed1_kept")]
    assert not e["E4"]["waiting"] and not e["E5"]["waiting"]
    assert e["E6"]["waiting"].startswith("not every later run")           # the more-data runs have no pool score yet
    full = dict(pool)
    for job, runs in pt.LATER.items():
        for run in runs:
            full.setdefault((job, run + "_kept"), 0.18)
    full[("tf-search", "shared_f_moredata_all_kept")] = 0.1770
    monkeypatch.setattr(pt, "recorded", lambda split: val if split == "val" else full)
    have |= {k: {"val_pool"} for k in full}
    e = pt.ensembles(have)
    assert not e["E6"]["waiting"]
    assert e["E6"]["members"] == [("cnn-search", "shared_f_bestval_kept"), ("tf-search", "shared_f_moredata_all_kept"),
                                  ("enc-dinov3", "f_bestval_kept")]
