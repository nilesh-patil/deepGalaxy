"""Tests of search/analyses.py on made-up labels with binomial votes."""

import numpy as np
import pytest

from search import analyses as an


def toy_labels(n_gal=4000, seed=0, split="test"):
    """Votes drawn around known fractions ``p``, some questions unasked."""
    from vlm.data import QUESTION_SLICES

    rng = np.random.default_rng(seed)
    lab = an.Labels.__new__(an.Labels)
    lab.split = split
    lab.ids = [f"g{i}" for i in range(n_gal)]
    p = np.zeros((n_gal, 30))
    y = np.full((n_gal, 30), np.nan)
    votes = rng.integers(0, 40, size=(n_gal, 10))
    votes[:, 0] = rng.integers(1, 40, size=n_gal)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        k = sl.stop - sl.start
        pj = rng.dirichlet(np.ones(k), size=n_gal)
        p[:, sl] = pj
        for g in range(n_gal):
            if votes[g, j] >= 1:
                y[g, sl] = rng.multinomial(votes[g, j], pj[g]) / votes[g, j]
    lab.y = y.astype(np.float32).astype(np.float64)   # float32 values, like the real labels
    lab.votes = votes
    lab.n = np.empty_like(y)
    for j, sl in enumerate(QUESTION_SLICES.values()):
        lab.n[:, sl] = votes[:, j:j + 1]
    lab.asked = (lab.n >= 1) & np.isfinite(y)
    lab.y32 = lab.y.astype(np.float32)
    return lab, p


def test_floor_cells():
    lab, _ = toy_labels(500)
    est = an.floor_cells(lab)
    assert (est[lab.asked & (lab.n == 1)] == 0).all()
    assert (est[~lab.asked] == 0).all()
    m = lab.asked & (lab.n >= 2)
    y, n = lab.y[m], lab.n[m]
    assert np.allclose(est[m], y * (1 - y) / (n - 1))


def test_floor_estimates_the_error_of_the_true_fractions():
    lab, p = toy_labels(6000, seed=1)
    m = lab.asked & (lab.n >= 2)
    err = ((p - np.where(lab.asked, lab.y, 0)) ** 2)[m].mean()
    est = an.floor_cells(lab)[m].mean()
    assert abs(est - err) < 0.03 * err   # unbiased for n >= 2


def test_resampled_sums_match_a_direct_bootstrap():
    rng = np.random.default_rng(5)
    x = rng.random(50)
    w = an.draws(50, 20, seed=7)
    assert (w.sum(1) == 50).all()
    s = an.Sums(w)
    s.CHUNK = 1
    s.add("x", x)
    s.add("y", 2 * x)
    s.run()
    p, b = s("x")
    assert np.isclose(p, x.sum())
    draws = np.random.default_rng(7)
    for i in range(20):
        idx = draws.integers(0, 50, 50)
        assert np.isclose(b[i], x[idx].sum())
    with pytest.raises(AssertionError):
        s.add("x", x)


def test_ranks_average_ties():
    assert an.rankdata(np.array([0.3, 0.1, 0.3, 0.2])).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert an.rankdata(np.array([[2.0, 1.0], [1.0, 2.0]])).tolist() == [[2.0, 1.0], [1.0, 2.0]]


def test_a1_tables(tmp_path, monkeypatch):
    import csv

    lab, p = toy_labels(800, seed=2)
    sub, psub = toy_labels(200, seed=3, split="test_subset")
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab, "test_subset": sub})
    perfect = an.Set("toy", "perfect", "toy", "test", p, "stored predictions")
    mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (800, 1)), "mean")
    with_nan = p.copy()
    with_nan[0, 0] = np.nan
    broken = an.Set("toy", "nan", "toy", "test", with_nan, "stored predictions")
    sub_mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test_subset", np.tile(np.nanmean(sub.y, 0), (200, 1)), "m")
    only_sub = an.Set("toy", "subset_only", "toy", "test_subset", np.full((200, 30), 0.3), "stored predictions")
    names = {"toy/perfect", "toy/nan", "mean predictor/train_answer_means"}
    an.a1([("test", [perfect, mean, broken], names), ("test_subset", [sub_mean, only_sub], {"toy/subset_only"})],
          finals={"toy/perfect", "toy/nan"}, n_resamples=50)
    rows = list(csv.DictReader(open(tmp_path / "noise_floor_by_model.csv")))
    by = {r["set"]: r for r in rows}
    assert by["toy/perfect"]["n_cells"] == str(int(lab.asked.sum()))
    assert float(by["toy/perfect"]["gap_closed_F_lo"]) > 0.9
    assert float(by["mean predictor/train_answer_means"]["gap_closed_F_lo"]) == 0
    assert by["toy/nan"]["n_missing"] == "1" and by["toy/nan"]["marked"]
    assert {r["split"] for r in rows} == {"full test split", "test subset"}
    assert by["toy/subset_only"]["split"] == "test subset"
    assert all(r["decided_after_test_scores_seen"] == "yes" for r in rows)
    shares = sum(float(by["toy/perfect"][f"share_sq_error_{g}"]) for g in ("C1", "C2-9", "C10+"))
    assert abs(shares - 1) < 1e-9
    floor = {(r["split"], r["question"], r["stratum"]): r for r in csv.DictReader(open(tmp_path / "noise_floor.csv"))}
    top = floor[("full test split", "all", "C")]
    assert float(top["F_hi"]) >= float(top["F_lo"])
    assert top["F_hi_set"] == "toy/perfect"   # the true fractions have the lowest MSE on the n = 1 cells
    assert float(floor[("full test split", "all", "C1")]["F_lo"]) == 0
    assert floor[("full test split", "all", "C10+")]["F_hi"] == floor[("full test split", "all", "C10+")]["F_lo"]
    assert float(top["F_lo_lo"]) <= float(top["F_lo"]) <= float(top["F_lo_hi"])
    votes = list(csv.DictReader(open(tmp_path / "noise_floor_by_votes.csv")))
    assert {r["best_set"] for r in votes} == {"toy/perfect"}
    assert all(r["F_lo"] == "" for r in votes if r["n_bin"] == "1")
    ranks = list(csv.DictReader(open(tmp_path / "rank_bootstrap.csv")))
    assert {(r["final"], r["cells"]) for r in ranks} == {(f, c) for f in ("toy/perfect", "toy/nan") for c in ("C", "C10+")}
    assert all(r["label"] == "post hoc" for r in ranks if r["cells"] == "C10+")
    od = list(csv.DictReader(open(tmp_path / "overdispersion.csv")))
    alls = [r for r in od if r["level"] == "all answers"]
    assert len(alls) == 1 and 0.7 < float(alls[0]["ratio"]) < 1.3   # near 1 for binomial votes


def test_the_scorer_check_fails_loudly():
    lab, p = toy_labels(100, seed=4)
    s = an.Set("toy", "x", "toy", "test", p, "stored predictions")
    mse = float(((s.f - np.where(lab.asked, lab.y, 0)) ** 2)[lab.asked].mean())
    an.check_scorer(s, lab, mse)
    with pytest.raises(AssertionError):
        an.check_scorer(s, lab, mse + 1e-6)


def test_a2_tables(tmp_path, monkeypatch):
    import csv

    lab, p = toy_labels(600, seed=6)
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    rng = np.random.default_rng(6)
    noisy = np.clip(p + rng.normal(0, 0.05, p.shape), 0, 1)
    good = an.Set("toy", "f", "toy", "test", noisy, "stored predictions")
    flat = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (600, 1)), "mean")
    text = noisy.copy()
    text[:400, :] = np.nan   # two thirds of the galaxies unreadable
    unread = an.Set("toy", "o", "toy", "test", text, "stored predictions")
    an.a2([("test", [good, flat, unread], {"toy/f", "toy/o", "mean predictor/train_answer_means"})], n_resamples=40)
    dec = {(r["set"], r["scope"]): r for r in csv.DictReader(open(tmp_path / "error_decomposition.csv"))}
    top = dec[("toy/f", "all")]
    total = float(top["bias2"]) + float(top["scale2"]) + float(top["unexplained"])
    assert abs(total - float(top["mse"])) < 1e-12
    m = dec[("mean predictor/train_answer_means", "all")]
    assert float(m["scale2"]) == 0 and dec[("mean predictor/train_answer_means", "smooth-or-featured-gz2_smooth_fraction")]["sd_f_zero"] == "yes"
    const = {(r["set"], r["reading"], r["scope"]): r for r in csv.DictReader(open(tmp_path / "own_constant_test.csv"))}
    assert const[("toy/f", "a", "all")]["verdict"] == "beats its own constant"
    assert const[("mean predictor/train_answer_means", "b", "all")]["one_answer_vector"] == "yes"
    assert const[("mean predictor/train_answer_means", "b", "all")]["within_margin_of_own_constant"] == "yes"
    assert const[("toy/o", "b", "all")]["unreadable"] == "yes"
    for reading in "ab":   # equal to its own constant, so zero in every resample
        r = const[("mean predictor/train_answer_means", reading, "all")]
        assert float(r["mse_minus_mse_own_constant_lo"]) == float(r["mse_minus_mse_own_constant_hi"]) == 0
        assert r["verdict"] == "undecided"
    sig = {r["set"]: r for r in csv.DictReader(open(tmp_path / "prompt_signal.csv"))}
    assert float(sig["toy/f"]["mean_r"]) > 0.5 and sig["mean predictor/train_answer_means"]["mean_r"] == ""
    rows = list(csv.DictReader(open(tmp_path / "parsing.csv")))
    parse = [r for r in rows if r["level"] == "all"]
    assert [r["set"] for r in parse] == ["toy/o"] and abs(float(parse[0]["share_values_unparsed"]) - 2 / 3) < 1e-12
    per_q = [r for r in rows if r["level"] == "question"]
    assert per_q and all(0 <= float(r["argmax_accuracy"]) <= 1 for r in per_q)
    assert all(int(r["argmax_galaxies_ties_left_out"]) <= int(r["argmax_galaxies"]) for r in per_q)
    cal = [r for r in csv.DictReader(open(tmp_path / "calibration.csv")) if r["level"] == "reliability" and r["scope"] == "all"]
    assert {r["set"] for r in cal} == {"toy/f", "toy/o", "mean predictor/train_answer_means"}
    assert all(float(r["REL"]) >= 0 for r in cal)


def test_same_recipe_pairs():
    assert an.same_recipe("cnn-search/shared_f_bestval_kept", "cnn-search/shared_f_bestval_seed1_kept")
    assert not an.same_recipe("cnn-search/shared_f_bestval_kept", "cnn-search/shared_f_bestval_seed1_last")
    assert not an.same_recipe("cnn-search/shared_f_bestval_kept", "tf-search/shared_f_bestval_seed1_kept")


def test_a3_tables(tmp_path, monkeypatch):
    import csv

    lab, p = toy_labels(500, seed=8)
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    rng = np.random.default_rng(8)
    a = an.Set("toy", "a_kept", "toy", "test", np.clip(p + rng.normal(0, 0.05, p.shape), 0, 1), "stored predictions")
    b = an.Set("toy", "a_seed1_kept", "toy", "test", np.clip(p + rng.normal(0, 0.05, p.shape), 0, 1), "stored predictions")
    mean = np.mean([a.f, b.f], axis=0)
    e = an.Set("ensemble", "E1", "ensemble", "test", mean, "ensemble: plain mean")
    monkeypatch.setattr(an, "ensemble_members", lambda: {"E1": [("toy", "a_kept"), ("toy", "a_seed1_kept")]})
    an.a3([("test", [a, b, e], {"toy/a_kept", "toy/a_seed1_kept", "ensemble/E1"})], n_resamples=40)
    rows = {(r["set_a"], r["set_b"]): r for r in csv.DictReader(open(tmp_path / "residual_correlation.csv"))}
    r = rows[("toy/a_kept", "toy/a_seed1_kept")]
    assert r["pair"] == "same recipe, different seed"
    # the two sets share the label noise alone, so the raw residuals correlate and the corrected ones hardly do
    assert float(r["corr_raw"]) > 0.3 and abs(float(r["rho_star_F_lo"])) < float(r["corr_raw"])
    ens = list(csv.DictReader(open(tmp_path / "ensemble_algebra.csv")))
    assert len(ens) == 1 and float(ens[0]["mse_ensemble"]) <= float(ens[0]["mean_member_mse"])
    assert float(ens[0]["diversity"]) > 0


def test_pool_kinds_leave_out_runs_that_read_the_1700():
    assert an.pool_kind("qwen35-2b", "p")[2] is False
    assert an.pool_kind("cnn-search", "shared_f_bestval_kept")[2] is True
    assert an.pool_kind("enc-dinov3", "f_bestval_kept_tta")[2] is True
    assert an.pool_kind("cnn-search-dspy", "f_bestval_last")[2] is True
    assert an.pool_kind("tf-search", "shared_f_bestval_last")[2] is False
    assert "second 300" in an.pool_kind("qwen35-9b", "t")[1]


def test_a6_tables_on_true_fractions(tmp_path, monkeypatch):
    """The true fractions sit at the counting limit: mean z^2 near 1, and a likelihood between the entropy of the labels
    and that of the mean predictor."""
    import csv

    lab, p = toy_labels(1500, seed=6)
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    monkeypatch.setattr(an, "first_comparison_finals", lambda: {"toy/perfect"})
    perfect = an.Set("toy", "perfect", "toy", "test", np.clip(p, 0.02, 0.98), "stored predictions")
    mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (1500, 1)), "mean")
    split_sets = [("test", [perfect, mean], {"toy/perfect", "mean predictor/train_answer_means"})]
    an.a6(split_sets, n_resamples=50)
    z = {(r["set"], r["question"], r["min_votes"]): r for r in csv.DictReader(open(tmp_path / "normalised_errors.csv"))}
    assert 0.8 < float(z[("toy/perfect", "all", "2")]["mean_z2"]) < 1.25
    nll = {(r["set"], r["question"], r["min_votes"]): r for r in csv.DictReader(open(tmp_path / "count_likelihood.csv"))}
    r = nll[("toy/perfect", "all", "2")]
    assert float(r["label_entropy_per_vote"]) < float(r["nll_per_vote"]) < float(r["mean_predictor_nll_per_vote"])
    conf = list(csv.DictReader(open(tmp_path / "confident_accuracy.csv")))
    assert all(0 <= float(c["accuracy"]) <= 1 for c in conf)
    an.a8(split_sets, n_resamples=50)
    pop = list(csv.DictReader(open(tmp_path / "population_check.csv")))
    assert {r["binned_by"] for r in pop} == {"none"} and len(pop) == 6


def test_a7_table(tmp_path, monkeypatch):
    import csv

    lab, p = toy_labels(600, seed=10)
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    monkeypatch.setattr(an, "first_comparison_finals", lambda: {"toy/perfect"})
    perfect = an.Set("toy", "perfect", "toy", "test", p, "stored predictions")
    mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (600, 1)), "mean")
    an.a7([("test", [perfect, mean], {"toy/perfect", "mean predictor/train_answer_means"})], n_resamples=50)
    cum = {r["set"]: r for r in csv.DictReader(open(tmp_path / "cumulative_scoring.csv"))}
    assert cum["toy/perfect"]["rank_among_finals_cumulative_i"] == "1.0"
    assert "Paths: smooth-or-featured: first" in cum["toy/perfect"]["note"]


def test_tree_reach_follows_the_tree():
    from vlm.data import QUESTION_SLICES

    rng = np.random.default_rng(8)
    f = np.empty((5, 30))
    for sl in QUESTION_SLICES.values():
        f[:, sl] = rng.dirichlet(np.ones(sl.stop - sl.start), size=5)
    reach, _ = an.tree_reach(f, normalise=False)
    q = list(QUESTION_SLICES)
    col = lambda qq, i: QUESTION_SLICES[qq].start + i   # noqa: E731
    assert np.allclose(reach[:, q.index("smooth-or-featured")], 1)
    assert np.allclose(reach[:, q.index("disk-edge-on")], f[:, col("smooth-or-featured", 1)])
    assert np.allclose(reach[:, q.index("has-spiral-arms")], reach[:, q.index("bar")])   # bar yes + no = 1
    # everything but artifacts reaches something-odd
    assert np.allclose(reach[:, q.index("something-odd")], 1 - f[:, col("smooth-or-featured", 2)])


def test_counts_must_be_whole_votes():
    lab, _ = toy_labels(50, seed=9)
    assert (an.counts_of(lab) >= 0).all()
    lab.y = lab.y + np.where(lab.asked, 0.3 / np.maximum(lab.n, 1), 0)
    with pytest.raises(AssertionError):
        an.counts_of(lab)


def test_superseded_sets_say_so(tmp_path, monkeypatch):
    rows = [dict(job="m", stage="p_superseded", approach="search (variant A)",
                 variant="superseded winner of the search", note="superseded: winner before the search was reopened"),
            dict(job="m", stage="p", approach="search (variant A)", variant="the search's saved winner", note="")]
    assert [an.superseded(r) for r in rows] == [True, False]
    monkeypatch.setattr(an, "approach_rows", lambda: {(r["job"], r["stage"]): r for r in rows})
    monkeypatch.setattr(an, "ensemble_members", lambda: {})
    monkeypatch.setattr(an.predictions, "have", lambda job, stage, split: True)
    from vlm.score import _uniform_fallback
    width = len(_uniform_fallback())
    monkeypatch.setattr(an.predictions, "load", lambda job, stage, split: np.full((2, width), 0.5))
    sets = {s.name: s for s in an.sets_for("val")}
    assert an.SUPERSEDED in sets["m/p_superseded"].note and an.SUPERSEDED in sets["m/p_superseded"].approach
    assert sets["m/p"].note == "" and sets["m/p"].approach == "search (variant A)"


CORRELATION_COLUMNS = ("mean_r", "mean_r_lo", "mean_r_hi", "mean_r_missing_as_0", "mean_r_missing_as_0_lo",
                       "mean_r_missing_as_0_hi", "mean_r_missing_as_0_lo_resamples_left_out",
                       "mean_r_missing_as_0_hi_resamples_left_out", "mean_r_lo_counted_as_0", "mean_r_hi_counted_as_0")


def correlations_in_range(rows):
    bad = [(r["set"], c, r[c]) for r in rows for c in CORRELATION_COLUMNS
           if r.get(c, "") != "" and not (np.isfinite(float(r[c])) and abs(float(r[c])) <= 1)]
    assert not bad, bad


def test_signal_where_an_answer_is_constant_in_some_resamples(tmp_path, monkeypatch):
    """One answer is constant except on galaxy 7, so its r is undefined in resamples that miss that galaxy. The stored
    bounds are compared with a direct computation."""
    import csv

    n_gal, n_res = 300, 200
    lab, p = toy_labels(n_gal, seed=12)
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    rng = np.random.default_rng(12)
    f = np.clip(p + rng.normal(0, 0.05, p.shape), 0, 1)
    f[:, 0] = 0.4
    f[7, 0] = 0.9                   # smooth-or-featured is asked of every galaxy
    s = an.Set("toy", "p", "toy", "test", f, "stored predictions")
    an.a2([("test", [s], {"toy/p"})], n_resamples=n_res)
    rows = list(csv.DictReader(open(tmp_path / "prompt_signal.csv")))
    correlations_in_range(rows)
    row = rows[0]

    w = an.draws(n_gal, n_res)
    assert int(row["n_resamples_answer_constant"]) == int((w[:, 7] == 0).sum()) > 0
    asked = lab.asked
    nb = w @ asked.astype(float)
    wb = nb / nb.sum(1, keepdims=True)
    r1, r1b = np.empty(n_res), np.empty(n_res)
    for b in range(n_res):
        r = np.full(30, np.nan)
        for a in range(30):
            m = asked[:, a] & (w[b] > 0)
            x, y, c = f[m, a], lab.y[m, a], w[b, m]
            if np.ptp(x) == 0:
                continue
            mx, my = np.average(x, weights=c), np.average(y, weights=c)
            r[a] = np.average((x - mx) * (y - my), weights=c) / np.sqrt(
                np.average((x - mx) ** 2, weights=c) * np.average((y - my) ** 2, weights=c))
        d = np.isfinite(r)
        r1[b] = (wb[b] * np.where(d, r, 0.0)).sum()
        r1b[b] = (wb[b, d] * r[d]).sum() / wb[b, d].sum()
    lo, hi = an.ci(r1)
    assert abs(float(row["mean_r_missing_as_0_lo"]) - lo) < 1e-9 and abs(float(row["mean_r_missing_as_0_hi"]) - hi) < 1e-9
    lo, hi = an.ci(r1b)
    assert abs(float(row["mean_r_lo"]) - lo) < 1e-9 and abs(float(row["mean_r_hi"]) - hi) < 1e-9
    lo, hi = an.ci(r1[w[:, 7] > 0])
    assert abs(float(row["mean_r_missing_as_0_lo_resamples_left_out"]) - lo) < 1e-9
    assert abs(float(row["mean_r_missing_as_0_hi_resamples_left_out"]) - hi) < 1e-9
    # no answer is constant over all cells, so both statistics treat it alike
    assert abs(float(row["mean_r_lo_counted_as_0"]) - float(row["mean_r_missing_as_0_lo"])) < 1e-12
    assert "A2 addendum" in row["note"]
    dec = {r["scope"]: r for r in csv.DictReader(open(tmp_path / "error_decomposition.csv"))}
    assert "A2 addendum" in dec["smooth-or-featured-gz2_smooth_fraction"]["note"] and "A2 addendum" in dec["all"]["note"]
    assert "A2 addendum" not in dec["bar-gz2_yes_fraction"]["note"]


def test_constant_in_resample_is_exact():
    """Constant at the most frequent value, or at another value when all other cells are undrawn."""
    f = np.array([[0.1], [0.1], [0.1], [0.5], [0.5]]) * np.ones((1, 30))
    asked = np.ones((5, 30), bool)
    w = np.array([[1, 2, 2, 0, 0], [0, 0, 0, 3, 2], [1, 0, 0, 1, 3], [5, 0, 0, 0, 0]], float)
    undrawn = (w == 0).astype(float) @ asked.astype(float)
    flat = np.zeros(30, bool)
    flat[5] = True
    out = an.constant_in_resample(w, undrawn, f, asked, flat)
    assert out[:, 0].tolist() == [True, True, False, True] and not out[:, 5].any()


def test_stored_prompt_signal_correlations_in_range():
    import csv

    path = an.TABLES / "prompt_signal.csv"
    if not path.exists():
        pytest.skip("no stored prompt_signal.csv")
    correlations_in_range(list(csv.DictReader(open(path))))


def test_floor_note_on_strata_missing_from_some_resamples(tmp_path, monkeypatch):
    """The bar 40+ stratum has cells in two galaxies, so some resamples miss it. The note must give their number, and
    strata drawn in every resample must have no such note."""
    import csv
    import re

    from vlm.data import QUESTION_SLICES

    n_gal, n_res = 400, 60
    lab, p = toy_labels(n_gal, seed=14)
    sl = QUESTION_SLICES["bar"]
    lab.n[:, sl] = np.where(lab.asked[:, sl], 25, lab.n[:, sl])
    rare = np.where(lab.asked[:, sl.start])[0][:2]
    lab.n[rare, sl] = 50                                    # bar 40+: two galaxies
    lab.votes[:, list(QUESTION_SLICES).index("bar")] = lab.n[:, sl.start]
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    s = an.Set("toy", "f", "toy", "test", p, "stored predictions")
    mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (n_gal, 1)), "mean")
    an.a1([("test", [s, mean], {"toy/f", "mean predictor/train_answer_means"})], finals={"toy/f"}, n_resamples=n_res)
    w = an.draws(n_gal, n_res)
    limits = {name: (lo, hi) for name, lo, hi in an.STRATA + an.N_BINS[1:]}
    limits["1"] = (1, 1)
    noted = 0
    for table, col in (("noise_floor.csv", "stratum"), ("noise_floor_by_votes.csv", "n_bin")):
        for r in csv.DictReader(open(tmp_path / table)):
            lo, hi = limits["C1" if r[col] == "1" and table == "noise_floor_by_votes.csv" else r[col]]
            cols = QUESTION_SLICES[r["question"]] if r["question"] != "all" else slice(0, 30)
            per_galaxy = an.stratum_mask(lab, lo, hi)[:, cols].sum(1)
            empty = int(((w @ per_galaxy) == 0).sum())
            m = re.search(r"(\d+) of (\d+) resamples draw none of this stratum's cells", r["note"])
            assert (int(m.group(1)) if m else 0) == empty, (table, r["question"], r[col])
            noted += bool(m)
    assert noted >= 2   # bar 40+ in both tables


def test_subset_rows_say_where_full_test_sets_come_from(tmp_path, monkeypatch):
    """Test-subset rows that depend on F_hi use full-test passes cut to the subset and say so."""
    import csv

    lab, p = toy_labels(400, seed=2)
    sub, psub = toy_labels(200, seed=3, split="test_subset")
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab, "test_subset": sub})
    full = an.Set("toy", "perfect", "toy", "test", p, "stored predictions")
    mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (400, 1)), "mean")
    sub_mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test_subset", np.tile(np.nanmean(sub.y, 0), (200, 1)), "m")
    only_sub = an.Set("toy", "subset_only", "toy", "test_subset", psub, "stored predictions")
    splits = [("test", [full, mean], {"toy/perfect", "mean predictor/train_answer_means"}),
              ("test_subset", [sub_mean, only_sub], {"toy/subset_only"})]
    an.a1(splits, finals={"toy/perfect"}, n_resamples=20)
    an.a2(splits, n_resamples=20)
    seen = set()
    for table in ("noise_floor.csv", "noise_floor_by_model.csv", "error_decomposition.csv"):
        for r in csv.DictReader(open(tmp_path / table)):
            subset = r["split"] == an.common("test_subset", 1)["split"]
            assert (an.SUBSET_PASS_NOTE in r["note"]) == subset, (table, r["split"])
            seen.add((table, subset))
    assert len(seen) == 6


def test_ensemble_cut_note_counts_the_galaxies_that_differ(monkeypatch):
    ids_full, ids_sub = [f"g{i}" for i in range(6)], ["g4", "g1", "g2"]
    full = {("a", "f"): np.arange(6 * 30, dtype=float).reshape(6, 30) / 1000, ("b", "f"): np.full((6, 30), 0.2)}
    sub = {k: v[[4, 1, 2]].copy() for k, v in full.items()}
    sub[("a", "f")][1, 3] += 0.01                       # one galaxy of one member differs
    monkeypatch.setattr(an, "_ENSEMBLE_CUT", {})
    monkeypatch.setattr(an, "ensemble_members", lambda: {"E1": [("a", "f"), ("b", "f")], "E2": [("b", "f")],
                                                         "E3": [("a", "f"), ("c", "f")]})
    monkeypatch.setattr(an.predictions, "ids", lambda split: ids_full if split == "test" else ids_sub)
    monkeypatch.setattr(an.predictions, "have", lambda j, st, split: (j, st) in full)
    monkeypatch.setattr(an.predictions, "load", lambda j, st, split: (full if split == "test" else sub)[(j, st)])
    note = an.ensemble_cut_note("test_subset", ["ensemble/E1", "ensemble/E2", "ensemble/E3", "toy/f"])
    assert "ensemble/E1" in note and "differ in 1 galaxies (members a/f)" in note
    assert "ensemble/E2" in note and "agree on every galaxy" in note
    assert "ensemble/E3" not in note                    # member c has no full-test file
    assert an.ensemble_cut_note("test", ["ensemble/E1"]) == ""


def test_listed_finals_and_both_readings_ranked(tmp_path, monkeypatch):
    import csv

    assert an.listed_finals({"a/f", "a/o", "a/f20", "qwen35-08b/f_second_start", "baseline/as_trained_best",
                             "b/p", "ensemble/E1"}) == {"a/f", "qwen35-08b/f_second_start", "baseline/as_trained_best"}
    lab, p = toy_labels(300, seed=4)
    monkeypatch.setattr(an, "TABLES", tmp_path)
    monkeypatch.setattr(an, "_LABELS", {"test": lab})
    rng = np.random.default_rng(4)
    sets = [an.Set("toy", st, "toy", "test", np.clip(p + rng.normal(0, sd, p.shape), 0, 1), "stored predictions")
            for st, sd in (("f", 0.02), ("o", 0.05), ("d", 0.1))]
    mean = an.Set(*an.MEAN_PREDICTOR, "mean predictor", "test", np.tile(np.nanmean(lab.y, 0), (300, 1)), "mean")
    names = {s.name for s in sets} | {"mean predictor/train_answer_means"}
    an.a1([("test", sets + [mean], names)], finals={"toy/f", "toy/o", "toy/d"}, n_resamples=30)
    rows = list(csv.DictReader(open(tmp_path / "rank_bootstrap.csv")))
    rule = [r for r in rows if r["finals_reading"] == an.FINALS_RULE]
    listed = [r for r in rows if r["finals_reading"] == an.FINALS_LIST]
    assert {r["n_ranked"] for r in rule} == {"3"} and {r["final"] for r in rule} == {"toy/f", "toy/o", "toy/d"}
    assert {r["n_ranked"] for r in listed} == {"1"} and {r["final"] for r in listed} == {"toy/f"}
    assert all(r["rank"] == "1.0" and an.FINALS_NOTE in r["note"] for r in listed)
    assert rows.index(rule[-1]) < rows.index(listed[0])   # the rule's rows come first


def test_places_agree_counts_the_shared_leading_places():
    from search.analyses import places_agree
    rule = {"a": 1, "b": 2, "x": 3, "c": 4}
    assert places_agree(rule, {"a": 1, "b": 2, "c": 3}) == 2
    assert places_agree({"a": 1, "b": 2}, {"a": 1, "b": 2}) == 2
    assert places_agree({"b": 1, "a": 2}, {"a": 1, "b": 2}) == 0
    assert places_agree({"a": 1.5, "b": 1.5}, {"a": 1.5, "b": 1.5}) == 0


def test_stored_leakage_part_c_accounts_for_every_dropped_row():
    """The counts add up to the lines of extra/splits/dropped.txt."""
    import csv
    from pathlib import Path

    path = an.TABLES / "leakage_check.csv"
    if not path.exists():
        pytest.skip("no stored leakage_check.csv")
    listed = Path(__file__).resolve().parents[1] / "extra" / "splits" / "dropped.txt"
    n_lines = sum(1 for line in open(listed) if line.strip())
    rows = [r for r in csv.DictReader(open(path)) if r["part"] == "c" and r["split"] == "dropped" and r["expected"] != ""]
    total = [r for r in rows if r["set"] == "all"]
    assert len(total) == 1 and int(total[0]["rows"]) == int(total[0]["expected"]) == n_lines
    assert sum(int(r["rows"]) for r in rows if r["set"] != "all") == n_lines
    assert all(r["rows"] == r["expected"] for r in rows)
