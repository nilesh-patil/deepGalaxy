"""The approaches table (search/approaches.py): top-answer scores on a case worked by hand, the rows of the table, and
step times read from a queue log.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from search import approaches
from vlm.data import N_ANSWERS, QUESTION_SLICES

REPO = Path(__file__).resolve().parent.parent


def test_top_answer_accuracy_and_macro_f1_on_a_case_worked_by_hand():
    slices = list(QUESTION_SLICES.values())
    first = slices[0]
    assert first.stop - first.start == 3                    # the case below needs a question of three answers
    n = 6
    targets = np.zeros((n, N_ANSWERS))
    for sl in slices[1:]:
        targets[:, sl.start] = 1.0                          # everyone chose the first answer of the other questions
    votes = np.full((n, len(slices)), 20)
    true_top = [0, 0, 1, 1, 2, 0]
    for g, a in enumerate(true_top):
        targets[g, first.start + a] = 0.6
        targets[g, first.start + (a + 1) % 3] = 0.4
    votes[4, 0] = 5                                         # galaxy 4 has too few votes on the question
    pred = targets.copy()                                   # perfect, except for the first question
    pred[0, first] = [0.7, 0.2, 0.1]                        # top 0, true 0
    pred[1, first] = [0.1, 0.8, 0.1]                        # top 1, true 0
    pred[2, first] = [0.3, 0.4, 0.3]                        # top 1, true 1
    pred[3, first] = [5.0, 7.0, -1.0]                       # clipped to [1, 1, 0], first of the tie; top 0, true 1
    pred[4, first] = [0.0, 0.0, 1.0]                        # left out
    pred[5, first] = np.nan                                 # filled with 1/3 each, first of the tie; top 0, true 0
    last = slices[-1]
    votes[:, -1] = 0                                        # nobody was asked the last question
    targets[:, last] = np.nan
    m = approaches.top_answer_metrics(pred, targets, votes)
    q = m["per_question"][list(QUESTION_SLICES)[0]]
    # answer 0: true for galaxies 0, 1, 5, predicted for 0, 3, 5, so TP 2, FP 1, FN 1 and F1 4/6
    # answer 1: true for 2, 3, predicted for 1, 2, so TP 1, FP 1, FN 1 and F1 2/4
    # answer 2: neither predicted nor true, so not in the mean
    assert q["n"] == 5 and q["accuracy"] == pytest.approx(3 / 5) and q["macro_f1"] == pytest.approx((4 / 6 + 2 / 4) / 2)
    assert m["questions"] == len(slices) - 1 and list(QUESTION_SLICES)[-1] not in m["per_question"]
    others = len(slices) - 2                                # all perfect
    assert m["accuracy"] == pytest.approx((3 / 5 + others) / (others + 1))
    assert m["macro_f1"] == pytest.approx((7 / 12 + others) / (others + 1))


def test_an_answer_that_is_only_predicted_counts_with_f1_zero():
    slices = list(QUESTION_SLICES.values())
    targets = np.zeros((4, N_ANSWERS))
    for sl in slices:
        targets[:, sl.start] = 1.0
    pred = targets.copy()
    pred[0, slices[0]] = [0.0, 0.0, 1.0]                    # answer 2 predicted once, never true
    m = approaches.top_answer_metrics(pred, targets, np.full((4, len(slices)), 10))
    q = m["per_question"][list(QUESTION_SLICES)[0]]
    assert q["accuracy"] == pytest.approx(3 / 4) and q["macro_f1"] == pytest.approx((6 / 7 + 0.0) / 2)   # answer 0: TP 3, FN 1


@pytest.fixture(scope="module")
def rows():
    if not (REPO / "results" / "tables" / "stages.csv").exists():
        pytest.skip("no results/ in this checkout")
    return approaches.build(None)                           # without labels the top-answer columns stay empty


def test_one_row_per_approach_model_and_variant(rows):
    outside = (3, 5, approaches.POSTTRAINING)   # rows that do not come from stages.csv
    keys = [(r["order"], r["job"], r["variant"]) for r in rows if r["order"] != approaches.POSTTRAINING]
    assert len(keys) == len(set(keys))
    assert all(r["approach"] == approaches.APPROACHES[r["order"]] and r["variant"] for r in rows)
    with open(REPO / "results" / "tables" / "stages.csv", newline="") as fh:
        stages = {(r["job"], r["stage"]) for r in csv.DictReader(fh) if r["stage"] not in approaches.PROGRAM_STAGES}
    in_table = [(r["job"], r["stage"]) for r in rows if r["order"] not in outside]
    assert sorted(in_table) == sorted(stages)
    assert {r["order"] for r in rows} >= set(range(1, 11))
    for r in rows:
        later = r["stage"].endswith(("_kept", "_last"))
        again = r["job"] in approaches.SEARCH_VARIANTS   # the repeated file searches
        assert r["decided_after_test_scores_seen"] == ("yes" if later or again or r["order"] in outside else "no")
        assert not again or r["order"] == approaches.POSTTRAINING or r["variant"].startswith(approaches.SEARCH_VARIANTS[r["job"]])
        # only later runs have a stage clock
        assert r.get("gpu_hours") is None or (later or r["order"] == approaches.POSTTRAINING)
        assert not (r.get("test_rmse") is not None and r.get("test_subset_rmse") is None and r["order"] != approaches.POSTTRAINING)


def test_the_summary_counts_the_rows_of_the_table(rows):
    table = approaches.summary(rows)
    assert [s["order"] for s in table] == list(range(1, 12)) and sum(s["rows"] for s in table) == len(rows)
    for s in table:
        mine = [r["test_subset_rmse"] for r in rows if r["order"] == s["order"] and r["test_subset_rmse"] is not None
                and not approaches.is_superseded(r)]
        assert s["rows_with_test_subset_rmse"] == len(mine)
        if mine:
            assert s["best_test_subset_rmse"] == min(mine) and s["worst_test_subset_rmse"] == max(mine)
            assert min(mine) <= s["median_test_subset_rmse"] <= max(mine)
        assert s["rows_with_gpu_hours"] + s["rows_without_gpu_hours"] == s["rows"]


def test_step_times_from_a_queue_log_are_differences_only(tmp_path):
    from search import gpu_time as export
    (tmp_path / "queue.txt").write_text(
        "train_a | 150 | jax | rerun-ladder some-job bestval --shared --out runs/some-job/sl_f_bestval | runs/some-job/sl_f_bestval\n"
        "score_a | 40 | jax | rerun-ladder some-job bestval --shared --stored runs/some-job/sl_f_bestval --test --full-test --out runs/some-job/x | runs/some-job/x\n"
        "trial | 25 | jax | rerun-ladder some-job bestval --seconds 300 --out runs/p3/trial | runs/p3\n")
    (tmp_path / "driver_log.txt").write_text(
        "22:00:00 setup started\n22:01:10 setup over, rc 0\n"
        "22:02:00 trial started\n22:10:00 trial over, rc 0, records copied and checked\n"
        "22:30:00 train_a started\n22:40:00 VM restarted; queue resumes at train_a, from scratch\n22:45:00 train_a started\n"
        "23:50:00 train_a: waiting for the step that is running\n"
        "00:50:00 train_a over, rc 0, records copied and checked\n"
        "00:51:00 score_a started\n01:31:00 score_a: not over after 40 minutes\n01:31:05 score_a over, rc 96\n")
    steps = {s["step"]: s for s in export.queue_steps(tmp_path)}
    assert steps["setup"]["seconds"] == 70 and steps["setup"]["kind"] == "shared"
    assert steps["trial"]["seconds"] == 480 and steps["trial"]["job"] == "p3"
    assert steps["train_a"] == {"step": "train_a", "seconds": 2 * 3600 + 300, "rc": 0, "kind": "training", "job": "some-job",
                                "run": "sl_f_bestval", "starts": 2}           # from the last start, across midnight
    assert steps["score_a"]["kind"] == "scoring" and steps["score_a"]["rc"] == 96 and steps["score_a"]["seconds"] == 2405


def test_the_ladder_has_the_program_rows_of_both_variants_for_every_model(rows):
    """The program rows exist for every model, and a test column is empty only where stages.csv has no score."""
    with open(REPO / "results" / "tables" / "stages.csv", newline="") as fh:
        scored = {(r["job"], r["stage"], r["split"]): float(r["rmse"]) for r in csv.DictReader(fh)}
    models = {r["job"] for r in rows if r["order"] == 1}
    assert len(models) == 9
    for r in (r for r in rows if r["stage"] in approaches.SUPERSEDED_STAGES):   # marked rows
        assert r["order"] in (3, 5, approaches.POSTTRAINING) and approaches.SUPERSEDED_MARK in r["note"]
    superseded = [(r["job"], r["stage"]) for r in rows if approaches.is_superseded(r) and r["order"] != approaches.POSTTRAINING]
    assert len(superseded) == len(set(superseded))
    orders: dict = {}
    for r in rows:   # order 11 repeats rows of the others
        if r["order"] != approaches.POSTTRAINING:
            orders.setdefault((r["job"], r["stage"]), set()).add(r["order"])
    assert not {k: v for k, v in orders.items() if len(v) > 1}
    for stage, order in approaches.PROGRAM_ROWS.items():
        mine = {r["job"]: r for r in rows if r["order"] == order and r["stage"] == stage}
        assert set(mine) == models and all(r["stage"] == stage for r in mine.values())
        for job, r in mine.items():
            for split, col in (("test_subset", "test_subset_rmse"), ("test", "test_rmse")):
                assert r[col] == scored.get((job, stage, split))
                assert (f"{split}: {approaches.NOT_SCORED_YET}" in r["note"]) == (r[col] is None)
    order = [r["order"] for r in rows]
    assert order == sorted(order)


def test_an_empty_program_column_says_why():
    steps = {"2-hour run: reading 1": {}, "final: final_test": {"state": "stopped before the full test", "note": "over the guard"}}
    why = approaches.why_not_scored
    assert why("t", "test", {}, {}) == "not scored yet: the search has not ended"
    assert why("p", "test", {"job": "j"}, {}, superseded=True).startswith("not scored: the search was reopened")
    assert why("t", "test", {"job": "j"}, steps) == "not scored yet: the final's pass is stopped before the full test; over the guard"
    assert why("t", "test_subset", {"job": "j"}, steps) == "not scored yet: the final has not started (GEPA not done)"
    assert "not exported yet" in why("p", "test", {"job": "j"}, {})


def test_an_image_encoder_row_says_what_its_two_size_columns_count(tmp_path):
    info = {"kind": approaches.ENCODER_KIND, "numbers": {"encoder_params": 85660416, "linear_probe_trainable_params": 410654}}
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "record.json").write_text(json.dumps({"params_total": 86071070, "trainable_params": 86071070}))
    final = approaches.sizes("enc-x", "f", info, tmp_path, {})
    probe = approaches.sizes("enc-x", "linear_probe", info, tmp_path, {})
    assert (final["parameters"], final["trainable_parameters"]) == (86071070, 86071070)
    assert (probe["parameters"], probe["trainable_parameters"]) == (85660416, 410654)
    assert all(approaches.ENCODER_PARAMETERS_NOTE in r["note"] for r in (final, probe))
    model = approaches.sizes("m", "o", {"kind": approaches.MODEL_KIND, "model_params": 1000}, tmp_path, {})
    assert approaches.ENCODER_PARAMETERS_NOTE not in model["note"]
