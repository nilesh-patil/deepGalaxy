"""Stored weights must reach a predict that keeps its weights in its own arrays (Holders in cnn/readings.py).

The toy candidate updates a list of arrays, copies it into the model at the end of training and reads the list in
predict. Weights loaded into the model alone would change nothing for it.
"""

import numpy as np
import pytest

from cnn import readings as rd


class Var:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    @property
    def shape(self):
        return self.value.shape

    def assign(self, x):
        self.value = np.asarray(x, dtype=np.float32)


class Model:
    def __init__(self, shapes, state_shapes=()):
        self.trainable_variables = [Var(np.zeros(s)) for s in shapes]
        self.non_trainable_variables = [Var(np.zeros(s)) for s in state_shapes]


X = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)


def own_arrays_candidate(seed=1):
    """Like the transformer winner: its own list, copied into the model at the end, read by predict."""
    model = Model([(3, 2), (2,)])
    rng = np.random.default_rng(seed)
    box = {"tv": [rng.normal(size=(3, 2)).astype(np.float32), rng.normal(size=(2,)).astype(np.float32)]}
    for var, val in zip(model.trainable_variables, box["tv"]):
        var.assign(val)
    final_tv = box["tv"]

    def infer(tv, x):
        return x @ tv[0] + tv[1]

    def predict(x):
        return infer(final_tv, x)

    return model, predict


def model_candidate(seed=1):
    """Like files that use train_on_batch: predict reads the model's variables."""
    model = Model([(3, 2), (2,)])
    rng = np.random.default_rng(seed)
    for var in model.trainable_variables:
        var.assign(rng.normal(size=var.shape))

    def predict(x):
        w, b = (v.value for v in model.trainable_variables)
        return x @ w + b

    return model, predict


def write_reading(folder, n, seed):
    rng = np.random.default_rng(seed)
    np.savez(folder / f"reading_{n:02d}.npz", t0=rng.normal(size=(3, 2)).astype(np.float32),
             t1=rng.normal(size=(2,)).astype(np.float32))


def readings_of(tmp_path, model, n=3):
    r = rd.Readings(tmp_path / "readings", 300, tmp_path / "candidate.py", weights_in="box.tv")
    for i in range(1, n + 1):
        write_reading(r.folder, i, seed=100 + i)
    r.model = model
    r.rows = [{"reading": i} for i in range(1, n + 1)]
    return r


def test_stored_weights_reach_a_predict_that_reads_its_own_list(tmp_path):
    model, predict = own_arrays_candidate()
    r = readings_of(tmp_path, model)
    first = predict(X).copy()
    r.attach(predict)
    r.load(2)
    with np.load(r.file(2)) as s:
        assert np.allclose(predict(X), X @ s["t0"] + s["t1"])   # the weights of that reading
    assert not np.allclose(predict(X), first)
    r.holders.restore()
    assert np.array_equal(predict(X), first)


def test_prove_holders_in_the_run(tmp_path):
    model, predict = own_arrays_candidate()
    r = readings_of(tmp_path, model)
    r.attach(predict)
    got = rd.prove_holders(lambda: predict(X), lambda: r.load(1), r.holders.restore, r.holders.where())
    assert got["largest_difference_other_vs_own"] > 0 and got["own_weights_put_back_reproduce_exactly"]
    assert "list" in got["weights_put_into"]


def test_readings_that_never_reach_predict_stop_before_any_file_is_removed(tmp_path):
    model, predict = own_arrays_candidate()
    r = readings_of(tmp_path, model)   # without attach the weights go into the model only

    def read():
        p = predict(X)
        return {"val_rmse": 0.2, "val_pool_rmse": 0.2, "seconds_subset": 0.0, "seconds_rest": 0.0, "pool_pred": p}

    with pytest.raises(RuntimeError, match="same predictions"):
        r.score(read)
    assert len(list(r.folder.glob("reading_*.npz"))) == 3


def test_attached_readings_score_each_reading(tmp_path):
    model, predict = own_arrays_candidate()
    r = readings_of(tmp_path, model)
    r.attach(predict)
    truth = np.zeros((5, 2))

    def read():
        p = predict(X)
        e = float(np.sqrt(np.mean((p - truth) ** 2)))
        return {"val_rmse": e, "val_pool_rmse": e, "seconds_subset": 0.0, "seconds_rest": 0.0, "pool_pred": p}

    r.score(read)
    assert len({row["val_pool_rmse"] for row in r.rows}) == 3


def test_a_predict_that_reads_the_model_is_left_as_it_was(tmp_path):
    model, predict = model_candidate()
    r = readings_of(tmp_path, model)
    r.attach(predict)
    assert r.holders.trainable is None and "model" in r.holders.where()
    first = predict(X).copy()
    got = rd.prove_holders(lambda: predict(X), lambda: r.load(1), r.holders.restore, r.holders.where())
    assert got["own_weights_put_back_reproduce_exactly"]
    assert np.array_equal(predict(X), first)


def test_a_predict_that_reads_neither_is_refused(tmp_path):
    model = Model([(3, 2), (2,)])
    frozen = (X @ np.ones((3, 2))).astype(np.float32)

    def predict(x):
        return frozen

    r = readings_of(tmp_path, model)
    r.attach(predict)
    with pytest.raises(RuntimeError, match="do not reach"):
        rd.prove_holders(lambda: predict(X), lambda: r.load(1), r.holders.restore, r.holders.where())


def test_two_matching_lists_are_refused():
    model = Model([(3, 2), (2,)])
    a = [np.zeros((3, 2), np.float32), np.zeros(2, np.float32)]
    b = [np.ones((3, 2), np.float32), np.ones(2, np.float32)]

    def predict(x):
        return x @ (a[0] + b[0]) + a[1] + b[1]

    with pytest.raises(RuntimeError, match="2 lists"):
        rd.Holders(predict, model)
