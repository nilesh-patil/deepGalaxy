"""Metric, budget and choice of instructions of search/proposer_gepa.py, without VMs."""

import json

import numpy as np

from search import proposer_gepa as pg

GOOD = '''IDEA = "x"
CATEGORY = "architecture"
FAMILY = "plain-cnn"
PRETRAINED = "none"
INPUT_PX = 64
LOSS = "mse"


def train(ctx):
    return {}
'''


def pool(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    targets = rng.random((n, 30)).astype(np.float32)
    votes = np.full((n, 10), 5, dtype=np.int32)
    return targets, votes


def test_value_leaves_out_the_300_and_is_clipped():
    targets, votes = pool()
    means = targets[300:].mean(axis=0)
    mean_pred = np.tile(means, (2000, 1))
    v = pg.value_of(mean_pred, targets, votes, means)
    assert abs(v["value"]) < 1e-9 and abs(v["r"] - v["c"]) < 1e-9 and v["n"] == 1700
    assert pg.value_of(targets.copy(), targets, votes, means)["value"] == 1.0
    worse = mean_pred.copy()
    worse[:300] = 1.0   # the first 300 do not count
    assert pg.value_of(worse, targets, votes, means)["r"] == v["r"]
    blend = 0.2 * targets + 0.8 * mean_pred
    w = pg.value_of(blend, targets, votes, means)
    assert 0 < w["value"] < 1 and abs(w["value"] - (w["c"] - w["r"]) / (w["c"] - 0.17)) < 1e-9


def test_budget_counts_runs_and_gpu_hours():
    b = pg.Budget(calls=3, gpu_hours=1.0)
    assert b.start() and b.start()
    b.end(900)
    b.end(900)
    assert not b()   # 1,800 of 3,600 s used
    assert b.start()
    b.end(900)
    assert not b.start() and b() and "3 runs" in b.stopped_because
    g = pg.Budget(calls=60, gpu_hours=0.5)
    assert g.start() and g.start() and g.start()   # three runs going, 10 minutes each
    assert not g.start()   # a fourth does not fit in half an hour
    assert g() and "GPU-hours" in g.stopped_because


class FakeTrials:
    train_seconds = 300

    def __init__(self, pred):
        self.pred, self.runs = pred, 0

    def run(self, call, source):
        self.runs += 1
        return {"gpu_seconds": 480.0, "record": {"state": "done", "images_seen": 1234, "val": {"rmse": 0.2}}, "pred": self.pred,
                "vm_slot": "trial VM 1"}


def test_metric_calls(tmp_path):
    targets, votes = pool()
    means = targets[300:].mean(axis=0)
    trials = FakeTrials(0.2 * targets + 0.8 * means)
    m = pg.Metric(tmp_path, trials, pg.Budget(2, 10.0), "ladder", (targets, votes), means)
    reply = "### Candidate 1: x\nBased on: new\n```python\n" + GOOD + "```\n"
    first = m.evaluate("s1", reply, "instr")
    assert first["reached_training"] and 0 < first["value"] < 1 and trials.runs == 1
    assert "r = " in first["feedback"] and "1234 images" in first["feedback"] and "failure" not in first["feedback"]
    again = m.evaluate("s1", reply, "instr")
    assert again is first and trials.runs == 1
    none = m.evaluate("s2", "no file here", "instr")
    assert none["value"] == 0 and not none["reached_training"] and trials.runs == 1
    refused = m.evaluate("s2", reply.replace("return {}", "import torch\n    return {}"), "instr")
    assert refused["value"] == 0 and "source check" in refused["failure"] and trials.runs == 1
    m.evaluate("s3", reply, "instr")
    over = m.evaluate("s4", reply, "instr")
    assert over["value"] == 0 and over.get("not_run_budget") and trials.runs == 2
    saved = sorted(p.name for p in (tmp_path / "calls").glob("call_*.json"))
    assert len(saved) == 5 and json.loads((tmp_path / "calls" / saved[0]).read_text())["value"] == first["value"]
    resumed = pg.Metric(tmp_path, trials, pg.Budget(2, 10.0), "ladder", (targets, votes), means)
    assert resumed.evaluate("s1", reply, "instr")["value"] == first["value"] and trials.runs == 2


def test_choice_of_instructions():
    assert pg.choose([0.3, 0.3, 0.2]) == (0, False)
    assert pg.choose([0.3, 0.4, 0.4]) == (1, True)
    assert pg.choose([0.5]) == (0, False)


def test_budget_counts_vm_uptime():
    """With a meter, a run needs room for the up-time so far plus one run on every VM that is up."""
    up = {"s": 0.0}
    b = pg.Budget(60, 1.0, meter=lambda: (up["s"], 4))
    assert b.start()                       # 4 x 600 s fit in 1 h
    b.end(300.0)
    up["s"] = 1500.0                        # 1,500 + 4 x 600 s do not
    assert not b.start() and "up-time" in b.stopped_because
    assert b()


def test_a_stopped_budget_starts_nothing():
    b = pg.Budget(60, 10.0)
    b.stopped_because = "spent"
    assert not b.start() and b()
