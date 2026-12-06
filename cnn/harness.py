"""Train one candidate file of the model ladder under a fixed time budget and score it.

A candidate is a Python file (Keras 3 on JAX) with

    IDEA = "one line: what this version tries"
    CATEGORY = "architecture" | "loss" | "science prior" | "data" | "engineering"
    FAMILY = "plain-cnn" | "resnet-densenet" | "modern-convnet" | "transformer" | "other"
    PRETRAINED = "none" | "imagenet: <name of the weight set>" | "other: <what>"
    INPUT_PX = 75                 # side of the image the network sees
    LOSS = "short description of the training loss"
    def train(ctx) -> dict        # {"predict": callable, "model": keras.Model (for the parameter count)}

``check_source`` refuses files that reach for other splits, the scorer, other frameworks, downloads by address or
weights trained on Galaxy Zoo labels (they have seen the test galaxies). The clock starts before the candidate is
imported, so weight downloads and JIT compilation use up the budget, and a run over ``GRACE`` seconds late is killed.
The harness then calls ``predict(list of PIL images) -> array (n, 30)`` and scores with ``vlm.score``. It writes
``record.json``, ``train_log.jsonl`` and ``*_pred.npy`` to ``--out``.

    python -m cnn.harness --candidate cnn/rungs/convnet.py --out runs/x --train-seconds 1200 --val-n 300
    python -m cnn.harness --arm transformer --candidate transformer/rungs/patch_sigmoid.py --out runs/y
    python -m cnn.harness --candidate runs/x/candidate.py --check-only

``--arm transformer`` adds the rules of ``transformer/rules.py``, ``--readings-every`` the checkpoint selection of
``cnn/readings.py``, ``--cache`` and ``--train-data`` the batches of ``extra/loader.py``.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

CATEGORIES = ("architecture", "loss", "science prior", "data", "engineering")
FAMILIES = ("plain-cnn", "resnet-densenet", "modern-convnet", "transformer", "other")
TAGS = ("IDEA", "CATEGORY", "FAMILY", "PRETRAINED", "INPUT_PX", "LOSS")
GRACE = 30  # seconds a run may return late
PREDICT_SECONDS_PER_100 = 60  # a slower predictor would take too long on the test split
FORBIDDEN = [
    (r"zoobot|mwalmsley|gz[_-]?evo|galaxy[ _-]?zoo|gz2|decals", "weights or data from Galaxy Zoo projects"),
    (r"GalaxySplit|read_val_ids|read_test_subset_ids|val_ids|test_subset|splits_fingerprint|SPLITS_DIR", "splits other than ctx.train_split()"),
    (r"load_dataset|parquet|data_root|snapshot_download|hf_hub_download", "raw data files"),
    (r"vlm\.score|from\s+vlm\s+import\s+score|vlm\.checks|cnn\.harness|harness", "the scorer or the harness"),
    (r"\btorch\b|\btorchvision\b|\btimm\b|\btensorflow\b|\btf_keras\b", "a framework other than Keras on JAX"),
    (r"hf://|kaggle://|https?://|ftp://|from_pretrained|huggingface_hub|urlretrieve|urlopen|\brequests\b|\bwget\b|\bcurl\b",
     "a download from an arbitrary address (only named weight sets that ship with Keras may be loaded)"),
    (r"KERAS_BACKEND|XLA_PYTHON_CLIENT", "the backend settings, which the harness owns"),
]
OTHER_FRAMEWORKS = ("torch", "torchvision", "timm", "tensorflow", "tf_keras", "transformers")
ARMS = {"ladder": None, "transformer": "transformer.rules"}   # search -> module with its extra rules


def rules_of(arm: str):
    return importlib.import_module(ARMS[arm]) if ARMS[arm] else None


def tags_of(arm: str) -> tuple:
    rules = rules_of(arm)
    return TAGS + (tuple(rules.TAGS) if rules else ())


def declared(source: str, arm: str = "ladder") -> dict:
    """The tags at the top level of a candidate file, read without running it."""
    out = {}
    names = tags_of(arm)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            try:
                out[node.targets[0].id.lower()] = ast.literal_eval(node.value)
            except ValueError:
                out[node.targets[0].id.lower()] = None  # not a literal
    return out


def check_source(source: str, arm: str = "ladder") -> list[str]:
    """Reasons to refuse a candidate file, empty if it is accepted."""
    problems = []
    rules = rules_of(arm)
    categories = tuple(rules.CATEGORIES) if rules else CATEGORIES
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error line {exc.lineno}: {exc.msg}"]
    for pattern, what in FORBIDDEN:
        hit = re.search(pattern, source, flags=re.I)
        if hit:
            problems.append(f"uses {what} (found '{hit.group(0)}')")
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        for name in names:
            if name.split(".")[0] in OTHER_FRAMEWORKS:
                problems.append(f"imports {name}: the training file is Keras on JAX only")
    tags = declared(source, arm)
    for tag in tags_of(arm):
        if tags.get(tag.lower()) is None:
            problems.append(f"no {tag} = <literal> line at the top level of the file")
    if tags.get("idea") is not None and not (isinstance(tags["idea"], str) and tags["idea"].strip()):
        problems.append("IDEA must be a non-empty string")
    if tags.get("category") is not None and tags["category"] not in categories:
        problems.append("CATEGORY must be one of " + ", ".join(categories))
    if tags.get("family") is not None and tags["family"] not in FAMILIES:
        problems.append("FAMILY must be one of " + ", ".join(FAMILIES))
    if tags.get("pretrained") is not None and not (
            isinstance(tags["pretrained"], str) and re.fullmatch(r"none|imagenet: \S.*|other: \S.*", tags["pretrained"])):
        problems.append('PRETRAINED must be "none", "imagenet: <name of the weight set>" or "other: <what>"')
    if tags.get("input_px") is not None and not (isinstance(tags["input_px"], int) and 16 <= tags["input_px"] <= 1024):
        problems.append("INPUT_PX must be an integer between 16 and 1024")
    if tags.get("loss") is not None and not (isinstance(tags["loss"], str) and tags["loss"].strip()):
        problems.append("LOSS must be a non-empty string")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "train" and [x.arg for x in n.args.args] == ["ctx"]
               for n in tree.body):
        problems.append("no def train(ctx)")
    if rules:
        problems += rules.check_source(source, tags)
    return problems


class Context:
    def __init__(self, train_seconds: float, log_path: Path, start: float | None = None, train_data=None, readings=None,
                 table=None):
        self._train_data = train_data
        self._table = table         # extra.loader.table(...) of a --cache run, else None
        self._feed = None           # the extra.loader.Feed behind ctx.batches()
        self._replay = None         # (steps, seconds) of a --steps run
        self._readings = readings   # cnn.readings.Readings, or None
        self.train_seconds = float(train_seconds)
        self.start = time.time() if start is None else start
        self.images_seen = 0
        self.steps = 0
        self.first_step_at = None  # on the training clock
        self.last_step_at = None
        self._first_step_images = 0
        self._log = open(log_path, "w")
        self._losses = []

    def time_left(self) -> float:
        """Seconds of the budget left. Return from ``train`` before it reaches zero."""
        if self._replay:
            return self.train_seconds - self.clock()
        return self.train_seconds - (time.time() - self.start)

    def clock(self) -> float:
        """Seconds of the clock used. With ``--steps`` it advances with the steps done."""
        if self._replay:
            return self._replay[1] * self.steps / self._replay[0]
        return time.time() - self.start

    def step(self, n_images: int, loss: float | None = None) -> None:
        """Call after every optimiser step with the number of training images in it."""
        now = time.time() - self.start
        if self.first_step_at is None:
            self.first_step_at, self._first_step_images = now, int(n_images)
        self.last_step_at = now
        self.images_seen += int(n_images)
        self.steps += 1
        if loss is not None:
            self._losses.append(float(loss))
        if self.steps % 50 == 0:
            row = {"step": self.steps, "elapsed": round(now, 1), "images": self.images_seen,
                   "loss": round(float(np.mean(self._losses[-50:])), 5) if self._losses else None}
            self._log.write(json.dumps(row) + "\n")
            self._log.flush()
            print(json.dumps(row), flush=True)
        if self._readings is not None and self._readings.due(self.clock()):
            self._readings.take(sys._getframe(1), self.clock(), self.steps, self.images_seen, self._losses)

    def train_split(self):
        """``.image(i)`` (424x424 RGB PIL image), ``.targets`` (N, 30 vote fractions, NaN where the question was not
        asked), ``.votes`` (N, 10 votes per question) and ``len()``. Can be pickled for loader processes."""
        if self._train_data is None:
            from vlm import data

            self._train_data = data.GalaxySplit("train", seed=0)
        return self._train_data

    def batches(self, batch_size: int, augment: str, seed: int, workers: int = 4, ahead: int = 12):
        """An endless iterator over ``(x, y, mask)`` from the shared loader (``--cache`` runs, one call per run).

        ``x``     uint8 (batch, H, W, 3), the file's own ``cache_view`` of each image, augmented
        ``y``     float32 (batch, answers), vote fractions, NaN in cells that do not count
        ``mask``  1 where ``y`` counts, else 0

        ``augment`` is "dihedral", "turn" or "none" (``extra/loader.py``). ``.heads`` maps a name to its columns: "main"
        for the 30 scored answers, then one block per extra campaign. ``.answer_means`` has the mean training fraction
        per column."""
        if self._table is None:
            raise RuntimeError("this run was not started with --cache")
        if self._feed is not None:
            raise RuntimeError("ctx.batches() was already called")
        from extra import loader

        sampler = loader.Sampler(self._table["images"], self._table["targets"], batch_size, seed, augment)
        self._feed = loader.Feed(sampler, self._table["sets"], self._table["heads"], self._table["answer_means"], workers, ahead)
        self._feed.settings = {"batch_size": int(batch_size), "augment": augment, "seed": int(seed), "threads": int(workers)}
        return self._feed

    @property
    def questions(self):
        """Question -> list of answers, in the order of the 30 outputs."""
        from vlm import data

        return data.QUESTIONS

    @property
    def answer_means(self) -> np.ndarray:
        """Mean training vote fraction per answer, shape (30,)."""
        from vlm import data

        return data.train_answer_means()


def run_predict(predict, split, batch: int = 64, limit_per_100: float | None = None) -> tuple[np.ndarray, float]:
    out, t0 = [], time.time()
    for lo in range(0, len(split), batch):
        images = [split.image(i) for i in range(lo, min(lo + batch, len(split)))]
        p = np.asarray(predict(images), dtype=np.float64)
        if p.shape != (len(images), 30):
            raise ValueError(f"predict returned shape {p.shape}, expected ({len(images)}, 30)")
        out.append(p)
        done = lo + len(images)
        if limit_per_100 and done >= 128 and (time.time() - t0) / done * 100 > limit_per_100 * 1.5:
            raise TimeoutError(f"prediction is too slow: {(time.time() - t0) / done * 100:.0f} s per 100 images, "
                               f"the limit is {limit_per_100:.0f}")
    return np.concatenate(out), time.time() - t0


def symmetries(image) -> list:
    """The 4 quarter-turns of the image, each with and without a mirror."""
    from PIL import Image

    T = Image.Transpose
    return [image] + [image.transpose(op) for op in (T.ROTATE_90, T.ROTATE_180, T.ROTATE_270, T.FLIP_LEFT_RIGHT,
                                                      T.FLIP_TOP_BOTTOM, T.TRANSPOSE, T.TRANSVERSE)]


def over_symmetries(predict):
    """``predict`` averaged over the 8 symmetries of each image."""
    def averaged(images):
        views = [symmetries(image) for image in images]
        return np.mean([np.asarray(predict([v[k] for v in views]), dtype=np.float64) for k in range(8)], axis=0)
    return averaged


def put_stored(model, holders, path: Path) -> None:
    """Load stored weights into the model and into the file's own lists (``cnn.readings.Holders``)."""
    with np.load(path) as stored:
        trainable = [stored[f"t{i}"] for i in range(len(model.trainable_variables))]
        state = [stored[f"n{i}"] for i in range(len(model.non_trainable_variables))]
    for v, x in zip(model.trainable_variables, trainable):
        v.assign(x)
    for v, x in zip(model.non_trainable_variables, state):
        v.assign(x)
    if holders is not None:
        holders.put(trainable, state)


def score_stored(a, record: dict, model, predict, val, save) -> None:
    """Score checkpoints of an earlier run with this run's model and predict (``--score-stored``)."""
    from vlm import data
    from vlm.checks import constant_checks
    from vlm.score import score

    run = Path(a.score_stored)
    earlier = json.loads((run / "record.json").read_text())
    marks = earlier["checkpoints"]
    pool = data.GalaxySplit("val")
    out = {"run": str(run), "scorer": record["scorer"], "splits": record["splits"], "environment": record["environment"],
           "note": "weights as the earlier run stored them; this run only rebuilt the model and its predict", "checkpoints": {}}
    done = {}
    written = "tta_scores.json" if a.tta else "stored_scores.json"   # --tta must not overwrite the plain scores
    holders = None
    held_in = (earlier.get("readings") or {}).get("weights_in") or (earlier.get("readings") or {}).get("state_in")
    if held_in or a.weights_in or a.state_in:   # the file predicts from its own arrays, so fill those too
        from cnn.readings import Holders, prove_holders

        holders = Holders(predict, model)
        first = marks[a.checkpoints.split(",")[0]]
        first = marks[first["same_weights_as"]] if "same_weights_as" in first else first
        out["stored_weights_reach_predict"] = prove_holders(
            lambda: run_predict(predict, val)[0], lambda: put_stored(model, holders, run / "readings" / first["weights_file"]),
            holders.restore, holders.where())
    for name in a.checkpoints.split(","):
        mark, stored_as = marks[name], name
        if "same_weights_as" in mark:   # best and last reading can be the same weights
            stored_as = mark["same_weights_as"]
            mark = marks[stored_as]
        if mark["reading"] in done:
            out["checkpoints"][name] = {"reading": mark["reading"], "same_weights_as": done[mark["reading"]]}
            (run / written).write_text(json.dumps(out, indent=1))
            continue
        put_stored(model, holders, run / "readings" / mark["weights_file"])
        pred, _ = run_predict(predict, pool)
        kept = np.load(run / f"{stored_as}_val_pool_pred.npy")
        target = {"reading": mark["reading"], "minute": mark["minute"], "weights_file": mark["weights_file"],
                  "val": score(pred[:len(val)], val.targets, val.votes), "val_pool": dict(score(pred, pool.targets, pool.votes), n=len(pool)),
                  "val_pool_rmse_in_the_earlier_run": mark["val_pool"]["rmse"],
                  "largest_difference_from_the_earlier_predictions": float(np.max(np.abs(pred - kept)))}
        if target["largest_difference_from_the_earlier_predictions"] > 0.01:   # other weights or another predict
            raise RuntimeError(f"{name}: the stored weights do not reproduce the earlier validation predictions "
                               f"(largest difference {target['largest_difference_from_the_earlier_predictions']:.4f})")
        if a.tta:   # validation is written before any test data is scored
            averaged, started = over_symmetries(predict), time.time()
            p, seconds = run_predict(averaged, pool)
            target["over_symmetries"] = {
                "views": 8, "val": score(p[:len(val)], val.targets, val.votes),
                "val_pool": dict(score(p, pool.targets, pool.votes), n=len(pool), predict_seconds=round(seconds, 1)),
                "largest_difference_from_the_predictions_without": float(np.max(np.abs(p - pred)))}
            np.save(run / f"{name}_tta_val_pool_pred.npy", p.astype(np.float32))
            out["checkpoints"][name] = target
            (run / written).write_text(json.dumps(out, indent=1))
            for split_name in ("test_subset", "test"):
                split = data.GalaxySplit(split_name, n=a.test_n)
                p, seconds = run_predict(averaged, split)
                target["over_symmetries"][split_name] = dict(score(p, split.targets, split.votes), n=len(split), predict_seconds=round(seconds, 1))
                target["over_symmetries"][f"{split_name}_checks"] = constant_checks(p, split.targets, split.votes)
                np.save(run / f"{name}_tta_{split_name}_pred.npy", p.astype(np.float32))
            target["over_symmetries"]["elapsed_seconds"] = round(time.time() - started, 1)
        elif a.test:
            for split_name in ("test_subset", "test"):
                split = data.GalaxySplit(split_name, n=a.test_n)
                p, seconds = run_predict(predict, split)
                target[split_name] = dict(score(p, split.targets, split.votes), n=len(split), predict_seconds=round(seconds, 1))
                target[f"{split_name}_checks"] = constant_checks(p, split.targets, split.votes)
                np.save(run / f"{name}_{split_name}_pred.npy", p.astype(np.float32))
        done[mark["reading"]] = name
        out["checkpoints"][name] = target
        (run / written).write_text(json.dumps(out, indent=1))
    first = next(c for c in out["checkpoints"].values() if "val" in c)
    record.update({"state": "done", "tta_scores" if a.tta else "stored_scores": out, "val": first["val"]})
    save()


def gpu_memory() -> dict:
    """Peak memory from JAX's allocator, and what nvidia-smi shows for this process."""
    out = {}
    try:
        import jax

        stats = jax.local_devices()[0].memory_stats() or {}
        if "peak_bytes_in_use" in stats:
            out["peak_gpu_gb_in_use"] = round(stats["peak_bytes_in_use"] / 2**30, 2)
        if "peak_pool_bytes" in stats:  # taken from the card, JAX does not hand memory back
            out["peak_gpu_gb_reserved"] = round(stats["peak_pool_bytes"] / 2**30, 2)
    except Exception:
        pass
    try:  # includes CUDA's own overhead
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.splitlines()
        mine = [float(r.split(",")[1]) for r in rows if r.split(",")[0].strip() == str(os.getpid())]
        if mine:
            out["gpu_gb_process_end_of_training"] = round(sum(mine) / 1024, 2)
    except Exception:
        pass
    return out


def stop_children() -> None:
    for child in multiprocessing.active_children():
        child.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out")
    ap.add_argument("--train-seconds", type=float, default=1200)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--test", action="store_true", help="also score the test subset and the official test split")
    ap.add_argument("--test-n", type=int, help="smoke tests only")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--arm", choices=sorted(ARMS), default="ladder", help="the search the file belongs to")
    ap.add_argument("--readings-every", type=float, metavar="SECONDS",
                    help="copy the weights every so many seconds of training; afterwards score every copy on the whole validation "
                         "pool (and note the subset of 300) and keep the best on the pool and the last")
    ap.add_argument("--weights-in", metavar="NAME", help="with --readings-every: where the file holds its trainable weights "
                    "until training ends, if not in the model (a local variable of train(), dots for keys)")
    ap.add_argument("--state-in", metavar="NAME", help="the same for the non-trainable variables")
    ap.add_argument("--keep-readings", action="store_true", help="leave every copied set of weights in <out>/readings, not only the kept ones")
    ap.add_argument("--score-stored", metavar="RUN", help="score checkpoints an earlier run with --readings-every kept: the file is "
                    "run again for --train-seconds only to build its model and its predict, the stored weights are put into the "
                    "model, the validation pool is predicted again and compared with the stored predictions, and then (with "
                    "--test) the test subset and the test split are scored. Writes <RUN>/stored_scores.json")
    ap.add_argument("--checkpoints", default="best_on_val_pool,last", help="with --score-stored: which checkpoints")
    ap.add_argument("--tta", action="store_true", help="with --score-stored: instead of the plain test scores, give every image to "
                    "predict in its 8 symmetries (4 quarter-turns, each with and without a mirror) and average the 8 outputs; the "
                    "validation pool is scored first, then the test subset and the test split once. Writes <RUN>/tta_scores.json "
                    "and <RUN>/<checkpoint>_tta_<split>_pred.npy; stored_scores.json is left as it is")
    ap.add_argument("--steps", type=int, help="replay by step count: the clock the file sees reaches --steps-seconds after this many "
                    "steps, whatever the machine's speed, so schedules, readings and the end of training fall on the same steps")
    ap.add_argument("--steps-seconds", type=float, help="with --steps: the clock reading at the last step (default: --train-seconds)")
    ap.add_argument("--cache", metavar="FOLDER", help="train from the shared loader: the cache of this file's view made by "
                    "extra.cache (ctx.batches())")
    ap.add_argument("--train-data", choices=("gz2", "desi", "all"), default="gz2",
                    help="with --cache: desi / all add the training rows of gz_desi / of gz_desi, gz_hubble and gz_candels")
    a = ap.parse_args()

    path = Path(a.candidate).resolve()
    source = path.read_text()
    problems = check_source(source, a.arm)
    rules = rules_of(a.arm)
    if a.check_only or problems:
        print(json.dumps({"accepted": not problems, "problems": problems, "declared": declared(source, a.arm)}))
        sys.exit(1 if problems else 0)

    os.environ["KERAS_BACKEND"] = "jax"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")  # JAX stops at 75% of the card by default
    import jax
    import keras

    from vlm import data
    from vlm.checks import constant_checks
    from vlm.envinfo import environment
    from vlm.score import score, scorer_fingerprint

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tags = declared(source, a.arm)
    record = {"state": "failed", "idea": str(tags["idea"])[:300], "category": tags["category"], "family": tags["family"],
              "pretrained": tags["pretrained"], "input_px": tags["input_px"], "loss": str(tags["loss"])[:200],
              "train_seconds_budget": a.train_seconds, "backend": keras.backend.backend(),
              "versions": {"keras": keras.__version__, "jax": jax.__version__},
              "gpu": [str(d) for d in jax.local_devices()],
              "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
              "environment": environment()}
    if rules:
        record.update(arm=a.arm, **{t.lower(): tags[t.lower()] for t in rules.TAGS})
        rules.before_import()

    def save():
        (out / "record.json").write_text(json.dumps(record, indent=1))

    if record["backend"] != "jax" or not any(d.platform == "gpu" for d in jax.local_devices()):
        record["error"] = f"no JAX GPU backend (backend {record['backend']}, devices {record['gpu']})"
        save()
        sys.exit(4)

    def over_budget(*_):
        record["error"] = f"training did not return within the budget of {a.train_seconds:.0f} s (+{GRACE} s)"
        save()
        stop_children()
        note_ids_read()
        os._exit(3)

    ids_folder = (out / "ids_read").resolve()
    ids_folder.mkdir(parents=True, exist_ok=True)
    for stale in ids_folder.glob("*.txt"):
        stale.unlink()
    data.start_read_log(ids_folder)  # logs the id of every image opened, in loader processes too

    def note_ids_read():
        try:
            record["ids_read"] = data.reads_summary(ids_folder)   # training images of a --cache run come from the cache
        except Exception as exc:
            record["ids_read"] = {"error": f"{type(exc).__name__}: {str(exc)[-300:]}"}
        save()

    train_data = data.GalaxySplit("train", seed=0)  # opened before the clock starts
    table = None
    if a.train_data != "gz2" and not a.cache:
        raise SystemExit("--train-data desi / all needs --cache")
    if a.cache:   # also before the clock
        from extra import cache as extra_cache
        from extra import loader

        table = loader.table(a.train_data, a.cache, train_data)
        probe = extra_cache.probe(path, a.cache, train_data)
        if probe["largest_difference"] != 0 or not probe["same_words"]:
            raise SystemExit(f"the cache in {a.cache} was not made with this file's cache_view: {json.dumps(probe)}")
        warm = time.time()
        # Read the files once so that training starts from memory. Galaxy Zoo 2, half of every batch, comes last and
        # stays in memory if the files do not all fit.
        for images in reversed(table["images"]):
            for lo in range(0, len(images), 4096):
                images[lo:lo + 4096].max()
        record["train_data"] = {"kind": "shared loader", "treatment": a.train_data, "rows_per_set": dict(table["rows_per_set"]),
                                "heads": {k: [v.start, v.stop] for k, v in table["heads"].items()},
                                "batch_rule": loader.BATCH_RULE, "loss_rule": loader.LOSS_RULE,
                                "cache": dict(table["cache"], checked_against_this_file=probe,
                                              seconds_reading_it_before_the_clock=round(time.time() - warm, 1))}
        if a.train_data != "gz2":
            from extra import manifest

            recorded = manifest.recorded()
            record["train_data"]["manifest"] = {"fingerprint": recorded["fingerprints"]["all"],
                                                "identity_arcsec": recorded["identity_arcsec"],
                                                "identity_space_arcsec": recorded.get("identity_space_arcsec"),
                                                "buffer_arcsec": recorded["buffer_arcsec"]}
        save()

    readings = None
    if a.readings_every:
        from cnn.readings import Readings

        readings = Readings(out / "readings", a.readings_every, path, a.weights_in, a.state_in)
    start = time.time()   # the candidate's import and compilation count against the budget
    ctx = Context(a.train_seconds, out / "train_log.jsonl", start, train_data, readings, table)
    wall_limit = a.train_seconds + GRACE
    if a.steps:   # the wall clock only has to catch a run that hangs
        ctx._replay = (int(a.steps), float(a.steps_seconds or a.train_seconds))
        wall_limit = 4 * a.train_seconds + 600
        record["replay"] = {"steps": ctx._replay[0], "clock_seconds_at_last_step": ctx._replay[1]}
    signal.signal(signal.SIGALRM, over_budget)
    signal.alarm(int(wall_limit))
    timer = threading.Timer(wall_limit + 2, over_budget)  # the signal waits while compiled code runs
    timer.daemon = True
    timer.start()
    try:
        if path.stem in sys.modules:
            raise ImportError(f"the candidate file name '{path.stem}' clashes with an imported module")
        sys.path.insert(0, str(path.parent))  # so loader processes can import the file by name
        module = importlib.import_module(path.stem)
        result = module.train(ctx)
        train_wall = time.time() - start
        if readings is not None:   # the last reading: what train() returned
            readings.end(result.get("model"), ctx.clock() if a.steps else train_wall, ctx.steps, ctx.images_seen, ctx._losses)
    except BaseException as exc:
        signal.alarm(0)
        timer.cancel()
        record["error"] = f"{type(exc).__name__}: {str(exc)[-1200:]}"
        save()
        stop_children()
        note_ids_read()
        raise
    signal.alarm(0)
    timer.cancel()
    predict = result["predict"]
    model = result.get("model")
    n_params = int(model.count_params()) if model is not None and hasattr(model, "count_params") else None
    stepping = (ctx.last_step_at or 0) - (ctx.first_step_at or 0)
    record.update(train_seconds=round(train_wall, 1), steps=ctx.steps, images_seen=ctx.images_seen, params=n_params,
                  images_per_second=round(ctx.images_seen / train_wall, 1),
                  seconds_to_first_step=None if ctx.first_step_at is None else round(ctx.first_step_at, 1),
                  images_per_second_after_first_step=round((ctx.images_seen - ctx._first_step_images) / stepping, 1)
                  if stepping > 0 else None,
                  jit_inside_budget=True,  # the clock starts before the file is imported
                  first_loss=round(float(np.mean(ctx._losses[:20])), 5) if ctx._losses else None,
                  last_loss=round(float(np.mean(ctx._losses[-20:])), 5) if ctx._losses else None,
                  **gpu_memory())
    if table is not None:
        if ctx._feed is None:
            record["train_data"]["error"] = "the file never called ctx.batches()"
        else:
            record["train_data"].update(ctx._feed.settings, **ctx._feed.summary())
            ctx._feed.close()
    try:
        if keras.backend.backend() != "jax":
            raise RuntimeError("the candidate did not stay on the JAX backend")
        if rules:   # counts the layer types of the trained model and may refuse it
            record.update(rules.check_model(model))
        val = data.GalaxySplit("val", n=a.val_n)

        def score_into(target: dict, val_pred=None, tag: str = "") -> None:
            """Score the current weights on the validation subset, with --test also on the test data."""
            if val_pred is None:
                val_pred, seconds = run_predict(predict, val, limit_per_100=PREDICT_SECONDS_PER_100)
                target["val_predict_seconds"] = round(seconds, 1)
            target["val"] = score(val_pred, val.targets, val.votes)
            target["val_checks"] = constant_checks(val_pred, val.targets, val.votes)
            np.save(out / f"{tag}val_pred.npy", val_pred.astype(np.float32))
            if target is record:
                record["state"] = "done"
            save()
            if a.test:
                for name in ("test_subset", "test"):
                    split = data.GalaxySplit(name, n=a.test_n)
                    pred, seconds = run_predict(predict, split)
                    target[name] = dict(score(pred, split.targets, split.votes), n=len(split), predict_seconds=round(seconds, 1))
                    target[f"{name}_checks"] = constant_checks(pred, split.targets, split.votes)
                    np.save(out / f"{tag}{name}_pred.npy", pred.astype(np.float32))
                    save()

        if a.score_stored:
            score_stored(a, record, model, predict, val, save)
        elif readings is None:
            score_into(record)
        else:
            pool = data.GalaxySplit("val")   # the subset is its first val_n galaxies
            if pool.ids[:len(val)] != val.ids:
                raise RuntimeError("the validation subset is not the head of the validation pool")

            class Rest:   # the pool without the subset, to time the larger reading apart
                def __len__(self):
                    return len(pool) - len(val)

                def image(self, i):
                    return pool.image(i + len(val))

            def read():
                head, t_head = run_predict(predict, val, limit_per_100=PREDICT_SECONDS_PER_100)
                rest, t_rest = run_predict(predict, Rest()) if len(pool) > len(val) else (np.zeros((0, 30)), 0.0)
                both = np.concatenate([head, rest])
                return {"val_rmse": score(head, val.targets, val.votes)["rmse"], "val_pool_rmse": score(both, pool.targets, pool.votes)["rmse"],
                        "seconds_subset": t_head, "seconds_rest": t_rest, "pool_pred": both}

            if readings.weights_in or readings.state_in:   # the file keeps its weights in its own arrays
                from cnn.readings import prove_holders

                readings.attach(predict)
                record["readings_reach_predict"] = prove_holders(
                    lambda: run_predict(predict, val)[0], lambda: readings.load(readings.rows[0]["reading"]), readings.holders.restore,
                    readings.holders.where())
                save()
            preds = readings.score(read)
            record["readings"] = readings.summary()
            record["checkpoints"], scored = {}, {}
            for name, reading in readings.kept.items():
                if reading not in scored:
                    row, pred, target = readings.row(reading), preds[name], {}
                    target.update(reading=reading, minute=row["minute"], images_seen=row["images_seen"], weights_file=readings.file(reading).name,
                                  val=score(pred[:len(val)], val.targets, val.votes),
                                  val_checks=constant_checks(pred[:len(val)], val.targets, val.votes),
                                  val_pool=dict(score(pred, pool.targets, pool.votes), n=len(pool)),
                                  val_pool_checks=constant_checks(pred, pool.targets, pool.votes))
                    np.save(out / f"{name}_val_pool_pred.npy", pred.astype(np.float32))
                    if a.test:
                        readings.load(reading)
                        for split_name in ("test_subset", "test"):
                            split = data.GalaxySplit(split_name, n=a.test_n)
                            p, seconds = run_predict(predict, split)
                            target[split_name] = dict(score(p, split.targets, split.votes), n=len(split), predict_seconds=round(seconds, 1))
                            target[f"{split_name}_checks"] = constant_checks(p, split.targets, split.votes)
                            np.save(out / f"{name}_{split_name}_pred.npy", p.astype(np.float32))
                    scored[reading] = name
                    record["checkpoints"][name] = target
                else:
                    record["checkpoints"][name] = {"reading": reading, "same_weights_as": scored[reading]}
                save()
            first = record["checkpoints"]["best_on_val_pool"]
            # "val" repeats the subset score of the kept checkpoint, which was chosen on the whole pool
            record.update(val=first["val"], val_checks=first["val_checks"], state="done",
                          scored_weights="checkpoints: best_on_val_pool (kept), last; `val` repeats the kept checkpoint's validation subset"
                                         + ("" if a.test else "; no checkpoint of this run has been scored on test data"))
            readings.load(readings.kept["best_on_val_pool"])
            save()
            if not a.keep_readings:
                readings.clear(keep=set(readings.kept.values()))
    except BaseException as exc:
        record["error"] = f"{type(exc).__name__}: {str(exc)[-1200:]}"
        if "val" not in record:
            record["state"] = "failed"
        save()
        stop_children()
        note_ids_read()
        raise
    stop_children()
    note_ids_read()
    print(json.dumps({"state": record["state"], "val_rmse": record["val"]["rmse"], "steps": ctx.steps,
                      "images_seen": ctx.images_seen, "images_per_second": record["images_per_second"],
                      "seconds_to_first_step": record["seconds_to_first_step"], "params": n_params}))


if __name__ == "__main__":
    main()
