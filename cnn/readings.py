"""Validation readings during a run, and the checkpoint of the best one (``--readings-every 300``).

Every 300 s of the training clock the harness copies the current weights. After training each copy is scored with the
file's own ``predict`` on the whole validation pool (2,000 galaxies). The copy with the lowest RMSE and the last weights
are kept. A 2-hour run has 24 readings, 23 from 300 s to 6,900 s and the weights ``train()`` returns. The RMSE on the
pool's first 300 galaxies is only recorded, as the best of 24 readings on so few would be optimistic.

The weights are reached from the file's call of ``ctx.step``: the harness looks up the ``keras.Model`` among the local
variables up to ``train()``. If a file trains its own arrays, ``--weights-in`` and ``--state-in`` name the local
variable (dots for keys or attributes) with the trainable and non-trainable values in the model's order. As long as
that is ``None``, such as a weight average that has not started, the model's variables are used.

Copying counts against the training clock, scoring does not. The kept copies stay in ``<out>/readings`` for
``--score-stored``.
"""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from pathlib import Path

import numpy as np


def _plain(value) -> np.ndarray:
    """A host copy that ``numpy.savez`` can store."""
    if hasattr(value, "detach"):   # a tensor of another backend, as in the unit test without JAX
        value = value.detach().cpu()
    a = np.array(value)
    return a.astype(np.float32) if a.dtype.name == "bfloat16" else a


def _like(new, old):
    """``new`` with the array type and dtype of ``old``."""
    if type(old).__module__.split(".")[0] in ("jax", "jaxlib"):
        import jax.numpy as jnp

        return jnp.asarray(new, dtype=old.dtype)
    return np.asarray(new, dtype=getattr(old, "dtype", None))


def _closed_over(fn, depth: int = 3) -> list:
    """What a function closes over, following functions and dictionaries, and unwrapping ``jax.jit`` and the like."""
    out, seen, todo = [], set(), [(fn, 0)]
    while todo:
        f, d = todo.pop()
        while hasattr(f, "__wrapped__") and f.__wrapped__ is not f:
            f = f.__wrapped__
        if id(f) in seen:
            continue
        seen.add(id(f))
        for cell in getattr(f, "__closure__", None) or ():
            try:
                v = cell.cell_contents
            except ValueError:   # a cell not filled yet
                continue
            out.append(v)
            if isinstance(v, dict):
                out.extend(v.values())
            elif callable(v) and d < depth:
                todo.append((v, d + 1))
    return out


class Holders:
    """The weight lists a file's ``predict`` reads when it keeps them outside the model.

    For such a file, weights loaded into the model would not reach ``predict``. They are therefore also written, in
    place, into the lists ``predict`` closes over whose shapes match the model's trainable and non-trainable variables.
    Two matches are an error. No match should mean that ``predict`` reads the model, and ``prove_holders`` checks it."""

    def __init__(self, predict, model):
        t_shapes = [tuple(v.shape) for v in model.trainable_variables]
        n_shapes = [tuple(v.shape) for v in model.non_trainable_variables]
        lists, ids = [], set()
        for v in _closed_over(predict):
            if isinstance(v, list) and id(v) not in ids:
                ids.add(id(v))
                lists.append(v)

        def matching(shapes, exclude=()):
            return [h for h in lists if not any(h is e for e in exclude) and len(h) == len(shapes)
                    and all(tuple(np.shape(a)) == s for a, s in zip(h, shapes))]

        self.model = model
        self.model_values = ([v.value for v in model.trainable_variables], [v.value for v in model.non_trainable_variables])
        found = matching(t_shapes)
        if len(found) > 1:
            raise RuntimeError(f"{len(found)} lists with the shapes of the model's trainable variables among what the file's "
                               "predict closes over; stored weights cannot be given to its predict")
        self.trainable = found[0] if found else None   # None: predict reads the model
        self.state = None
        if n_shapes and self.trainable is not None:
            found = matching(n_shapes, exclude=(self.trainable,))
            if len(found) != 1:
                raise RuntimeError(f"{len(found)} lists with the shapes of the model's non-trainable variables among what "
                                   "the file's predict closes over; stored weights cannot be given to its predict")
            self.state = found[0]
        self.original = (list(self.trainable) if self.trainable is not None else None,
                         list(self.state) if self.state is not None else None)

    def put(self, trainable, state) -> None:
        """Write weights into the file's own lists, the model is filled by the caller."""
        if self.trainable is not None:
            self.trainable[:] = [_like(a, old) for a, old in zip(trainable, self.trainable)]
        if self.state is not None:
            self.state[:] = [_like(a, old) for a, old in zip(state, self.state)]

    def restore(self) -> None:
        """Put back the weights the file handed over, in the model and in its lists."""
        for v, x in zip(self.model.trainable_variables, self.model_values[0]):
            v.assign(x)
        for v, x in zip(self.model.non_trainable_variables, self.model_values[1]):
            v.assign(x)
        if self.trainable is not None:
            self.trainable[:] = self.original[0]
        if self.state is not None:
            self.state[:] = self.original[1]

    def where(self) -> str:
        return ("the list of arrays the file's predict closes over" if self.trainable is not None
                else "the model's variables (no list with their shapes among what the file's predict closes over)")


def prove_holders(predict_now, put_other, restore, where: str = "") -> dict:
    """Check that stored weights reach the file's predict: others must change the predictions, and the own weights put
    back must reproduce the first ones bit for bit. ``predict_now()`` predicts a fixed set of galaxies."""
    own = np.asarray(predict_now(), dtype=np.float64)
    put_other()
    other = np.asarray(predict_now(), dtype=np.float64)
    restore()
    back = np.asarray(predict_now(), dtype=np.float64)
    out = {"what": "predictions on the validation subset with the process's own weights, with another set of stored "
                   "weights put in, and with the own weights put back",
           "largest_difference_other_vs_own": float(np.nanmax(np.abs(other - own))),
           "own_weights_put_back_reproduce_exactly": bool(np.array_equal(back, own, equal_nan=True)), "weights_put_into": where}
    if not out["largest_difference_other_vs_own"] > 0:
        raise RuntimeError("stored weights put in do not change the file's predictions: they do not reach its predict")
    if not out["own_weights_put_back_reproduce_exactly"]:
        raise RuntimeError("the file's own weights put back do not reproduce its first predictions exactly")
    return out


class Readings:
    def __init__(self, folder: Path, every: float, candidate_file: Path, weights_in: str | None = None,
                 state_in: str | None = None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        for stale in self.folder.glob("reading_*.npz"):
            stale.unlink()
        self.every = float(every)
        self.next_at = self.every
        self.candidate_file = str(Path(candidate_file).resolve())
        self.weights_in, self.state_in = weights_in, state_in
        self.rows: list[dict] = []
        self.seconds_inside_clock = 0.0
        self.seconds_scoring = 0.0
        self.model = None
        self.holders = None   # set by attach()
        self._losses_at = 0
        self._queue: queue.Queue = queue.Queue()
        self._errors: list[str] = []
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._writer.start()

    # inside the clock
    def _frames(self, frame) -> list:
        """Frames from the caller of ``ctx.step`` up to ``train()``, innermost first."""
        out = []
        while frame is not None:
            out.append(frame)
            if frame.f_code.co_name == "train" and str(Path(frame.f_code.co_filename).resolve()) == self.candidate_file:
                return out
            frame = frame.f_back
        raise RuntimeError("ctx.step was not called from inside the training file's train(); the weights cannot be read")

    def _find_model(self, frames):
        import keras

        for frame in frames:
            found = []
            for value in frame.f_locals.values():
                if isinstance(value, keras.Model) and not any(value is m for m in found):
                    found.append(value)
            if not found:
                continue
            inner = {id(layer) for m in found for layer in m._flatten_layers(include_self=False)}
            top = [m for m in found if id(m) not in inner]
            if len(top) != 1:
                raise RuntimeError(f"{len(top)} separate models in {frame.f_code.co_name}(); the weights cannot be read")
            return top[0]
        raise RuntimeError("no keras.Model among the local variables between ctx.step and train()")

    @staticmethod
    def _held(frames, dotted: str | None):
        """The object named ``dotted`` in the innermost frame that has it."""
        if not dotted:
            return None
        head, *rest = dotted.split(".")
        for frame in frames:
            if head in frame.f_locals:
                obj = frame.f_locals[head]
                break
        else:
            raise RuntimeError(f"no local variable {head!r} between ctx.step and train()")
        for key in rest:
            if obj is None:
                return None
            obj = obj[key] if isinstance(obj, dict) else getattr(obj, key)
        return obj

    def due(self, elapsed: float) -> bool:
        return elapsed >= self.next_at

    def take(self, frame, elapsed: float, steps: int, images_seen: int, losses: list) -> None:
        t0 = time.time()
        frames = self._frames(frame)
        if self.model is None:
            self.model = self._find_model(frames)
        model = self.model
        held_t, held_n = self._held(frames, self.weights_in), self._held(frames, self.state_in)
        trainable = [_plain(v) for v in (held_t if held_t is not None else [v.value for v in model.trainable_variables])]
        state = [_plain(v) for v in (held_n if held_n is not None else [v.value for v in model.non_trainable_variables])]
        self._check(model, trainable, state)
        since = losses[self._losses_at:]
        self._losses_at = len(losses)
        row = {"reading": len(self.rows) + 1, "minute": round(elapsed / 60, 2), "elapsed": round(elapsed, 1), "steps": steps,
               "images_seen": images_seen, "loss": round(float(np.mean(since)), 5) if since else None,
               "weights_from": self.weights_in if held_t is not None else "the model's variables"}
        self.rows.append(row)
        self._queue.put((self.folder / f"reading_{row['reading']:02d}.npz", trainable, state))
        while self.next_at <= elapsed:
            self.next_at += self.every
        self.seconds_inside_clock += time.time() - t0

    @staticmethod
    def _check(model, trainable, state) -> None:
        for name, values, variables in (("trainable", trainable, model.trainable_variables),
                                        ("non-trainable", state, model.non_trainable_variables)):
            if len(values) != len(variables) or any(tuple(a.shape) != tuple(v.shape) for a, v in zip(values, variables)):
                raise RuntimeError(f"the {name} values read for a reading do not have the shapes of the model's variables")

    def _write(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, trainable, state = item
            try:
                np.savez(path, **{f"t{i}": a for i, a in enumerate(trainable)}, **{f"n{i}": a for i, a in enumerate(state)})
            except Exception as exc:   # raised in end()
                self._errors.append(f"{path.name}: {type(exc).__name__}: {exc}")

    # after the clock
    def end(self, model, elapsed: float, steps: int, images_seen: int, losses: list) -> None:
        """Add the weights ``train()`` returned as the last reading."""
        if self.model is not None and model is not self.model:
            raise RuntimeError("train() returned another model than the one it trained")
        self.model = model
        since = losses[self._losses_at:]
        row = {"reading": len(self.rows) + 1, "minute": round(elapsed / 60, 2), "elapsed": round(elapsed, 1), "steps": steps,
               "images_seen": images_seen, "loss": round(float(np.mean(since)), 5) if since else None,
               "weights_from": "the model as train() returned it", "last": True}
        self.rows.append(row)
        self._queue.put((self.folder / f"reading_{row['reading']:02d}.npz",
                         [_plain(v.value) for v in model.trainable_variables],
                         [_plain(v.value) for v in model.non_trainable_variables]))
        self._queue.put(None)
        self._writer.join()
        if self._errors:
            raise RuntimeError("a reading could not be written: " + "; ".join(self._errors))

    def attach(self, predict) -> None:
        """Find the file's own weight lists, for runs with ``weights_in`` or ``state_in``."""
        self.holders = Holders(predict, self.model)

    def load(self, reading: int) -> None:
        with np.load(self.folder / f"reading_{reading:02d}.npz") as stored:
            trainable = [stored[f"t{i}"] for i in range(len(self.model.trainable_variables))]
            state = [stored[f"n{i}"] for i in range(len(self.model.non_trainable_variables))]
        for v, a in zip(self.model.trainable_variables, trainable):
            v.assign(a)
        for v, a in zip(self.model.non_trainable_variables, state):
            v.assign(a)
        if getattr(self, "holders", None) is not None:
            self.holders.put(trainable, state)

    def score(self, read) -> dict:
        """Score every reading, mark the best and return the pool predictions of the best and the last.

        ``read()`` scores the weights now in the model and returns ``val_rmse`` (subset), ``val_pool_rmse``, the times
        and ``pool_pred``."""
        preds = {}
        self.seconds_subset = self.seconds_rest = 0.0
        for row in self.rows:
            self.load(row["reading"])
            got = read()
            row["val_rmse"], row["val_pool_rmse"] = got["val_rmse"], got["val_pool_rmse"]
            self.seconds_subset += got["seconds_subset"]
            self.seconds_rest += got["seconds_rest"]
            preds[row["reading"]] = got["pool_pred"]
        if len(self.rows) > 1 and all(np.array_equal(preds[r["reading"]], preds[self.rows[0]["reading"]], equal_nan=True)
                                      for r in self.rows[1:]):
            files = {hashlib.sha256(self.file(r["reading"]).read_bytes()).hexdigest() for r in self.rows}
            if len(files) > 1:   # raised before any reading is deleted
                raise RuntimeError(f"all {len(self.rows)} readings give the same predictions although their {len(files)} weight "
                                   "files differ: the stored weights do not reach the file's predict")
        best = min(self.rows, key=lambda r: (r["val_pool_rmse"], r["reading"]))   # the earlier one of equals
        for row in self.rows:
            row["kept"] = row is best
        self.kept = {"best_on_val_pool": best["reading"], "last": self.rows[-1]["reading"]}
        return {name: preds[reading] for name, reading in self.kept.items()}

    def row(self, reading: int) -> dict:
        return self.rows[reading - 1]

    def summary(self) -> dict:
        pool = self.row(self.kept["best_on_val_pool"])
        return {"every_seconds": self.every, "n_readings": len(self.rows), "stopping_rule": f"best of {len(self.rows)} readings on the 2,000-galaxy validation pool",
                "best_on_val_pool": {"reading": pool["reading"], "minute": pool["minute"], "is_last": bool(pool.get("last"))},
                "weights_in": self.weights_in, "state_in": self.state_in,
                "seconds_inside_clock": round(self.seconds_inside_clock, 2),
                "seconds_scoring_val_subset_after_clock": round(self.seconds_subset, 1),
                "seconds_scoring_rest_of_pool_after_clock": round(self.seconds_rest, 1), "curve": self.rows}

    def file(self, reading: int) -> Path:
        return self.folder / f"reading_{reading:02d}.npz"

    def clear(self, keep=()) -> None:
        kept = {self.file(r) for r in keep}
        for path in self.folder.glob("reading_*.npz"):
            if path not in kept:
                path.unlink()
