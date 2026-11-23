"""Training batches for the control and more-data runs, which should differ in data and output heads only.

In a control every row is a Galaxy Zoo 2 training row. With more data the first half of a batch is Galaxy Zoo 2 and the
second half is drawn from one pool of all other campaigns. Each pool is used in passes: a permutation cut into pieces,
the remainder dropped. Rows and augmentation of a step depend on ``(seed, step)`` alone.

Images come from a uint8 cache (``extra/cache.py``). Augmentation moves pixels without interpolation: ``dihedral`` is
one of the 8 symmetries of the square, ``turn`` a cyclic shift along the second axis (an angle in such views), reversed
half of the time.

Targets are float32 (batch, answers of all heads), NaN where the image was not shown in that campaign or the question
got no votes. ``main`` holds the 30 scored answers, then comes one head per campaign. ``LOSS_RULE`` says how the heads
add up, the training file computes it.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

TREATMENTS = {"gz2": (), "desi": ("gz_desi",), "all": ("gz_desi", "gz_hubble", "gz_candels")}
BATCH_RULE = ("control: every row a Galaxy Zoo 2 training row; more data: first half of the batch Galaxy Zoo 2 training rows, second "
              "half rows of the other campaigns drawn from one pool (so in proportion to each set's training rows); each pool in "
              "passes, a pass = a permutation cut into pieces, remainder dropped; rows and augmentation of a step depend on "
              "(seed, step) only")
LOSS_RULE = ("head 'main' (the 30 Galaxy Zoo 2 answers): the training file's own loss on the vote fractions; every other head: the "
             "same form on its own columns, sum over the cells that count (row shown in that campaign, question got votes) / "
             "number of such cells; total = main + mean of the other heads that have a counting cell in the batch")
MAIN, OTHER, DRAWS = 1, 2, 3   # random streams, part of the seed


def dihedral(x: np.ndarray, which: np.ndarray) -> np.ndarray:
    """(B, S, S, C): which[b] % 4 quarter turns of image b, mirrored if which[b] >= 4."""
    out = np.empty_like(x)
    for k in range(8):
        rows = np.flatnonzero(which == k)
        if len(rows):
            part = np.rot90(x[rows], k % 4, axes=(1, 2))
            out[rows] = part[:, :, ::-1] if k >= 4 else part
    return out


def turn(x: np.ndarray, shifts: np.ndarray, flips: np.ndarray) -> np.ndarray:
    """(B, R, T, C): ``out[b, r, a]`` is ``x[b, r, (shifts[b] + a) % T]``, or ``x[b, r, (shifts[b] - a) % T]`` where
    flips[b] is set."""
    out = np.empty_like(x)
    for b in range(len(x)):   # np.roll per image is far quicker than fancy indexing
        if flips[b]:
            out[b] = np.roll(x[b][:, ::-1], int(shifts[b]) + 1, axis=1)
        else:
            out[b] = np.roll(x[b], -int(shifts[b]), axis=1)
    return out


AUGMENTS = ("dihedral", "turn", "none")


class Sampler:
    """Picks the rows of each step and builds the batch.

    ``images`` has one uint8 array (rows, H, W, 3) per set, in the row order of ``targets``. The first set is the main
    pool, the others together form the second pool."""

    def __init__(self, images, targets: np.ndarray, batch_size: int, seed: int, augment: str):
        if augment not in AUGMENTS:
            raise ValueError(f"augment must be one of {AUGMENTS}")
        sizes = [len(a) for a in images]
        if sum(sizes) != len(targets):
            raise ValueError("images and targets do not have the same number of rows")
        self.images, self.targets = list(images), targets
        self.starts = np.cumsum([0] + sizes)
        self.n_main, self.n_other = sizes[0], int(sum(sizes[1:]))
        self.batch_size, self.seed, self.augment = int(batch_size), int(seed), augment
        if self.n_other and self.batch_size % 2:
            raise ValueError("a batch with rows of other campaigns needs an even size")
        self.per_step = (self.batch_size // 2, self.batch_size // 2) if self.n_other else (self.batch_size, 0)
        if self.n_main < self.per_step[0] or (self.n_other and self.n_other < self.per_step[1]):
            raise ValueError("a pool is smaller than its share of one batch")
        self._passes: dict = {}

    def _piece(self, stream: int, n: int, size: int, step: int) -> np.ndarray:
        steps_per_pass = n // size
        number, at = divmod(step, steps_per_pass)
        order = self._passes.get((stream, number))
        if order is None:
            order = np.random.default_rng([self.seed, stream, number]).permutation(n)
            for old in [k for k in self._passes if k[0] == stream and abs(k[1] - number) > 1]:
                del self._passes[old]
            self._passes[(stream, number)] = order
        return order[at * size:(at + 1) * size]

    def rows(self, step: int) -> np.ndarray:
        """Row numbers into ``targets``, main rows first."""
        main = self._piece(MAIN, self.n_main, self.per_step[0], step)
        if not self.n_other:
            return main
        return np.concatenate([main, self.n_main + self._piece(OTHER, self.n_other, self.per_step[1], step)])

    def per_set(self, step: int) -> np.ndarray:
        return np.bincount(np.searchsorted(self.starts, self.rows(step), side="right") - 1, minlength=len(self.images))

    def passes(self, steps: int) -> float:
        """How often the main pool has been gone through after ``steps`` steps."""
        return steps * self.per_step[0] / self.n_main

    def batch(self, step: int):
        """``(x, y, mask)``: uint8 (B, H, W, 3), float32 (B, answers) with NaN where a cell does not count, 0/1."""
        rows = self.rows(step)
        which = np.searchsorted(self.starts, rows, side="right") - 1
        x = np.empty((len(rows),) + self.images[0].shape[1:], np.uint8)
        for k in np.unique(which):
            here = np.flatnonzero(which == k)
            local = rows[here] - self.starts[k]
            order = np.argsort(local, kind="stable")   # read each file front to back
            x[here[order]] = self.images[k][local[order]]
        draw = np.random.default_rng([self.seed, DRAWS, step])
        if self.augment == "dihedral":
            x = dihedral(x, draw.integers(0, 8, size=len(rows)))
        elif self.augment == "turn":
            x = turn(x, draw.integers(0, x.shape[2], size=len(rows)), draw.integers(0, 2, size=len(rows)).astype(bool))
        y = self.targets[rows]
        return np.ascontiguousarray(x), y, np.isfinite(y).astype(np.float32)


class Feed:
    """Batches in step order, prepared ahead by threads. ``images_per_set`` counts the rows handed out."""

    def __init__(self, sampler: Sampler, sets, heads, answer_means, workers: int = 4, ahead: int = 12):
        from concurrent.futures import ThreadPoolExecutor

        self.sampler, self.sets, self.heads, self.answer_means = sampler, list(sets), heads, answer_means
        self.batch_size = sampler.batch_size
        self.images_per_set = np.zeros(len(self.sets), np.int64)
        self.steps = 0
        self._pool = ThreadPoolExecutor(max(1, int(workers)))
        self._ahead, self._next, self._pending = max(1, int(ahead)), 0, []

    def __iter__(self):
        return self

    def __next__(self):
        while len(self._pending) < self._ahead:
            self._pending.append(self._pool.submit(self.sampler.batch, self._next))
            self._next += 1
        out = self._pending.pop(0).result()
        self.images_per_set += self.sampler.per_set(self.steps)
        self.steps += 1
        return out

    def close(self):
        for f in self._pending:
            f.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def summary(self) -> dict:
        return {"steps_handed_out": self.steps, "images_per_set": dict(zip(self.sets, (int(c) for c in self.images_per_set))),
                "passes_over_gz2_train": round(self.sampler.passes(self.steps), 4)}


def py_dataset(sampler: Sampler, steps: int):
    """The sampler as a ``keras.utils.PyDataset``, one item per step."""
    import keras

    class Batches(keras.utils.PyDataset):
        def __len__(self):
            return int(steps)

        def __getitem__(self, step):
            return sampler.batch(int(step))

    return Batches()


# tables of the runs

class Rows:
    """The images of one cache file, (rows, H, W, 3) uint8, read with one call per image. A memory map reads page by
    page, too slow for caches larger than the memory. Thread-safe."""

    def __init__(self, path, shape):
        self.shape, self.dtype = tuple(int(s) for s in shape), np.dtype(np.uint8)
        self._each = int(np.prod(self.shape[1:]))
        self._fd = os.open(path, os.O_RDONLY)
        if os.fstat(self._fd).st_size != self.shape[0] * self._each:
            raise ValueError(f"{path} does not hold {self.shape[0]} images of {self.shape[1:]}")

    def __len__(self) -> int:
        return self.shape[0]

    def _read(self, first: int, count: int) -> np.ndarray:
        if first < 0 or count < 0 or first + count > self.shape[0]:
            raise IndexError("row outside the cache")
        out = np.empty((count,) + self.shape[1:], np.uint8)
        if not count:
            return out
        flat, done, offset = memoryview(out).cast("B"), 0, first * self._each
        while done < len(flat):
            piece = os.pread(self._fd, min(len(flat) - done, 1 << 30), offset + done)
            if not piece:
                raise OSError("the cache file ended early")
            flat[done:done + len(piece)] = piece
            done += len(piece)
        return out

    def __getitem__(self, rows):
        if isinstance(rows, (int, np.integer)):
            return self._read(int(rows) % self.shape[0] if rows < 0 else int(rows), 1)[0]
        if isinstance(rows, slice):
            start, stop, stride = rows.indices(self.shape[0])
            if stride != 1:
                raise IndexError("only slices of consecutive rows")
            return self._read(start, max(0, stop - start))
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty((len(rows),) + self.shape[1:], np.uint8)
        for n, r in enumerate(rows.tolist()):
            out[n] = self._read(r, 1)[0]
        return out

    def __del__(self):
        try:
            os.close(self._fd)
        except (OSError, AttributeError, TypeError):
            pass


def open_cache(folder, name: str):
    """Images (``Rows``), row ids and ``meta.json`` of one set."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    ids = (folder / f"{name}.ids.txt").read_text(encoding="utf-8").split("\n")[:-1]
    shape = (len(ids),) + tuple(meta["shape"])
    return Rows(folder / f"{name}.u8", shape), ids, meta


def table(treatment: str, cache, gz2_train=None) -> dict:
    """Everything a run of ``treatment`` ("gz2", "desi" or "all") trains on.

    ``heads`` maps a campaign to its columns of ``targets``, "main" first, ``questions`` does the same per question.
    Raises if the cache does not hold the training rows of the split and manifest in their order."""
    from vlm import data

    from . import manifest, sets

    gz2 = gz2_train if gz2_train is not None else data.GalaxySplit("train", seed=0)
    images, ids, meta = open_cache(cache, "gz2")
    if ids != list(gz2.ids):
        raise RuntimeError("the cache of Galaxy Zoo 2 does not hold the training rows in their order; build it again")
    names, all_images, blocks = ["gz2"], [images], []
    heads: "OrderedDict[str, slice]" = OrderedDict(main=slice(0, data.N_ANSWERS))
    questions: "OrderedDict[str, slice]" = OrderedDict()
    start = 0
    for question, answers in data.QUESTIONS.items():
        questions[f"{question}-gz2"] = slice(start, start + len(answers))
        start += len(answers)
    for key in TREATMENTS[treatment]:
        campaigns = sets.tree(sets.label_columns(key))
        fractions = [f"{q}_{a}_fraction" for qs in campaigns.values() for q, answers in qs.items() for a in answers]
        frame = sets.labels(key, ["id_str"] + fractions)
        wanted = manifest.train_ids(key, frame["id_str"].tolist())
        images, ids, _ = open_cache(cache, key)
        if ids != wanted:
            raise RuntimeError(f"the cache of {key} does not hold the manifest's training rows in file order; build it again")
        keep = frame["id_str"].isin(set(wanted)).to_numpy()
        for campaign, qs in campaigns.items():
            head_start = start
            for question, answers in qs.items():
                questions[question] = slice(start, start + len(answers))
                start += len(answers)
            heads[campaign] = slice(head_start, start)
        blocks.append(frame[fractions].to_numpy(np.float32)[keep])
        names.append(key)
        all_images.append(images)
    sizes = [len(a) for a in all_images]
    targets = np.full((sum(sizes), start), np.nan, np.float32)
    targets[: sizes[0], : data.N_ANSWERS] = gz2.targets
    row, column = sizes[0], data.N_ANSWERS
    for block in blocks:
        targets[row:row + len(block), column:column + block.shape[1]] = block
        row, column = row + len(block), column + block.shape[1]
    with np.errstate(all="ignore"):
        means = np.nanmean(targets, axis=0).astype(np.float32)
    means[: data.N_ANSWERS] = data.train_answer_means()
    return {"treatment": treatment, "sets": names, "images": all_images, "targets": targets, "heads": heads, "questions": questions,
            "answer_means": means, "rows_per_set": OrderedDict(zip(names, sizes)), "cache": meta}
