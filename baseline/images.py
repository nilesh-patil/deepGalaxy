"""The 2017/18 image pipeline and the loader processes that run it.

Every image: central 250 px crop of the 424 px jpeg, resize to 75x75 (skimage), adaptive histogram equalisation.
Training adds random flips and a rotation by 0 to 44 whole degrees with reflected edges. This follows the ``data.py``
and ``generator.py`` of 2017/18.

No deep-learning library is imported here, so the loader serves Keras on JAX and on PyTorch.
"""

from __future__ import annotations

import multiprocessing
import time
from collections import deque

import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

SPREAD = 125      # half-width of the central crop
INPUT_PX = 75


def preprocess(img, train: bool, rng: np.random.Generator | None = None) -> np.ndarray:
    x = np.asarray(img)
    c = x.shape[0] // 2
    x = x[c - SPREAD:c + SPREAD, c - SPREAD:c + SPREAD, :]
    x = resize(x, (INPUT_PX, INPUT_PX))
    x = equalize_adapthist(x)
    if train:
        state = int(rng.integers(0, 4))
        if state in (1, 3):
            x = np.fliplr(x)
        if state in (2, 3):
            x = np.flipud(x)
        x = rotate(x, int(rng.integers(0, 45)), mode="reflect")
    return np.ascontiguousarray(x, dtype=np.float32)


# loader processes
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _train_batch(rows):
    """Augmented images and their targets. The seeds include the clock, so the augmentation is not repeatable."""
    x = np.stack([preprocess(_SPLIT.image(int(i)), True, np.random.default_rng([int(i), int(time.time_ns() % 2**31)]))
                  for i in rows])
    return x, _SPLIT.targets[rows]


def _eval_batch(rows):
    return np.stack([preprocess(_SPLIT.image(int(i)), False) for i in rows])


class Loader:
    """A pool of ``workers`` processes that prepare batches of one split (0: everything in this process)."""

    def __init__(self, split, workers: int):
        self.split = split
        self.pool = (multiprocessing.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(split,))
                     if workers > 0 else None)

    def _submit(self, fn, rows):
        if self.pool is None:
            _init_worker(self.split)
            return _Done(fn(rows))
        return self.pool.apply_async(fn, (rows,))

    def training_batches(self, batch_size: int, seed: int, ahead: int = 24):
        """Endless shuffled batches, the short last one of a pass dropped. At most ``ahead`` are prepared in advance."""
        rng = np.random.default_rng(seed)
        n = len(self.split)

        def rows():
            while True:
                order = rng.permutation(n)
                for lo in range(0, n - batch_size + 1, batch_size):
                    yield order[lo:lo + batch_size]

        source, pending = rows(), deque()
        while True:
            while len(pending) < (ahead if self.pool is not None else 1):
                pending.append(self._submit(_train_batch, next(source)))
            yield pending.popleft().get()

    def eval_batches(self, batch_size: int, ahead: int = 16):
        """The split in order, without augmentation."""
        starts = iter(range(0, len(self.split), batch_size))
        pending = deque()
        while True:
            while len(pending) < (ahead if self.pool is not None else 1):
                lo = next(starts, None)
                if lo is None:
                    break
                pending.append(self._submit(_eval_batch, np.arange(lo, min(lo + batch_size, len(self.split)))))
            if not pending:
                return
            yield pending.popleft().get()

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Done:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value
