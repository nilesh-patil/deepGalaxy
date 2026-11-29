"""Loader processes of the encoder runs: row numbers in, uint8 batches out.

Imports no Keras or JAX, so the processes stay light. Images are augmented with ``vlm.data.augment``, as in the VLM
jobs, and resized. The model normalises them on the GPU.
"""

from __future__ import annotations

from collections import deque

import numpy as np

_SPLIT = None


def init_worker(split):
    global _SPLIT
    _SPLIT = split


def to_array(img, px: int) -> np.ndarray:
    """A PIL image as (px, px, 3) uint8."""
    if img.size != (px, px):
        from PIL import Image

        img = img.resize((px, px), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def load_batch(job):
    rows, px, mode, seed = job
    from vlm import data

    rng = np.random.default_rng(seed)
    x = np.empty((len(rows), px, px, 3), np.uint8)
    for j, i in enumerate(rows):
        x[j] = to_array(data.augment(_SPLIT.image(int(i)), mode, rng), px)
    return x, _SPLIT.targets[rows]


def batches(pool, n_rows: int, batch: int, px: int, mode: str, seed: int):
    """Endless shuffled batches, fixed by ``seed``."""
    rng = np.random.default_rng(seed)
    ahead = max(6, 1536 // batch)   # batches in preparation at any time
    pending = deque()

    def jobs():
        count = 0
        while True:
            order = rng.permutation(n_rows)
            for lo in range(0, n_rows - batch + 1, batch):
                count += 1
                yield order[lo:lo + batch], px, mode, [seed, count]

    source = jobs()
    while True:
        while len(pending) < ahead:
            pending.append(pool.apply_async(load_batch, (next(source),)))
        yield pending.popleft().get()
