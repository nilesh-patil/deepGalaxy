"""Decode the training images once, into a uint8 cache at a model's input size.

    python -m extra.cache --candidate <training file> --data gz2|desi|all --out build/cache/<name>
    python -m extra.cache --speed build/cache/<name>      read speed of this disk when the cache is not in memory

The training file defines the cached view: ``cache_view(img)`` turns a 424 x 424 RGB PIL image into uint8 (H, W, 3), and
the tag ``CACHE_VIEW`` describes it in words.

Writes ``<set>.u8`` (rows, H, W, 3), ``<set>.ids.txt`` and ``meta.json``. Only training rows are decoded, for the other
campaigns those the manifest leaves in ``train``. A set already cached with the same rows and view is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

PROBES = 8   # rows decoded again to check a cache against a view

_STATE: dict = {}


def load_view(candidate):
    """``(cache_view, CACHE_VIEW)`` of a training file."""
    spec = importlib.util.spec_from_file_location("cache_candidate", str(candidate))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "cache_view", None)) or not isinstance(getattr(module, "CACHE_VIEW", None), str):
        raise SystemExit(f"{candidate}: a file that trains from the cache needs cache_view(img) and the tag CACHE_VIEW")
    return module.cache_view, module.CACHE_VIEW


def gz2_train():
    """The Galaxy Zoo 2 training split. Its image index takes 2.6 GB, so workers are forked from the process that holds
    it."""
    if "split" not in _STATE:
        from vlm import data

        _STATE["split"] = data.GalaxySplit("train", seed=0)
    return _STATE["split"]


def _init(candidate):
    _STATE["candidate"] = candidate


def _place(path, shape):
    """The training file's view and the cache file to write into, opened at a worker's first task."""
    if "view" not in _STATE:
        _STATE["view"] = load_view(_STATE["candidate"])[0]
    if _STATE.get("path") != path:
        _STATE["path"], _STATE["cache"] = path, np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    return _STATE["view"], _STATE["cache"]


def _gz2_rows(task):
    path, shape, rows = task
    view, cache = _place(path, shape)
    for i in rows:
        cache[i] = view(_STATE["split"].image(int(i)))
    cache.flush()
    return len(rows)


def _parquet_rows(task):
    """Decode the wanted rows of one parquet row group into their places."""
    import pyarrow.parquet as pq
    from PIL import Image

    path, shape, (source, group, local, places) = task
    view, cache = _place(path, shape)
    cells = pq.ParquetFile(source).read_row_group(group, columns=["image"]).column("image")
    for k, place in zip(local, places):
        img = Image.open(io.BytesIO(cells[int(k)].as_py()["bytes"])).convert("RGB")
        cache[place] = view(img)
    cache.flush()
    return len(places)


def ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def plan(name: str):
    """``(ids, tasks)`` of one set: the row ids in cache order and the work for the pool."""
    if name == "gz2":
        ids = gz2_train().ids
        return list(ids), [list(range(lo, min(lo + 256, len(ids)))) for lo in range(0, len(ids), 256)]
    import pyarrow.parquet as pq

    from . import manifest, sets

    files = sets.parquet_files(name, "train")
    per_file = [pq.read_table(f, columns=["id_str"]).column("id_str").to_pylist() for f in files]
    ids = manifest.train_ids(name, [i for part in per_file for i in part])
    place = {gid: n for n, gid in enumerate(ids)}
    tasks = []
    for path, part in zip(files, per_file):
        meta, row = pq.ParquetFile(path).metadata, 0
        for group in range(meta.num_row_groups):
            size = meta.row_group(group).num_rows
            wanted = [(k, place[part[row + k]]) for k in range(size) if part[row + k] in place]
            if wanted:
                tasks.append((path, group, [k for k, _ in wanted], [p for _, p in wanted]))
            row += size
    return ids, tasks


def build(candidate, treatment: str, out, workers: int = 7) -> dict:
    from .loader import TREATMENTS

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Fork before load_view imports Keras and JAX into this process. The workers share the image index and import
    # the training file themselves.
    gz2_train()
    forked = multiprocessing.get_context("fork").Pool(workers, initializer=_init, initargs=(str(candidate),))
    try:
        view, words = load_view(candidate)
        meta_path = out / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"view": words, "sets": {}}
        if meta["view"] != words:
            raise SystemExit(f"{out} holds a cache of another view ({meta['view']!r}); use another folder")
        for name in ("gz2",) + TREATMENTS[treatment]:
            ids, tasks = plan(name)
            done = meta["sets"].get(name)
            if done and done["sha256_of_ids"] == ids_sha(ids) and (out / f"{name}.u8").exists():
                print(json.dumps({"set": name, "kept": done["rows"]}), flush=True)
                continue
            if name == "gz2":
                first = view(gz2_train().image(0))
            else:
                import pyarrow.parquet as pq
                from PIL import Image

                cell = pq.ParquetFile(tasks[0][0]).read_row_group(tasks[0][1], columns=["image"]).column("image")[tasks[0][2][0]].as_py()
                first = view(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))
            if first.dtype != np.uint8 or first.ndim != 3 or first.shape[2] != 3:
                raise SystemExit("cache_view must return a uint8 array (H, W, 3)")
            if meta.get("shape") not in (None, list(first.shape)):
                raise SystemExit("cache_view does not return the shape this cache was started with")
            meta["shape"] = list(first.shape)
            shape = (len(ids),) + first.shape
            path = out / f"{name}.u8"
            np.memmap(path, dtype=np.uint8, mode="w+", shape=shape).flush()
            start, rows = time.time(), 0
            pool = forked if name == "gz2" else multiprocessing.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(candidate),))
            try:
                for n in pool.imap_unordered(_gz2_rows if name == "gz2" else _parquet_rows, [(str(path), shape, task) for task in tasks]):
                    rows += n
            finally:
                if pool is not forked:
                    pool.close()
                    pool.join()
            if rows != len(ids):
                raise SystemExit(f"{name}: {rows} rows decoded, {len(ids)} expected")
            (out / f"{name}.ids.txt").write_text("".join(i + "\n" for i in ids), encoding="utf-8")
            seconds = time.time() - start
            meta["sets"][name] = {"rows": len(ids), "sha256_of_ids": ids_sha(ids), "bytes": int(np.prod(shape)),
                                  "seconds": round(seconds, 1), "images_per_second": round(len(ids) / max(seconds, 1e-9), 1), "workers": workers}
            meta_path.write_text(json.dumps(meta, indent=1))
            print(json.dumps(dict(meta["sets"][name], set=name)), flush=True)
    finally:
        forked.close()
        forked.join()
    return meta


def probe(candidate, cache, gz2_train) -> dict:
    """Decode a few cached rows again with the file's view. If the cache was made with it, the difference is 0."""
    view, words = load_view(candidate)
    from .loader import open_cache

    images, ids, meta = open_cache(cache, "gz2")
    rows = np.linspace(0, len(ids) - 1, PROBES).astype(int)
    worst = max(int(np.abs(view(gz2_train.image(int(i))).astype(np.int16) - images[int(i)].astype(np.int16)).max()) for i in rows)
    return {"rows_compared": len(rows), "largest_difference": worst, "same_words": meta["view"] == words}


def read_speed(folder, name: str = "gz2", rows: int = 4000, threads: int = 4) -> dict:
    """Read speed of the disk under a cache, front to back and at random rows, with the page cache dropped first."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    from .loader import open_cache

    images, ids, _ = open_cache(folder, name)
    path, each = Path(folder) / f"{name}.u8", int(np.prod(images.shape[1:]))

    def drop():   # fsync first, pages not yet written cannot be dropped
        fd = os.open(path, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)

    out = {"set": name, "rows": len(ids), "bytes_per_image": each}
    drop()
    start, done = time.time(), 0
    with open(path, "rb", buffering=0) as fh:
        while done < min(2 << 30, len(ids) * each):
            done += len(fh.read(8 << 20))
    seconds = time.time() - start
    out["front_to_back"] = {"megabytes": round(done / 2**20), "megabytes_per_second": round(done / 2**20 / seconds, 1),
                            "images_per_second": round(done / each / seconds)}
    picks = np.random.default_rng(0).permutation(len(ids))[: 2 * rows]
    for label, workers, part in (("random_rows_one_thread", 1, picks[:rows]), (f"random_rows_{threads}_threads", threads, picks[rows:])):
        drop()
        start = time.time()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda i: int(np.array(images[int(i)]).sum()), part))   # touch every byte
        seconds = time.time() - start
        out[label] = {"images": len(part), "images_per_second": round(len(part) / seconds), "megabytes_per_second": round(len(part) * each / 2**20 / seconds, 1)}
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--speed":
        print(json.dumps(read_speed(sys.argv[2], *(sys.argv[3:4])), indent=1))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--data", choices=("gz2", "desi", "all"), default="gz2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    print(json.dumps(build(a.candidate, a.data, a.out, a.workers), indent=1))
    sys.exit(0)
