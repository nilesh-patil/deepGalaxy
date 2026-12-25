"""Galaxy Zoo 2 (SDSS) images, labels and splits.

Source: Hugging Face dataset ``mwalmsley/gz2`` at a pinned revision. Images are 424x424 RGB JPEGs. Labels are the
volunteers' vote fractions for 10 questions with 30 answers. If nobody was asked a question about a galaxy, its votes
are zero and its fractions NaN, and those cells count neither in the loss nor in the score.

Splits (the ids of the drawn ones are stored in ``splits/``)
    test          the official test split
    test_subset   2,000 of its galaxies, for stages that generate text and are slow to score. Every stage is scored on
                  it, so stages can be compared
    val           2,000 galaxies of the official train split. ``val`` with ``n`` rows is the first ``n`` ids of the file
    train         the official train split without the ``val`` ids
    program_pool  2,000 galaxies of ``train``, the only labelled images given to candidates of the program search. It is
                  not part of ``splits_fingerprint()``, its sha256 is in ``vlm/prepare.py``

The seeds and sizes are fixed, every recorded score depends on them.
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

REPO_ID = "mwalmsley/gz2"
REVISION = "7d1040db6ae5da099c710e3a6114349d846481d4"
IMAGE_SIZE = 424

VAL_SEED = 20180402
VAL_POOL_SIZE = 2000
TEST_SUBSET_SEED = 20180403
TEST_SUBSET_SIZE = 2000
PROGRAM_POOL_SEED = 20180404
PROGRAM_POOL_SIZE = 2000

QUESTIONS: "OrderedDict[str, list[str]]" = OrderedDict(
    [
        ("smooth-or-featured", ["smooth", "featured-or-disk", "artifact"]),
        ("disk-edge-on", ["yes", "no"]),
        ("has-spiral-arms", ["yes", "no"]),
        ("bar", ["yes", "no"]),
        ("bulge-size", ["dominant", "obvious", "just-noticeable", "no"]),
        ("something-odd", ["yes", "no"]),
        ("how-rounded", ["round", "in-between", "cigar"]),
        ("bulge-shape", ["round", "boxy", "no-bulge"]),
        ("spiral-winding", ["tight", "medium", "loose"]),
        ("spiral-arm-count", ["1", "2", "3", "4", "more-than-4", "cant-tell"]),
    ]
)

ANSWER_KEYS: list[tuple[str, str]] = [(q, a) for q, answers in QUESTIONS.items() for a in answers]
N_ANSWERS = len(ANSWER_KEYS)
assert N_ANSWERS == 30

# columns of the 30-vector that belong to each question
QUESTION_SLICES: "OrderedDict[str, slice]" = OrderedDict()
_start = 0
for _q, _answers in QUESTIONS.items():
    QUESTION_SLICES[_q] = slice(_start, _start + len(_answers))
    _start += len(_answers)


def fraction_column(question: str, answer: str) -> str:
    return f"{question}-gz2_{answer}_fraction"


def votes_column(question: str) -> str:
    return f"{question}-gz2_total-votes"


FRACTION_COLUMNS = [fraction_column(q, a) for q, a in ANSWER_KEYS]
VOTES_COLUMNS = [votes_column(q) for q in QUESTIONS]

SPLITS_DIR = Path(__file__).resolve().parent / "splits"
VAL_IDS_FILE = SPLITS_DIR / "val_ids.txt"
TEST_SUBSET_IDS_FILE = SPLITS_DIR / "test_subset_ids.txt"
PROGRAM_POOL_IDS_FILE = SPLITS_DIR / "program_pool_ids.txt"


def data_root() -> Path:
    """Folder with ``data/*.parquet``: ``GZ2_DIR`` if set, else the pinned revision, downloaded to the Hugging Face
    cache."""
    env = os.environ.get("GZ2_DIR")
    if env:
        return Path(env)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, allow_patterns=["data/*"])
    )


def _parquet_files(official_split: str) -> list[str]:
    files = sorted(str(p) for p in (data_root() / "data").glob(f"{official_split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for split {official_split!r} under {data_root()}")
    return files


def load_labels(official_split: str):
    """The labels of an official split as a pandas DataFrame, without images."""
    import pandas as pd
    import pyarrow.parquet as pq

    cols = ["id_str"] + FRACTION_COLUMNS + VOTES_COLUMNS
    frames = [pq.read_table(f, columns=cols).to_pandas() for f in _parquet_files(official_split)]
    return pd.concat(frames, ignore_index=True)


def draw_val_ids(train_ids: list[str]) -> list[str]:
    """How ``splits/val_ids.txt`` was drawn."""
    ordered = sorted(train_ids)
    perm = np.random.default_rng(VAL_SEED).permutation(len(ordered))
    return [ordered[i] for i in perm[:VAL_POOL_SIZE]]


def draw_test_subset_ids(test_ids: list[str]) -> list[str]:
    """How ``splits/test_subset_ids.txt`` was drawn."""
    ordered = sorted(test_ids)
    perm = np.random.default_rng(TEST_SUBSET_SEED).permutation(len(ordered))
    return [ordered[i] for i in perm[:TEST_SUBSET_SIZE]]


def draw_program_pool_ids(train_ids: list[str], val_ids: list[str]) -> list[str]:
    """How ``splits/program_pool_ids.txt`` was drawn, from the official train split without the validation pool."""
    held_out = set(val_ids)
    ordered = sorted(s for s in train_ids if s not in held_out)
    perm = np.random.default_rng(PROGRAM_POOL_SEED).permutation(len(ordered))
    return [ordered[i] for i in perm[:PROGRAM_POOL_SIZE]]


def read_program_pool_ids() -> list[str]:
    return PROGRAM_POOL_IDS_FILE.read_text().split()


def program_pool_sha256() -> str:
    return hashlib.sha256(PROGRAM_POOL_IDS_FILE.read_bytes()).hexdigest()


def read_val_ids() -> list[str]:
    return VAL_IDS_FILE.read_text().split()


def read_test_subset_ids() -> list[str]:
    return TEST_SUBSET_IDS_FILE.read_text().split()


def splits_fingerprint() -> str:
    return hashlib.sha256(VAL_IDS_FILE.read_bytes() + TEST_SUBSET_IDS_FILE.read_bytes()).hexdigest()[:16]


class GalaxySplit:
    """One split: ``ids``, ``targets`` (N, 30), ``votes`` (N, 10) and images by position."""

    def __init__(self, name: str, n: int | None = None, seed: int | None = None):
        from datasets import load_dataset

        if name not in ("train", "val", "test", "test_subset", "program_pool"):
            raise ValueError(name)
        official = "test" if name.startswith("test") else "train"
        self.name = name
        self._ds = load_dataset("parquet", data_files=_parquet_files(official), split="train")
        all_ids = self._ds["id_str"]
        row_of = {s: i for i, s in enumerate(all_ids)}

        val_ids = read_val_ids()
        if name == "val":
            ids = val_ids
        elif name == "test_subset":
            ids = read_test_subset_ids()
        elif name == "program_pool":
            ids = read_program_pool_ids()
            if set(ids) & set(val_ids):
                raise RuntimeError("the program pool overlaps the validation pool")
        elif name == "train":
            held_out = set(val_ids)
            ids = sorted(s for s in all_ids if s not in held_out)
            if seed is not None:
                perm = np.random.default_rng(seed).permutation(len(ids))
                ids = [ids[i] for i in perm]
        else:
            ids = sorted(all_ids)
            if seed is not None:
                perm = np.random.default_rng(seed).permutation(len(ids))
                ids = [ids[i] for i in perm]
        if n is not None:
            ids = ids[:n]
        self.ids: list[str] = list(ids)
        self._rows = np.array([row_of[s] for s in self.ids], dtype=np.int64)

        labels = self._ds.select_columns(FRACTION_COLUMNS + VOTES_COLUMNS).with_format("numpy")
        picked = labels[np.sort(self._rows)]
        order = np.argsort(np.argsort(self._rows))
        self.targets = np.stack([picked[c] for c in FRACTION_COLUMNS], axis=1).astype(np.float32)[order]
        self.votes = np.stack([picked[c] for c in VOTES_COLUMNS], axis=1).astype(np.int32)[order]
        self._images = self._ds.select_columns(["image"])

    def __len__(self) -> int:
        return len(self.ids)

    def image(self, i: int):
        """PIL RGB image at position ``i``."""
        _note_read(self.name, self.ids[i])
        return self._images[int(self._rows[i])]["image"].convert("RGB")

    def image_bytes(self, i: int) -> bytes:
        """The stored JPEG bytes at position ``i``."""
        _note_read(self.name, self.ids[i])
        if getattr(self, "_raw", None) is None:
            from datasets import Image as ImageFeature

            self._raw = self._images.cast_column("image", ImageFeature(decode=False))
        return self._raw[int(self._rows[i])]["image"]["bytes"]


# Read log: if GZ2_READ_LOG names a folder, every image handed out is noted there by id, with one file per split and
# process (data-loader workers too). reads_summary counts from these files which images a run really opened.
_READ_LOG: dict = {}


def start_read_log(folder) -> None:
    Path(folder).mkdir(parents=True, exist_ok=True)
    os.environ["GZ2_READ_LOG"] = str(folder)


def _note_read(name: str, gid: str) -> None:
    folder = os.environ.get("GZ2_READ_LOG")
    if not folder:
        return
    key = (os.getpid(), name, folder)
    fd = _READ_LOG.get(key)
    if fd is None:
        fd = _READ_LOG[key] = os.open(os.path.join(folder, f"{name}.{os.getpid()}.txt"),
                                      os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.write(fd, (gid + "\n").encode())


def official_test_ids() -> set[str]:
    from datasets import load_dataset

    return set(load_dataset("parquet", data_files=_parquet_files("test"), split="train").select_columns(["id_str"])["id_str"])


def reads_summary(folder=None, keep_logs: bool = False) -> dict:
    """Count the read log per split: images opened, distinct ids, and how many of the ids lie in the validation pool,
    the official test split and the test subset."""
    folder = Path(folder or os.environ.get("GZ2_READ_LOG") or "")
    if not folder.is_dir():
        return {}
    val_pool, test_ids, subset = set(read_val_ids()), official_test_ids(), set(read_test_subset_ids())
    out = {}
    for name in ("train", "val", "test", "test_subset", "program_pool"):
        files = sorted(folder.glob(f"{name}.*.txt"))
        if not files:
            continue
        reads = [line for f in files for line in f.read_text().split()]
        ids = set(reads)
        out[name] = {"images_opened": len(reads), "distinct_ids": len(ids),
                     "in_validation_pool": len(ids & val_pool), "in_official_test_split": len(ids & test_ids),
                     "in_test_subset": len(ids & subset),
                     "sha256_of_sorted_ids": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]}
        if not keep_logs:
            for f in files:
                f.unlink()
    return out


def train_answer_means() -> np.ndarray:
    """Mean vote fraction per answer over the train split, ignoring NaN. Read from the file stored with the splits."""
    return np.loadtxt(SPLITS_DIR / "train_answer_means.txt", dtype=np.float32)


def augment(img, mode: str, rng: np.random.Generator):
    """Training augmentation.

    ``none``        the image as it is
    ``flip``        random left-right and up-down flips
    ``flip_rot90``  flips and a random multiple of 90 degrees
    ``flip_rot``    flips and a uniform angle in [0, 360)
    """
    from PIL import Image

    if mode == "none":
        return img
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if mode == "flip":
        return img
    if mode == "flip_rot90":
        k = int(rng.integers(0, 4))
        return img.rotate(90 * k) if k else img
    if mode == "flip_rot":
        return img.rotate(float(rng.uniform(0, 360)), resample=Image.BICUBIC)
    raise ValueError(f"unknown augmentation {mode!r}")


def symmetries(image) -> list:
    """The image in the 8 symmetries of the square, in the order of ``cnn.harness.symmetries``."""
    from PIL import Image

    T = Image.Transpose
    return [image] + [image.transpose(op) for op in (T.ROTATE_90, T.ROTATE_180, T.ROTATE_270, T.FLIP_LEFT_RIGHT,
                                                      T.FLIP_TOP_BOTTOM, T.TRANSPOSE, T.TRANSVERSE)]
