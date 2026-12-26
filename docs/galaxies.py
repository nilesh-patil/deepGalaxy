"""Draw the galaxies shown on the website and write their images, votes and predictions to docs/_static/galaxies.

    pixi run --frozen python docs/galaxies.py            write the files
    pixi run --frozen python docs/galaxies.py --check    compare with the files there; exit status 1 if any differs

Needs the Galaxy Zoo 2 test file (``pixi run fetch-data``). Eight shapes, three galaxies each. A test galaxy belongs to a
shape if at least 20 volunteers answered the first question and the vote shares pass the limits in ``SHAPES``. The three are
drawn at random with a fixed seed, before any prediction is looked at. No other choice is made.

The images are from the Sloan Digital Sky Survey, in the form of the Galaxy Zoo Evo dataset, made smaller here. Votes:
Galaxy Zoo 2. Both under CC BY-NC-SA 4.0, see DATA_LICENCE.md.
"""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from search import predictions  # noqa: E402
from vlm import data  # noqa: E402

OUT = REPO / "docs" / "_static" / "galaxies"
SEED = 20180404
PER_SHAPE = 3
MIN_VOLUNTEERS = 20
SIZE = 176

# name, then (question, answer, smallest vote share)
SHAPES = [
    ("Round and smooth", [("smooth-or-featured", "smooth", 0.7), ("how-rounded", "round", 0.6)]),
    ("Smooth, in between", [("smooth-or-featured", "smooth", 0.7), ("how-rounded", "in-between", 0.6)]),
    ("Cigar-shaped", [("smooth-or-featured", "smooth", 0.5), ("how-rounded", "cigar", 0.6)]),
    ("Disk seen edge-on", [("smooth-or-featured", "featured-or-disk", 0.6), ("disk-edge-on", "yes", 0.7)]),
    ("Barred disk", [("smooth-or-featured", "featured-or-disk", 0.6), ("disk-edge-on", "no", 0.7), ("bar", "yes", 0.7)]),
    ("Two spiral arms", [("smooth-or-featured", "featured-or-disk", 0.6), ("has-spiral-arms", "yes", 0.8),
                         ("spiral-arm-count", "2", 0.7)]),
    ("Something odd", [("something-odd", "yes", 0.7)]),
    ("Volunteers split", [("smooth-or-featured", "smooth", 0.4), ("smooth-or-featured", "featured-or-disk", 0.4)]),
]

# job and stage under results/predictions
MODELS = [
    ("Gemma 4 E2B, plain prompt", "gemma4-e2b", "o"),
    ("2018 network", "baseline", "recomputed_bn_best"),
    ("SigLIP 2, 2 hours of training", "enc-siglip2", "f"),
]


def numbers(values) -> list:
    return [None if not np.isfinite(v) else round(float(v), 3) for v in values]


def render() -> dict[str, bytes]:
    test = data._parquet_files("test")
    labels = pq.read_table(test[0], columns=["id_str", *data.FRACTION_COLUMNS, *data.VOTES_COLUMNS]).to_pandas()
    ids = labels["id_str"].tolist()
    place = {galaxy: i for i, galaxy in enumerate(predictions.ids("test"))}  # the stored arrays are sorted by id
    stored = {name: predictions.load(job, stage, "test") for name, job, stage in MODELS}

    rng, taken, chosen = random.Random(SEED), set(), []
    for shape, limits in SHAPES:
        ok = labels[data.votes_column("smooth-or-featured")] >= MIN_VOLUNTEERS
        for question, answer, least in limits:
            ok &= labels[data.fraction_column(question, answer)] >= least
        rows = [i for i in np.flatnonzero(ok.to_numpy()) if i not in taken]
        drawn = rng.sample(rows, PER_SHAPE)
        taken.update(drawn)
        chosen += [(shape, len(rows), int(i)) for i in drawn]

    files, galaxies = {}, []
    images = pq.ParquetFile(test[0])
    for number, (shape, candidates, row) in enumerate(chosen):
        group, first = 0, 0
        while row >= first + images.metadata.row_group(group).num_rows:
            first += images.metadata.row_group(group).num_rows
            group += 1
        cell = images.read_row_group(group, columns=["image"]).column("image")[row - first].as_py()
        picture = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        w, h = picture.size
        cut = round(w * 0.12)  # the outer sky, which has nothing of the galaxy in most images
        picture = picture.crop((cut, cut, w - cut, h - cut)).resize((SIZE, SIZE), Image.LANCZOS)
        out = io.BytesIO()
        picture.save(out, "JPEG", quality=88)
        file = f"{ids[row].removesuffix('.jpg')}.jpg"
        files[file] = out.getvalue()
        galaxies.append({
            "image": file, "shape": shape, "galaxies_of_this_shape": candidates,
            "votes": {q: int(labels[data.votes_column(q)].iloc[row]) for q in data.QUESTIONS},
            "volunteers": numbers(labels.loc[row, data.FRACTION_COLUMNS]),
            "models": [numbers(stored[name][place[ids[row]]]) for name, _, _ in MODELS],
        })
    table = {
        "questions": data.QUESTIONS, "models": [name for name, _, _ in MODELS],
        "predictions": [f"results/predictions/{predictions.name(job, stage, 'test')}" for _, job, stage in MODELS],
        "galaxies": galaxies,
    }
    files["galaxies.json"] = (json.dumps(table, indent=1) + "\n").encode()
    return files


def main() -> int:
    files = render()
    if "--check" in sys.argv[1:]:
        wrong = [n for n, b in files.items() if not (OUT / n).exists() or (OUT / n).read_bytes() != b]
        wrong += [p.name for p in OUT.iterdir() if p.name not in files]
        print("differ: " + ", ".join(wrong) if wrong else f"{len(files)} files as written")
        return bool(wrong)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()
    for name, content in files.items():
        (OUT / name).write_bytes(content)
    print(f"{len(files)} files in {OUT.relative_to(REPO)}, {sum(map(len, files.values())) / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
