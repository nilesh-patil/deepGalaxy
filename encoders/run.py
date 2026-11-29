"""One training run of an image encoder with the regression head, from a config file.

The config is written as a training file (``<out>/candidate.py``) and run by ``cnn/harness.py``, so clock, budget and
scoring are those of the model ladder. The pretrained weights are downloaded and their checksum is compared with the
pinned one before the clock starts. Afterwards config, weight set and parameter counts are added to ``record.json``.

    python -m encoders.run --config cfg.yaml --out runs/x --train-seconds 1200 --val-n 300
    python -m encoders.run --set model=siglip2-base --set encoder=frozen --out runs/x --train-seconds 1200
    python -m encoders.run --fetch siglip2-base        # only download and check the weights
    python -m encoders.run --config cfg.yaml --out runs/x --train-seconds 7200 --readings-every 300 --test

The trained weights go to ``<out>/adapter``, and ``encoders.evaluate`` scores them on any split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from .config import ENCODERS, load_config, precision_for

TEMPLATE = '''"""Training file of one image-encoder run. Written from the run's config; not edited by hand."""

from pathlib import Path

IDEA = {idea!r}
CATEGORY = "architecture"
FAMILY = "transformer"
PRETRAINED = {pretrained!r}
INPUT_PX = {px}
LOSS = "mean squared error on the vote fractions of asked questions, softmax within each question"
CONFIG = {config!r}
MAX_STEPS = {max_steps!r}
PRECISION = {precision!r}


def train(ctx):
    from encoders import model

    return model.train(ctx, CONFIG, Path(__file__).resolve().parent, MAX_STEPS, PRECISION)
'''


def idea(cfg: dict) -> str:
    how = {"frozen": "encoder frozen, head only (linear-probe)", "full": "every encoder weight trained",
           "lora": f"LoRA rank {cfg['lora_rank']} on {'attention and MLP' if cfg['lora_layers'] == 'all' else 'attention'} layers"}
    return f"image encoder {cfg['model']} + regression head: {how[cfg['encoder']]}, {cfg['image_size']} px, pool {cfg['pool']}"


def weights_file(spec) -> Path:
    """Download the preset unless it is cached. Returns the path of its weights file."""
    import kagglehub

    handle = spec.handle.split("://", 1)[1]
    for name in ("config.json", "metadata.json"):
        kagglehub.model_download(handle, path=name)
    return Path(kagglehub.model_download(handle, path="model.weights.h5"))


def fetch(model: str) -> dict:
    spec = ENCODERS[model]
    path = weights_file(spec)
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    out = {"model": model, "preset": spec.preset, "handle": spec.handle, "bytes": path.stat().st_size,
           "sha256": digest.hexdigest(), "expected_sha256": spec.weights_sha256}
    out["matches"] = out["sha256"] == spec.weights_sha256
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[], help="key=value override (YAML value)")
    ap.add_argument("--out")
    ap.add_argument("--train-seconds", type=float, default=1200)
    ap.add_argument("--max-steps", type=int, help="smoke tests only: stop after this many steps")
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--test", action="store_true", help="also score the test subset and the official test split")
    ap.add_argument("--test-n", type=int, help="smoke tests only")
    ap.add_argument("--precision", choices=("mixed_float16", "float32"),   # default: config.precision_for(model)
                    help="a setting of the rig, not of the search")
    ap.add_argument("--fetch", metavar="MODEL", help="only download and check the pretrained weights of MODEL")
    ap.add_argument("--readings-every", type=float, metavar="SECONDS",
                    help="copy the weights every so many seconds of training; afterwards score every copy on the whole validation "
                         "pool and keep the best on the pool and the last (cnn/readings.py)")
    ap.add_argument("--score-stored", metavar="RUN", help="score the checkpoints an earlier run with --readings-every kept "
                    "(cnn/harness.py); --train-seconds is then only the short run that rebuilds the model")
    ap.add_argument("--checkpoints", help="with --score-stored: which checkpoints (default: both)")
    ap.add_argument("--tta", action="store_true", help="with --score-stored: average over the 8 symmetries of the image (cnn/harness.py)")
    a = ap.parse_args()

    if a.fetch:
        result = fetch(a.fetch)
        print(json.dumps(result))
        sys.exit(0 if result["matches"] else 1)
    if not (a.config or a.set):
        ap.error("give --config or --set model=...")
    if not a.out:
        ap.error("--out is required")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = load_config(a.config, overrides)
    spec = ENCODERS[cfg["model"]]
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    notes = out / "encoder_notes.json"
    notes.unlink(missing_ok=True)
    candidate = out / "candidate.py"
    candidate.write_text(TEMPLATE.format(idea=idea(cfg), pretrained="other: " + spec.pretrained, px=cfg["image_size"],
                                         config=cfg, max_steps=a.max_steps,
                                         precision=a.precision or precision_for(cfg["model"])))

    weights = fetch(cfg["model"])   # before the clock starts
    if not weights["matches"]:
        raise SystemExit(f"the weights of {spec.preset} on this disk are not the pinned ones: {json.dumps(weights)}")

    from cnn import harness

    argv = ["cnn.harness", "--candidate", str(candidate), "--out", str(out), "--train-seconds", str(a.train_seconds),
            "--val-n", str(a.val_n)] + (["--test"] if a.test else []) + (["--test-n", str(a.test_n)] if a.test_n else [])
    if a.readings_every:   # train_on_batch keeps the model's variables current, so --weights-in is not needed
        argv += ["--readings-every", str(a.readings_every)]
    if a.score_stored:
        argv += ["--score-stored", a.score_stored] + (["--checkpoints", a.checkpoints] if a.checkpoints else []) + (["--tta"] if a.tta else [])
    saved, sys.argv = sys.argv, argv
    try:
        harness.main()
    finally:
        sys.argv = saved
        record_path = out / "record.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            extra = json.loads(notes.read_text()) if notes.exists() else {"config": cfg}
            versions = dict(record.get("versions", {}), **extra.pop("versions", {}))
            record.update(extra, versions=versions, model=cfg["model"], pretrained=spec.pretrained,
                          weights_sha256=weights["sha256"], weights_fetched_before_clock=True)
            record_path.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
