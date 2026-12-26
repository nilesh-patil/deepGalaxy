"""Score a finished image-encoder run on a split.

Rebuilds the model from the run's config and the published weights, loads what the run trained (``<run>/adapter``) and
predicts the split in one pass. Writes ``predictions.jsonl`` and a ``record.json`` like that of ``vlm.evaluate``.

    python -m encoders.evaluate --model siglip2-base --run runs/x/f/round_07 --split test_subset --out runs/x/test_f20
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True, help="folder of a training run (config.yaml, adapter/)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true", help="smoke tests only: allow a run without a GPU")
    a = ap.parse_args()

    os.environ["KERAS_BACKEND"] = "jax"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    import jax
    import keras
    import keras_hub

    from cnn.harness import gpu_memory, run_predict
    from vlm import data
    from vlm.checks import constant_checks
    from vlm.envinfo import environment
    from vlm.score import score, scorer_fingerprint

    from . import model as modelling
    from .config import ENCODERS, load_config, precision_for

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(run / "config.yaml"))
    if cfg["model"] != a.model:
        raise SystemExit("the run was trained with a different model")
    if not a.cpu and not any(d.platform == "gpu" for d in jax.local_devices()):
        raise SystemExit("no JAX GPU backend")
    spec = ENCODERS[a.model]
    trained = json.loads((run / "record.json").read_text()) if (run / "record.json").exists() else {}
    precision = trained.get("precision") or precision_for(a.model)

    t0 = time.time()
    model, info = modelling.build(cfg, precision)
    modelling.load_trained(model, run / "adapter")
    load_seconds = time.time() - t0

    data.start_read_log(out / "ids_read")
    split = data.GalaxySplit(a.split, n=a.n)
    pred, seconds = run_predict(modelling.predictor(model, cfg["image_size"]), split)
    result = score(pred, split.targets, split.votes)
    with open(out / "predictions.jsonl", "w") as fh:
        for i, gid in enumerate(split.ids):
            fh.write(json.dumps({"id": gid, "pred": [None if not np.isfinite(v) else round(float(v), 4) for v in pred[i]]}) + "\n")
    record = {
        "model": a.model, "kind": "image encoder, no language model", "run": a.run, "route": "head", "prompt": None,
        "config": cfg, "pretrained": spec.pretrained, "preset": spec.preset, "handle": spec.handle,
        "input_px": cfg["image_size"], "encoder_training": cfg["encoder"],
        "framework": "Keras 3 on the JAX backend, weights from a KerasHub preset", "backend": keras.backend.backend(),
        "precision": precision,
        "versions": {"keras": keras.__version__, "jax": jax.__version__, "keras_hub": keras_hub.__version__},
        "split": a.split, "n": len(split), "batch_size": modelling.PREDICT_BATCH, "load_seconds": round(load_seconds, 1),
        "predict": {"seconds": round(seconds, 3), "images_per_second": round(len(split) / seconds, 3),
                    "image_tokens": info["image_tokens"]},
        "result": result, "checks": constant_checks(pred, split.targets, split.votes),
        "ids_read": data.reads_summary(out / "ids_read"),
        "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(), "environment": environment(),
        **gpu_memory(),
    }
    if cfg["encoder"] == "frozen":
        record["stage_label"] = "linear-probe"
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"model": a.model, "split": a.split, "n": len(split), "rmse": result["rmse"],
                      "n_missing": result["n_missing"], "images_per_second": record["predict"]["images_per_second"]}))


if __name__ == "__main__":
    main()
