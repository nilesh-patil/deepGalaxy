"""Score a model as shipped: one prompt, default processor settings, no training.

    python -m vlm.zero_shot --model qwen3.5-0.8b --split val --n 200 --out runs/x
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data, models, prompts
from .predict import predict_text
from .score import score, scorer_fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="seed")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = models.MODELS[a.model]
    t0 = time.time()
    model, processor = models.load(spec)
    load_seconds = time.time() - t0
    split = data.GalaxySplit(a.split, n=a.n)
    torch.cuda.reset_peak_memory_stats()
    prompt = prompts.PROMPTS.get(a.prompt, a.prompt)
    pred, replies, stats = predict_text(model, processor, split, prompt, batch_size=a.batch_size,
                                        max_new_tokens=a.max_new_tokens, log_every=5)
    result = score(pred, split.targets, split.votes)
    with open(out / "predictions.jsonl", "w") as fh:
        for i, gid in enumerate(split.ids):
            fh.write(json.dumps({"id": gid, "reply": replies[i],
                                 "pred": [None if not np.isfinite(v) else round(float(v), 4) for v in pred[i]]}) + "\n")
    record = {
        "model": a.model, "model_repo": spec.repo, "model_revision": spec.revision, "four_bit": spec.four_bit,
        "prompt": a.prompt, "split": a.split, "n": len(split), "batch_size": a.batch_size,
        "load_seconds": round(load_seconds, 1),
        "peak_gpu_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "predict": {k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()},
        "result": result, "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"model": a.model, "rmse": result["rmse"], "n_missing": result["n_missing"],
                      "images_per_second": stats["images_per_second"]}))


if __name__ == "__main__":
    main()
