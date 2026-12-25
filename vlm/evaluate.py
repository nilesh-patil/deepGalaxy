"""Score a model on a split with ``vlm/score.py``: the base model with any prompt, or a run with its adapter.

    python -m vlm.evaluate --model qwen3.5-0.8b --split val --n 500 --out runs/x/o
    python -m vlm.evaluate --model qwen3.5-0.8b --run runs/x/f/round_07 --split test --out runs/x/f_test
    python -m vlm.evaluate --model qwen3.5-0.8b --run runs/x/f/round_03 --prompt-file p.txt --split test --out ...

Image settings come from the run's config. Writes ``predictions.jsonl`` and ``record.json`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data, models, prompts
from .config import load_config
from .predict import predict_head, predict_text
from .envinfo import environment
from .score import score, scorer_fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", help="folder of a training run (config.yaml, adapter/, head.pt)")
    ap.add_argument("--prompt", default=None, help="a key of prompts.PROMPTS (default: the run's prompt, else seed)")
    ap.add_argument("--prompt-file", help="file with the literal prompt text")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="text route: the repetition penalty of the generation (1.0: plain greedy decoding); "
                         "default: the one in the model's shipped generation settings")
    ap.add_argument("--reasoning", action="store_true",
                    help="text route: leave the model's reasoning mode on; the reply after the reasoning block is parsed")
    ap.add_argument("--all-symmetries", action="store_true",
                    help="head route: every image in its 8 symmetries, the head's outputs averaged")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = models.MODELS[a.model]
    models.REASONING = a.reasoning
    cfg = None
    if a.run:
        cfg = load_config(str(Path(a.run) / "config.yaml"))
        if cfg["model"] != a.model:
            raise SystemExit("the run was trained with a different model")
    t0 = time.time()
    model, processor = models.load(spec)
    head = None
    if a.run:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(a.run) / "adapter"))
        if cfg["route"] == "head":
            head = models.FractionHead(models.hidden_size(model), cfg["head_width"]).to(model.device)
            head.load_state_dict(torch.load(Path(a.run) / "head.pt", map_location=model.device))
    load_seconds = time.time() - t0

    if a.prompt_file:
        prompt, prompt_name = Path(a.prompt_file).read_text(), "file"
    else:
        prompt_name = a.prompt or (cfg["prompt"] if cfg else "seed")
        prompt = prompts.PROMPTS.get(prompt_name, prompt_name)
    kw = dict(image_size=cfg["image_size"], processor_kwargs=cfg["processor_kwargs"]) if cfg else {}
    data.start_read_log(out / "ids_read")
    split = data.GalaxySplit(a.split, n=a.n)
    torch.cuda.reset_peak_memory_stats()
    batch_size = a.batch_size or models.eval_batch_size(spec)
    replies = None
    if a.all_symmetries and head is None:
        raise SystemExit("--all-symmetries is for a run of the head route")
    if head is not None:
        pred, stats = predict_head(model, head, processor, split, prompt, batch_size=batch_size,
                                   all_symmetries=a.all_symmetries, **kw)
    else:
        pred, replies, stats = predict_text(model, processor, split, prompt, batch_size=batch_size,
                                            max_new_tokens=a.max_new_tokens, log_every=10, reasoning=a.reasoning,
                                            repetition_penalty=a.repetition_penalty, **kw)
    result = score(pred, split.targets, split.votes)
    with open(out / "predictions.jsonl", "w") as fh:
        for i, gid in enumerate(split.ids):
            row = {"id": gid, "pred": [None if not np.isfinite(v) else round(float(v), 4) for v in pred[i]]}
            if replies is not None:
                row["reply"] = replies[i]
            fh.write(json.dumps(row) + "\n")
    record = {
        "model": a.model, "model_repo": spec.repo, "model_revision": spec.revision, "four_bit": spec.four_bit,
        "run": a.run, "route": cfg["route"] if cfg else "text", "prompt_name": prompt_name, "prompt": prompt,
        "split": a.split, "n": len(split), "batch_size": batch_size, "load_seconds": round(load_seconds, 1),
        **({"reasoning": True, "max_new_tokens": a.max_new_tokens} if a.reasoning else {}),
        **({"all_symmetries": True} if a.all_symmetries else {}),
        "peak_gpu_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "predict": {k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()},
        "result": result, "ids_read": data.reads_summary(out / "ids_read"),
        "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(),
        "environment": environment(),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"model": a.model, "split": a.split, "n": len(split), "rmse": result["rmse"],
                      "n_missing": result["n_missing"], "images_per_second": stats["images_per_second"]}))


if __name__ == "__main__":
    main()
