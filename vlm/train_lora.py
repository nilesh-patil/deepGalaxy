"""LoRA fine-tuning of a vision-language model on Galaxy Zoo vote fractions.

    python -m vlm.train_lora --config cfg.yaml --out runs/x --train-seconds 1200 --val-n 500

``route: text``  the model writes the fractions as text, trained with cross-entropy on the reply tokens
``route: head``  a small regression head reads the hidden state of the last prompt token, trained with MSE on the
                 cells of the questions that were asked

Trains for a fixed time (or number of steps, for smoke tests), scores the validation subset once and writes
``record.json``, ``val_predictions.jsonl`` and the weights to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data, models, prompts
from .checks import constant_checks
from .config import load_config
from .predict import predict_head, predict_text
from .envinfo import environment
from .score import score, scorer_fingerprint


def prompt_of(cfg: dict) -> str:
    return prompts.PROMPTS.get(cfg["prompt"], cfg["prompt"])


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, split: data.GalaxySplit, augment: str, seed: int):
        self.split, self.augment, self.seed = split, augment, seed
        self.fill = data.train_answer_means()

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, i, info.id if info else 0, int(time.time_ns() % 2**31)])
        img = data.augment(self.split.image(i), self.augment, rng)
        return img, self.split.targets[i]


class Collate:
    def __init__(self, processor, cfg: dict, fill: np.ndarray, prefix_ids: torch.Tensor | None):
        self.processor, self.cfg, self.fill, self.prefix_ids = processor, cfg, fill, prefix_ids

    def __call__(self, batch):
        images = [b[0] for b in batch]
        y = np.stack([b[1] for b in batch])
        cfg = self.cfg
        kw = dict(image_size=cfg["image_size"], processor_kwargs=cfg["processor_kwargs"])
        if cfg["route"] == "head":
            enc = models.encode(self.processor, images, prompt_of(cfg), **kw)
            return dict(enc), torch.from_numpy(y)
        filled = np.where(np.isnan(y), self.fill[None, :], y)
        targets = [prompts.format_target(row, cfg["answer_format"]) for row in filled]
        enc = models.encode(self.processor, images, prompt_of(cfg), targets, **kw)
        ids = enc["input_ids"]
        n = self.prefix_ids.shape[0]
        same = (ids[:, :n] == self.prefix_ids[None, :]).long().cumprod(1).sum(1)
        cut = int(same.min())
        if cut < n - 2:
            raise RuntimeError(f"prompt prefix differs between samples ({cut} of {n} tokens match)")
        labels = ids.clone()
        labels[:, :cut] = -100
        labels[enc["attention_mask"] == 0] = -100
        out = dict(enc)
        out["labels"] = labels
        return out, torch.from_numpy(y)


def masked_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mask = torch.isfinite(y)
    diff = (pred - torch.where(mask, y, torch.zeros_like(y))) * mask
    return (diff ** 2).sum() / mask.sum().clamp(min=1)


def check_reply_loss(model, inputs: dict, labels: torch.Tensor) -> dict | None:
    """``models.reply_loss`` against the model's own loss on the first batch, without dropout."""
    model.eval()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                ref = float(model(**inputs, labels=labels).loss)
            ours = float(models.reply_loss(model, inputs, labels))
        return {"model_loss": round(ref, 5), "reply_loss": round(ours, 5)}
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        return None  # the full logits did not fit at this batch size
    finally:
        model.train()


def run(cfg: dict, out_dir: Path, *, train_seconds: float | None, max_steps: int | None, val_n: int,
        train_n: int | None, workers: int = 6, save: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data.start_read_log(out_dir / "ids_read")   # notes the id of every image opened
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(cfg["seed"])
    spec = models.MODELS[cfg["model"]]
    t_load = time.time()
    model, processor = models.load(spec)
    load_seconds = time.time() - t_load
    model = models.add_lora(model, rank=cfg["lora_rank"], layers=cfg["lora_layers"], train_vision=cfg["train_vision"])
    if cfg["grad_checkpoint"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    head = None
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"]}]
    if cfg["route"] == "head":
        head = models.FractionHead(models.hidden_size(model), cfg["head_width"]).to(model.device)
        params.append({"params": list(head.parameters()), "lr": cfg["head_lr"]})
    n_trainable = sum(p.numel() for g in params for p in g["params"])
    opt = torch.optim.AdamW(params, weight_decay=cfg["weight_decay"])
    base_lrs = [g["lr"] for g in params]

    train = data.GalaxySplit("train", n=train_n, seed=cfg["seed"])
    prefix_ids = None
    if cfg["route"] == "text":
        prefix_ids = models.encode(processor, [train.image(0)], prompt_of(cfg), image_size=cfg["image_size"],
                                   processor_kwargs=cfg["processor_kwargs"])["input_ids"][0]
    ds = TrainSet(train, cfg["augment"], cfg["seed"])
    loader = torch.utils.data.DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, num_workers=workers,
        collate_fn=Collate(processor, cfg, ds.fill, prefix_ids), persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None)

    def lr_scale(step: int, elapsed: float) -> float:
        warm = min(1.0, (step + 1) / max(1, cfg["warmup_steps"]))
        frac = elapsed / train_seconds if train_seconds else step / max(1, max_steps)
        return warm * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))

    torch.cuda.reset_peak_memory_stats()
    model.train()
    if head is not None:
        head.train()
    step, images_seen, losses, step_times, seq_len, loss_check = 0, 0, [], [], 0, None
    log = open(out_dir / "train_log.jsonl", "w")
    t0 = time.time()
    done = False
    while not done:
        for inputs, y in loader:
            ts = time.time()
            elapsed = ts - t0
            if (train_seconds and elapsed >= train_seconds) or (max_steps and step >= max_steps):
                done = True
                break
            scale = lr_scale(step, elapsed)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * scale
            inputs = {k: v.to(model.device, non_blocking=True) for k, v in inputs.items()}
            seq_len = int(inputs["input_ids"].shape[1])
            labels = inputs.pop("labels", None)
            if step == 0 and labels is not None:
                loss_check = check_reply_loss(model, inputs, labels)
                opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if cfg["route"] == "text":
                    loss = models.reply_loss(model, inputs, labels)
                else:
                    h = models.hidden_states(model, inputs)
                    loss = masked_mse(head(h, inputs["attention_mask"]), y.to(model.device))
            (loss / cfg["grad_accum"]).backward()
            if (step + 1) % cfg["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step += 1
            images_seen += y.shape[0]
            losses.append(float(loss))
            step_times.append(time.time() - ts)
            if step % 10 == 0:
                log.write(json.dumps({"step": step, "elapsed": round(time.time() - t0, 1),
                                      "loss": round(float(np.mean(losses[-10:])), 5)}) + "\n")
                log.flush()
                print(f"step {step} loss {np.mean(losses[-10:]):.4f} {time.time() - t0:.0f}s", flush=True)
    train_elapsed = time.time() - t0
    log.close()
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    del loader

    val = data.GalaxySplit("val", n=val_n)
    kw = dict(image_size=cfg["image_size"], processor_kwargs=cfg["processor_kwargs"])
    if cfg["route"] == "text":
        pred, replies, pstats = predict_text(model, processor, val, prompt_of(cfg), batch_size=models.eval_batch_size(spec),
                                             max_new_tokens=cfg["max_new_tokens"], **kw)
    else:
        pred, pstats = predict_head(model, head, processor, val, prompt_of(cfg),
                                    batch_size=models.eval_batch_size(spec), **kw)
        replies = None
    result = score(pred, val.targets, val.votes)

    with open(out_dir / "val_predictions.jsonl", "w") as fh:
        for i, gid in enumerate(val.ids):
            row = {"id": gid, "pred": [None if not np.isfinite(v) else round(float(v), 4) for v in pred[i]]}
            if replies is not None:
                row["reply"] = replies[i]
            fh.write(json.dumps(row) + "\n")
    if save:
        model.save_pretrained(out_dir / "adapter")
        if head is not None:
            torch.save(head.state_dict(), out_dir / "head.pt")

    steady = step_times[5:] or step_times
    sec_per_step = float(np.median(steady)) if steady else float("nan")
    wall_per_step = train_elapsed / max(1, step)
    record = {
        "config": cfg,
        "model_repo": spec.repo,
        "model_revision": spec.revision,
        "four_bit": spec.four_bit,
        "trainable_params": int(n_trainable),
        "steps": step,
        "images_seen": images_seen,
        "train_seconds": round(train_elapsed, 1),
        "load_seconds": round(load_seconds, 1),
        "seconds_per_step_gpu": round(sec_per_step, 4),
        "seconds_per_step_wall": round(wall_per_step, 4),
        "images_per_20min": int(1200 / wall_per_step * cfg["batch_size"]) if step else 0,
        "sequence_length": seq_len,
        "peak_gpu_gb_allocated": round(peak_alloc, 2),
        "peak_gpu_gb_reserved": round(peak_reserved, 2),
        "reply_loss_check": loss_check,
        "first_loss": round(float(np.mean(losses[:5])), 5) if losses else None,
        "last_loss": round(float(np.mean(losses[-5:])), 5) if losses else None,
        "val_n": len(val),
        "val": result,
        "val_checks": constant_checks(pred, val.targets, val.votes),
        "ids_read": data.reads_summary(out_dir / "ids_read"),
        "val_predict": {k: round(v, 3) if isinstance(v, float) else v for k, v in pstats.items()},
        "scorer": scorer_fingerprint(),
        "environment": environment(),
        "splits": data.splits_fingerprint(),
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=1))
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[], help="key=value override (YAML value)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-seconds", type=float)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--train-n", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    if not (a.train_seconds or a.max_steps):
        ap.error("give --train-seconds or --max-steps")
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    rec = run(load_config(a.config, overrides), Path(a.out), train_seconds=a.train_seconds, max_steps=a.max_steps,
              val_n=a.val_n, train_n=a.train_n, workers=a.workers, save=not a.no_save)
    short = {k: rec[k] for k in ("steps", "seconds_per_step_wall", "images_per_20min", "peak_gpu_gb_reserved", "last_loss")}
    print(json.dumps({**short, "val_rmse": rec["val"]["rmse"], "n_missing": rec["val"]["n_missing"]}))


if __name__ == "__main__":
    main()
