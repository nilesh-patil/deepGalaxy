"""LoRA training of the text route on recorded requests and their target replies (variant B of
``results/protocol_dspy_autoresearch.md``).

The pairs come from ``search/program_run.py --record-only``. Each holds a chat-completions body that a candidate
program sent about a training galaxy, and the reply it expects. Images are references: ``galaxy`` for the galaxy
itself, ``program_pool:<id>`` for an example from the program pool. Requests become model input as in
``vlm/serve.py``, plain ones through ``models.prompt_text`` and the rest through ``serve.render_conversation``.

The loss is the cross-entropy of the reply and the end-of-turn marker. All requests of a batch have the same number of
images. The galaxy's image is augmented as the config says, example images are not.

Model loading is not counted in the training time. ``--readings R`` saves the adapter at R evenly spaced times, the
last one at the end (the 2-hour run).

    python -m vlm.train_requests --pairs runs/x/record/pairs.jsonl --config cfg.yaml --out runs/x/train --train-seconds 1200
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data, models, wire
from .config import load_config
from .envinfo import environment

POOL_REF = "program_pool:"


class Requests(torch.utils.data.Dataset):
    """The recorded pairs, with images from the training split and the program pool."""

    def __init__(self, pairs: list[dict], augment: str, seed: int):
        self.pairs, self.augment, self.seed = pairs, augment, seed
        gids = sorted({p["id"] for p in pairs})
        self.train = data.GalaxySplit("train")
        index = {g: i for i, g in enumerate(self.train.ids)}
        missing = [g for g in gids if g not in index]
        if missing:
            raise RuntimeError(f"{len(missing)} recorded galaxies are not in the training split, e.g. {missing[:3]}")
        self.train_index = index
        self.pool = data.GalaxySplit("program_pool")
        self.pool_index = {g: i for i, g in enumerate(self.pool.ids)}
        self.n_images = [sum(1 for m in p["body"]["messages"] if isinstance(m["content"], list)
                             for part in m["content"] if part["type"] == "image_url") for p in pairs]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        pair = self.pairs[i]
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, i, info.id if info else 0, int(time.time_ns() % 2**31)])
        turns = []
        for msg in pair["body"]["messages"]:
            role, content = msg.get("role", "user"), msg.get("content")
            parts = []
            if isinstance(content, str):
                parts.append(("text", content))
            else:
                for part in content:
                    if part["type"] == "text":
                        parts.append(("text", part["text"]))
                        continue
                    ref = part["image_url"]["ref"]
                    if ref == "galaxy":
                        img = data.augment(self.train.image(self.train_index[pair["id"]]), self.augment, rng)
                    elif ref.startswith(POOL_REF):
                        img = self.pool.image(self.pool_index[ref[len(POOL_REF):]])
                    else:
                        raise ValueError(f"unknown image reference {ref!r}")
                    parts.append(("image", img))
            turns.append((role, parts))
        return wire.ChatRequest(turns=turns), pair["target"]


class SameImageCount(torch.utils.data.Sampler):
    """Shuffled batches of requests that have the same number of images."""

    def __init__(self, counts: list[int], batch_size: int, seed: int):
        self.counts, self.batch_size, self.seed, self.epoch = counts, batch_size, seed, 0

    def _batches(self):
        rng = random.Random(self.seed * 1000 + self.epoch)
        buckets: dict[int, list[int]] = {}
        for i, c in enumerate(self.counts):
            buckets.setdefault(c, []).append(i)
        out = []
        for idx in buckets.values():
            rng.shuffle(idx)
            out += [idx[k:k + self.batch_size] for k in range(0, len(idx) - self.batch_size + 1, self.batch_size)]
        rng.shuffle(out)
        return out

    def __iter__(self):
        batches = self._batches()
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        return len(self._batches())


class Collate:
    def __init__(self, processor, cfg: dict):
        from .serve import render_conversation

        self.processor, self.cfg, self.render = processor, cfg, render_conversation
        self.suffix = models.reply_suffix(processor)

    def prefix(self, req) -> str:
        return models.prompt_text(self.processor, req.prompt) if req.plain else self.render(self.processor, req.turns)

    def encode(self, images, texts):
        p = self.processor
        p.tokenizer.padding_side = "right"
        kw = dict(text=texts, padding=True, return_tensors="pt", **(self.cfg["processor_kwargs"] or {}))
        try:
            return p(images=images, **kw)
        except Exception:
            if all(len(im) == 1 for im in images):
                return p(images=[im[0] for im in images], **kw)
            raise

    def __call__(self, batch):
        reqs, targets = zip(*batch)
        images = [[models.resize(im, self.cfg["image_size"]) for im in r.images] for r in reqs]
        prefixes = [self.prefix(r) for r in reqs]
        full = self.encode(images, [pre + t + self.suffix for pre, t in zip(prefixes, targets)])
        head = self.encode(images, prefixes)
        ids, plen = full["input_ids"], head["attention_mask"].sum(1)
        labels = ids.clone()
        for b in range(ids.shape[0]):
            n = int(plen[b])
            same = (ids[b, :n] == head["input_ids"][b, :n]).long().cumprod(0).sum()
            cut = int(same)
            if cut < n - 2:
                raise RuntimeError(f"the request's tokens differ with and without the reply ({cut} of {n} match)")
            labels[b, :cut] = -100
        labels[full["attention_mask"] == 0] = -100
        out = dict(full)
        out["labels"] = labels
        return out


def run(cfg: dict, pairs_path: Path, out_dir: Path, *, train_seconds: float | None, max_steps: int | None,
        readings: int = 0, workers: int = 6) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data.start_read_log(out_dir / "ids_read")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    pairs = [json.loads(line) for line in pairs_path.read_text().splitlines() if line.strip()]
    if not pairs:
        raise RuntimeError("no training pairs")
    torch.manual_seed(cfg["seed"])
    spec = models.MODELS[cfg["model"]]
    t_load = time.time()
    model, processor = models.load(spec)
    load_seconds = time.time() - t_load
    model = models.add_lora(model, rank=cfg["lora_rank"], layers=cfg["lora_layers"], train_vision=cfg["train_vision"])
    if cfg["grad_checkpoint"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": cfg["lr"]}], weight_decay=cfg["weight_decay"])
    ds = Requests(pairs, cfg["augment"], cfg["seed"])
    loader = torch.utils.data.DataLoader(ds, batch_sampler=SameImageCount(ds.n_images, cfg["batch_size"], cfg["seed"]),
                                         num_workers=workers, collate_fn=Collate(processor, cfg),
                                         persistent_workers=False, prefetch_factor=4 if workers else None)
    if len(loader.batch_sampler) == 0:
        raise RuntimeError(f"fewer recorded requests of one image count than the batch size ({cfg['batch_size']})")
    times = [train_seconds * k / readings for k in range(1, readings + 1)] if readings and train_seconds else []

    def lr_scale(step: int, elapsed: float) -> float:
        warm = min(1.0, (step + 1) / max(1, cfg["warmup_steps"]))
        frac = elapsed / train_seconds if train_seconds else step / max(1, max_steps)
        return warm * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))

    def save_reading(k: int, elapsed: float, step: int):
        folder = out_dir / f"reading_{k:02d}"
        model.save_pretrained(folder / "adapter")
        shutil.copyfile(out_dir / "config.yaml", folder / "config.yaml")
        made.append({"reading": k, "seconds": round(elapsed, 1), "steps": step, "images_seen": images_seen})
        (folder / "reading.json").write_text(json.dumps(made[-1]))

    torch.cuda.reset_peak_memory_stats()
    model.train()
    step, images_seen, losses, made = 0, 0, [], []
    log = open(out_dir / "train_log.jsonl", "w")
    t0 = time.time()
    done = False
    while not done:
        for inputs in loader:
            elapsed = time.time() - t0
            while times and elapsed >= times[0] and len(made) < readings - 1:   # the last reading is taken at the end
                save_reading(len(made) + 1, elapsed, step)
                times.pop(0)
            if (train_seconds and elapsed >= train_seconds) or (max_steps and step >= max_steps):
                done = True
                break
            scale = lr_scale(step, elapsed)
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * scale
            inputs = {k: v.to(model.device, non_blocking=True) for k, v in inputs.items()}
            labels = inputs.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = models.reply_loss(model, inputs, labels)
            (loss / cfg["grad_accum"]).backward()
            if (step + 1) % cfg["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step += 1
            images_seen += int(labels.shape[0])
            losses.append(float(loss))
            if step % 10 == 0:
                log.write(json.dumps({"step": step, "elapsed": round(time.time() - t0, 1),
                                      "loss": round(float(np.mean(losses[-10:])), 5)}) + "\n")
                log.flush()
    train_elapsed = time.time() - t0
    log.close()
    if readings:
        save_reading(readings, train_elapsed, step)
    model.save_pretrained(out_dir / "adapter")
    record = {
        "config": cfg, "model_repo": spec.repo, "model_revision": spec.revision, "four_bit": spec.four_bit,
        "pairs": len(pairs), "galaxies": len({p["id"] for p in pairs}), "steps": step, "requests_seen": images_seen,
        "train_seconds": round(train_elapsed, 1), "load_seconds": round(load_seconds, 1),
        "first_loss": round(float(np.mean(losses[:5])), 5) if losses else None,
        "last_loss": round(float(np.mean(losses[-5:])), 5) if losses else None,
        "peak_gpu_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "readings": made, "ids_read": data.reads_summary(out_dir / "ids_read"),
        "environment": environment(), "splits": data.splits_fingerprint(),
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=1))
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--config", required=True, help="the whole training config (vlm/config.py), route text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-seconds", type=float)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--readings", type=int, default=0, help="adapter copies at evenly spaced times (the 2-hour run)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if not (a.train_seconds or a.max_steps):
        ap.error("give --train-seconds or --max-steps")
    cfg = load_config(a.config)
    if cfg["route"] != "text":
        ap.error("variant B trains the text route only")
    rec = run(cfg, Path(a.pairs), Path(a.out), train_seconds=a.train_seconds, max_steps=a.max_steps,
              readings=a.readings, workers=a.workers)
    print(json.dumps({k: rec[k] for k in ("steps", "pairs", "train_seconds", "last_loss", "peak_gpu_gb_reserved")}))


if __name__ == "__main__":
    main()
