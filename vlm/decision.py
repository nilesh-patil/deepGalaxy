"""The decision model LiquidAI/d1-2B (built on LFM3-VL-2B), asked the ten Galaxy Zoo 2 questions as choice questions.

    python -m vlm.decision score --split test --out OUT                       # as shipped
    python -m vlm.decision train --out RUN --train-seconds 1200 --lr 1e-4     # adapted to the vote shares
    python -m vlm.decision score --run RUN --split test --out OUT             # the adapted model

One call per galaxy gives a probability per option, without generated text. Three readings are written
(``results/protocol_lfm3.md``):

* ``api``         the model's own call, with its shipped calibration temperature
* ``raw``         softmax over the option scores of a question, no temperature
* ``tempered``    the same scores with the shipped temperature, which should equal ``api``

Training minimises the cross-entropy between vote shares and ``raw`` probabilities.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import data, models
from .data import N_ANSWERS, QUESTION_SLICES, QUESTIONS
from .envinfo import environment
from .score import score, scorer_fingerprint

REPO_ID = "LiquidAI/d1-2B"
REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"
TEXT = {   # after the Galaxy Zoo 2 decision tree
    "smooth-or-featured": "Is the galaxy simply smooth and rounded, with no sign of a disk?",
    "disk-edge-on": "Could this be a disk viewed edge-on?",
    "has-spiral-arms": "Is there any sign of a spiral arm pattern?",
    "bar": "Is there a sign of a bar feature through the centre of the galaxy?",
    "bulge-size": "How prominent is the central bulge, compared with the rest of the galaxy?",
    "something-odd": "Is there anything odd?",
    "how-rounded": "How rounded is it?",
    "bulge-shape": "Does the galaxy have a bulge at its centre? If so, what shape?",
    "spiral-winding": "How tightly wound do the spiral arms appear?",
    "spiral-arm-count": "How many spiral arms are there?",
}
SPECS = {q: {"type": "choice", "instructions": TEXT[q], "criteria": {a: a.replace("-", " ") for a in answers}}
         for q, answers in QUESTIONS.items()}
DEFAULTS = dict(lr=1.0e-4, train_vision=False, batch_size=8, seed=0, lora_rank=16, lora_layers="all",
                augment="flip_rot90", warmup_steps=20, weight_decay=0.0)


def load(precision: str = "bfloat16"):
    from transformers import AutoModel

    dtype = torch.float32 if precision == "float32" else torch.bfloat16
    model = AutoModel.from_pretrained(REPO_ID, revision=REVISION, trust_remote_code=True, dtype=dtype).to("cuda")
    engine = model.engine
    prompt = importlib.import_module(type(engine).__module__.rsplit(".", 1)[0] + ".prompt")
    return model, engine, prompt


def lora_names(model, cfg: dict) -> list[str]:
    return models.lora_targets(model, cfg["lora_layers"], cfg["train_vision"])


def add_adapters(model, cfg: dict) -> int:
    """Insert LoRA layers in place, so that the model's own call keeps working. Returns the trainable parameters."""
    from peft import LoraConfig, inject_adapter_in_model

    inject_adapter_in_model(LoraConfig(r=cfg["lora_rank"], lora_alpha=2 * cfg["lora_rank"], lora_dropout=0.05,
                                       target_modules=lora_names(model, cfg), bias="none"), model)
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name
        n += p.numel() if p.requires_grad else 0
    return n


def adapter_state(model) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def option_scores(engine, prompt, images) -> torch.Tensor:
    """(B, 30) option scores at the answer slots, differentiable. An option with several token forms gets the best one,
    as in the model's own readout."""
    qs = [engine.ask(s) for s in SPECS.values()]
    requests = [(None, qs, [im]) for im in images]
    runner = importlib.import_module(type(engine).__module__)
    requests = [(state, q, runner.media_list(media)) for state, q, media in requests]
    seqs = engine._sequences(requests)
    found: dict[tuple[int, int], torch.Tensor] = {}
    for batch in engine._batches(seqs):
        slots = []
        for r, b in enumerate(batch):
            i, first = seqs[b][:2]
            for k, ends in enumerate(seqs[b][5]):
                key = (i, first + k)
                slots.extend((r, key, q, end) for q, end in zip(prompt.question_slots(qs[key[1]], engine.tokenizer), ends))
        logz, _ = engine._slot_logits(seqs, batch, slots, None)
        for j, (_, key, q, _) in enumerate(slots):
            _, forms, tokens = prompt.readout_table(engine.tokenizer, q)
            row = logz[j][torch.as_tensor(tokens, device=logz.device)]
            found[key] = row[torch.as_tensor(forms, device=logz.device)].max(-1).values.float()
    rows = [torch.cat([found[(i, k)] for k in range(len(qs))]) for i in range(len(images))]
    out = torch.stack(rows)
    if out.shape[1] != N_ANSWERS:
        raise RuntimeError(f"{out.shape[1]} option scores a galaxy, not {N_ANSWERS}")
    return out


def temperatures(engine) -> np.ndarray:
    """Shipped calibration temperature of the question behind each of the 30 answers, 1 where there is none."""
    t = np.ones(N_ANSWERS)
    if engine.calibration is not None:
        for (name, spec), sl in zip(SPECS.items(), QUESTION_SLICES.values()):
            t[sl] = float(engine.calibration.temperature(engine.ask(spec)))
    return t


def shares(scores: torch.Tensor, temperature: np.ndarray | None = None) -> np.ndarray:
    s = scores.detach().float().cpu().numpy().astype(np.float64)
    if temperature is not None:
        s = s / temperature[None, :]
    out = np.zeros_like(s)
    for sl in QUESTION_SLICES.values():
        e = np.exp(s[:, sl] - s[:, sl].max(1, keepdims=True))
        out[:, sl] = e / e.sum(1, keepdims=True)
    return out


def share_loss(scores: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between vote shares and option probabilities, averaged over the questions with votes."""
    total, n = scores.new_zeros(()), 0
    for sl in QUESTION_SLICES.values():
        t = y[:, sl]
        have = torch.isfinite(t).all(1) & (torch.nan_to_num(t).sum(1) > 0)
        if have.any():
            logp = torch.log_softmax(scores[have][:, sl], -1)
            total = total - (t[have] * logp).sum()
            n += int(have.sum())
    return total / max(1, n)


def api_shares(model, images) -> np.ndarray:
    out = np.full((len(images), N_ANSWERS), np.nan)
    for i, r in enumerate(model.system_one_batch([(None, SPECS, [im]) for im in images])):
        for q, sl in QUESTION_SLICES.items():
            p = r["answers"][q]["probabilities"]
            out[i, sl] = [p[a] for a in QUESTIONS[q]]
    return out


@torch.inference_mode()
def predict(model, engine, prompt, split, batch_size: int, upto: int | None = None, api: bool = True, log_every: int = 20):
    n = len(split) if upto is None else min(upto, len(split))
    temp = temperatures(engine)
    readings = {k: np.zeros((n, N_ANSWERS)) for k in (("api",) if api else ()) + ("raw", "tempered")}
    start, lo, batches = time.time(), 0, 0
    while lo < n:
        images = [split.image(i) for i in range(lo, min(lo + batch_size, n))]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=next(model.parameters()).dtype != torch.float32):
            s = option_scores(engine, prompt, images)
            if api:
                readings["api"][lo:lo + len(images)] = api_shares(model, images)
        readings["raw"][lo:lo + len(images)] = shares(s)
        readings["tempered"][lo:lo + len(images)] = shares(s, temp)
        lo += len(images)
        batches += 1
        if log_every and batches % log_every == 0:
            print(f"  decision {lo}/{n} {time.time() - start:.0f}s", flush=True)
    secs = time.time() - start
    facts = {"seconds": secs, "images_per_second": n / secs, "batch_size": batch_size,
             "temperature": sorted(set(round(float(t), 6) for t in temp))}
    if api:
        facts["largest_difference_api_tempered"] = float(np.abs(readings["api"] - readings["tempered"]).max())
    return readings, facts


def load_run(model, run: Path) -> dict:
    from safetensors.torch import load_file

    cfg = json.loads((run / "config.json").read_text())
    add_adapters(model, cfg)
    state = load_file(str(run / "adapter" / "adapter.safetensors"))
    own = {n for n, _ in model.named_parameters() if "lora_" in n}
    if set(state) != own:
        raise SystemExit("the stored adapter does not fit the model's adapter layers")
    model.load_state_dict(state, strict=False)
    return cfg


def cmd_score(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, engine, prompt = load(a.precision)
    cfg = load_run(model, Path(a.run)) if a.run else None
    if a.precision == "float32":
        model.float()
    model.eval()
    load_seconds = time.time() - t0
    data.start_read_log(out / "ids_read")
    split = data.GalaxySplit(a.split, n=a.n)
    torch.cuda.reset_peak_memory_stats()
    readings, facts = predict(model, engine, prompt, split, a.batch_size, api=not a.no_api)
    repeat = None
    if a.repeat_first:
        again, _ = predict(model, engine, prompt, split, a.batch_size, upto=a.repeat_first, api=not a.no_api, log_every=0)
        m = len(again["raw"])
        repeat = {"galaxies": m, **{f"largest_difference_{k}": float(np.abs(again[k] - readings[k][:m]).max()) for k in again}}
        for k in again:   # effect of the difference on the score
            repeat[f"rmse_first_pass_{k}"] = score(readings[k][:m], split.targets[:m], split.votes[:m])["rmse"]
            repeat[f"rmse_second_pass_{k}"] = score(again[k], split.targets[:m], split.votes[:m])["rmse"]
    results = {k: score(v, split.targets, split.votes) for k, v in readings.items()}
    with open(out / "predictions.jsonl", "w") as fh:
        for i, gid in enumerate(split.ids):
            fh.write(json.dumps({"id": gid, **{k: [round(float(x), 6) for x in v[i]] for k, v in readings.items()}}) + "\n")
    record = {"model_repo": REPO_ID, "model_revision": REVISION, "run": a.run, "config": cfg, "questions": SPECS,
              "precision": a.precision, "split": a.split, "n": len(split), "load_seconds": round(load_seconds, 1),
              "peak_gpu_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2), "pass": facts,
              "repeat_of_first": repeat, "result": results, "ids_read": data.reads_summary(out / "ids_read"),
              "scorer": scorer_fingerprint(), "splits": data.splits_fingerprint(), "environment": environment()}
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"split": a.split, "n": len(split), "images_per_second": round(facts["images_per_second"], 2),
                      **{f"rmse_{k}": r["rmse"] for k, r in results.items()}}))


def cmd_train(a):
    from safetensors.torch import save_file

    from .train_lora import TrainSet

    out = Path(a.out)
    (out / "adapter").mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULTS, lr=a.lr, train_vision=a.train_vision, batch_size=a.batch_size, seed=a.seed)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model, engine, prompt = load()
    n_trainable = add_adapters(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    data.start_read_log(out / "ids_read")
    train = data.GalaxySplit("train", seed=cfg["seed"])
    loader = torch.utils.data.DataLoader(
        TrainSet(train, cfg["augment"], cfg["seed"]), batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
        num_workers=a.workers, collate_fn=lambda b: ([x[0] for x in b], torch.from_numpy(np.stack([x[1] for x in b]))),
        persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)

    def lr_scale(step: int, elapsed: float) -> float:
        warm = min(1.0, (step + 1) / max(1, cfg["warmup_steps"]))
        frac = elapsed / a.train_seconds if a.train_seconds else step / max(1, a.max_steps)
        return warm * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))

    torch.cuda.reset_peak_memory_stats()
    model.train()
    log = open(out / "train_log.jsonl", "w")
    step, images_seen, losses, done, t0 = 0, 0, [], False, time.time()
    while not done:
        for images, y in loader:
            elapsed = time.time() - t0
            if (a.train_seconds and elapsed >= a.train_seconds) or (a.max_steps and step >= a.max_steps):
                done = True
                break
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * lr_scale(step, elapsed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = option_scores(engine, prompt, images)
            loss = share_loss(scores, y.to(scores.device))
            if not loss.requires_grad:
                raise SystemExit("the model's code gives no differentiable path to the slot probabilities")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            images_seen += len(images)
            losses.append(float(loss))
            if step % 20 == 0:
                row = {"step": step, "seconds": round(time.time() - t0, 1), "loss": float(np.mean(losses[-20:])),
                       "lr": opt.param_groups[0]["lr"], "images_seen": images_seen}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
    train_elapsed = time.time() - t0
    log.close()
    save_file(adapter_state(model), str(out / "adapter" / "adapter.safetensors"))
    model.eval()
    val = data.GalaxySplit("val", n=a.val_n)
    readings, facts = predict(model, engine, prompt, val, 16, api=False, log_every=0)
    results = {k: score(v, val.targets, val.votes) for k, v in readings.items()}
    np.save(out / "val_predictions_raw.npy", readings["raw"])
    record = {"model_repo": REPO_ID, "model_revision": REVISION, "config": cfg, "questions": SPECS,
              "trainable_parameters": n_trainable, "steps": step, "images_seen": images_seen,
              "train_seconds": round(train_elapsed, 1), "loss_first_20": float(np.mean(losses[:20])) if losses else None,
              "loss_last_20": float(np.mean(losses[-20:])) if losses else None, "grad_clip": 1.0,
              "peak_gpu_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
              "val_n": len(val), "val": results, "val_rmse": results["raw"]["rmse"], "val_pass": facts,
              "ids_read": data.reads_summary(out / "ids_read"), "scorer": scorer_fingerprint(),
              "splits": data.splits_fingerprint(), "environment": environment()}
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"steps": step, "images_seen": images_seen, "val_rmse_raw": results["raw"]["rmse"],
                      "val_rmse_tempered": results["tempered"]["rmse"]}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--run", help="folder of a training run of this module (config.json, adapter/)")
    s.add_argument("--split", default="val")
    s.add_argument("--n", type=int)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--repeat-first", type=int, default=300)
    s.add_argument("--precision", choices=["float32", "bfloat16"], default="float32",
                   help="float32: the weights and the pass in single precision; bfloat16: mixed precision, as in training")
    s.add_argument("--no-api", action="store_true", help="leave out the model's own call (it equals the tempered reading)")
    s.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--train-seconds", type=float)
    t.add_argument("--max-steps", type=int)
    t.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    t.add_argument("--train-vision", action="store_true")
    t.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--val-n", type=int, default=300)
    t.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "train" and not (a.train_seconds or a.max_steps):
        ap.error("give --train-seconds or --max-steps")
    (cmd_score if a.cmd == "score" else cmd_train)(a)


if __name__ == "__main__":
    main()
