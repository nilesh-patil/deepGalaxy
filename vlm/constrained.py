"""Force the reply onto its fixed layout and read the 30 numbers in it.

    python -m vlm.constrained --model lfm3-vl-2b --prompt-file results/jobs/J/prompts/d.txt --split test --out OUT
    python -m vlm.constrained --model lfm3-vl-2b --run runs/J/f/round_03 --split val --out OUT

The reply has the ten lines of ``prompts.format_target``. Only its 30 numbers are free, and each is one of the 101
tokens for 0 to 100. A pass gives three readings (rules in results/protocol_lfm3.md):

* ``grid``  the most probable number, which stays in the context of the next one
* ``expected``  the mean of the 101 numbers under their renormalised probabilities
* ``expected_normalised``  ``expected`` with each question's values divided by their sum

The first batch is checked against one uncached pass over the whole reply. If the two disagree, the rest runs without
the cache, which is slower.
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
from .data import N_ANSWERS, QUESTION_SLICES
from .envinfo import environment
from .score import score, scorer_fingerprint

NUMBERS = 101          # the whole numbers 0 to 100
CACHE_TOLERANCE = 0.002  # largest allowed probability difference in float32 (main raises it for bfloat16)


def grid(processor, prompt: str, style: str):
    """Returns ``(template, places, table)``: the reply's token ids with every number at 0, the 30 positions of the
    numbers, and ``table[k][n]``, the token of number ``n`` at place ``k``. Stops if a number is not one token or
    changes the tokens around it."""
    tok = processor.tokenizer
    base = models.prompt_text(processor, prompt)
    head = tok(base, add_special_tokens=False)["input_ids"]

    def reply(n: int) -> list[int]:
        text = prompts.format_target(np.full(N_ANSWERS, n / 100.0), style)
        ids = tok(base + text, add_special_tokens=False)["input_ids"]
        if ids[:len(head)] != head:
            raise SystemExit("the reply changes how the end of the prompt is tokenised")
        return ids[len(head):]

    fills = [reply(n) for n in range(NUMBERS)]
    if len({len(f) for f in fills}) != 1:
        raise SystemExit("a number is not one token at its place: replies of different fills differ in length")
    a = np.array(fills)                                    # (101, reply length)
    places = [int(p) for p in np.flatnonzero((a != a[0]).any(0))]
    if len(places) != N_ANSWERS:
        raise SystemExit(f"{len(places)} places change with the numbers, not {N_ANSWERS}: "
                         "a token outside the numbers depends on them, or a number is not one token")
    table = a[:, places].T                                 # (30, 101)
    for k in range(N_ANSWERS):
        if len(set(table[k].tolist())) != NUMBERS:
            raise SystemExit(f"two numbers share a token at place {k}")
        for n in (0, 7, 57, 100):
            if tok.decode([int(table[k][n])]).strip() != str(n):
                raise SystemExit(f"the token at place {k} for {n} reads {tok.decode([int(table[k][n])])!r}")
    # random numbers must not change the fixed tokens
    rng = np.random.default_rng(0)
    for _ in range(20):
        mixed = rng.integers(0, NUMBERS, N_ANSWERS)
        text = prompts.format_target(mixed / 100.0, style)
        want = a[0].copy()
        want[places] = table[np.arange(N_ANSWERS), mixed]
        if tok(base + text, add_special_tokens=False)["input_ids"][len(head):] != want.tolist():
            raise SystemExit("a mixed fill does not tokenise to the grid: the fixed tokens depend on the numbers")
    return a[0].copy(), places, table


def _probabilities(hidden: torch.Tensor, head, allowed: torch.Tensor) -> torch.Tensor:
    """Probabilities of the allowed tokens from hidden states (B, H), using only their rows of the projection."""
    w = head.weight[allowed]                               # (B, 101, H) or (101, H)
    h = hidden.to(w.dtype)
    logits = torch.einsum("bh,bnh->bn", h, w) if w.dim() == 3 else h @ w.T
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias[allowed]
    return torch.softmax(logits.float(), -1)


def _precision(model):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=next(model.parameters()).dtype != torch.float32)


def _backbone(model):
    """The network under the vocabulary projection, and the projection."""
    inner = models._unwrap(model)
    backbone = getattr(inner, "model", None)
    head = inner.get_output_embeddings()
    if backbone is None or backbone is inner or head is None:
        raise SystemExit("this model gives no access to its hidden states without the vocabulary projection")
    return backbone, head


@torch.inference_mode()
def read_batch(model, enc, template, places, table, cache: bool = True):
    """Returns the chosen and the expected number at each place, both (B, 30), and the probabilities of the 101
    numbers, (B, 30, 101). Without the cache every number costs a whole pass."""
    backbone, head = _backbone(model)
    dev = enc["input_ids"].device
    b = enc["input_ids"].shape[0]
    tmpl = torch.as_tensor(template, device=dev)
    tab = torch.as_tensor(table, device=dev)
    values = torch.arange(NUMBERS, device=dev, dtype=torch.float32)
    chosen = torch.zeros((b, N_ANSWERS), dtype=torch.long, device=dev)
    probs = torch.zeros((b, N_ANSWERS, NUMBERS), dtype=torch.float32, device=dev)
    rest = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    ids, mask = enc["input_ids"], enc["attention_mask"]
    with _precision(model):
        out = backbone(input_ids=ids, attention_mask=mask, use_cache=cache, **rest)
        past = out.past_key_values if cache else None
        last = out.last_hidden_state[:, -1]
        place_of = {p: k for k, p in enumerate(places)}
        for t in range(len(template)):
            if t in place_of:                              # read the number, then put the chosen one in place
                k = place_of[t]
                probs[:, k] = _probabilities(last, head, tab[k])
                chosen[:, k] = probs[:, k].argmax(-1)
                new = tab[k][chosen[:, k]].unsqueeze(1)
            else:
                new = tmpl[t].expand(b).unsqueeze(1)
            if t == len(template) - 1:
                break
            mask = torch.cat([mask, torch.ones_like(new)], 1)
            if cache:
                out = backbone(input_ids=new, attention_mask=mask, past_key_values=past, use_cache=True)
                past = out.past_key_values
                last = out.last_hidden_state[:, -1]
            else:
                ids = torch.cat([ids, new], 1)
                if t + 1 in place_of:                      # only a number's context needs one
                    last = backbone(input_ids=ids, attention_mask=mask, use_cache=False, **rest).last_hidden_state[:, -1]
    return chosen, (probs * values).sum(-1), probs


@torch.inference_mode()
def read_uncached_once(model, enc, template, places, table, chosen):
    """The same probabilities from one pass over the whole reply."""
    backbone, head = _backbone(model)
    dev = enc["input_ids"].device
    b = enc["input_ids"].shape[0]
    tab = torch.as_tensor(table, device=dev)
    reply = torch.as_tensor(template, device=dev).unsqueeze(0).expand(b, -1).clone()
    for k, place in enumerate(places):
        reply[:, place] = tab[k][chosen[:, k]]
    ids = torch.cat([enc["input_ids"], reply], 1)
    mask = torch.cat([enc["attention_mask"], torch.ones_like(reply)], 1)
    rest = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    with _precision(model):
        hidden = backbone(input_ids=ids, attention_mask=mask, use_cache=False, **rest).last_hidden_state
    n0 = enc["input_ids"].shape[1]
    return torch.stack([_probabilities(hidden[:, n0 + place - 1], head, tab[k]) for k, place in enumerate(places)], 1)


@torch.inference_mode()
def projection_check(model, enc, template, places, table) -> dict:
    """Compare one galaxy's first number with the model's own forward pass and full vocabulary projection."""
    dev = enc["input_ids"].device
    _, _, probs = read_batch(model, enc, template, places, table)
    lead = torch.as_tensor(template[:places[0]], device=dev).unsqueeze(0)
    one = dict(enc)
    one["input_ids"] = torch.cat([enc["input_ids"], lead], 1)
    one["attention_mask"] = torch.cat([enc["attention_mask"], torch.ones_like(lead)], 1)
    with _precision(model):
        logits = model(**one, use_cache=False).logits[0, -1].float()
    ref = torch.softmax(logits[torch.as_tensor(table[0], device=dev)], -1)
    diff = float((ref - probs[0, 0]).abs().max())
    if diff > CACHE_TOLERANCE:
        raise SystemExit(f"the hidden-state projection differs from the model's own output by {diff:.4f}")
    return {"largest_probability_difference": diff, "tolerance": CACHE_TOLERANCE}


def normalise(pred: np.ndarray) -> np.ndarray:
    out = pred.copy()
    for sl in QUESTION_SLICES.values():
        s = out[:, sl].sum(1, keepdims=True)
        out[:, sl] = np.where(s > 0, out[:, sl] / np.where(s > 0, s, 1), 1.0 / (sl.stop - sl.start))
    return out


def run(model, processor, split, prompt, style, batch_size, kw, upto=None, log_every=10, first=0):
    """Read galaxies ``first`` to ``upto``. Returns the three readings, one row per galaxy, and facts about the pass."""
    template, places, table = grid(processor, prompt, style)
    n = len(split) if upto is None else min(upto, len(split))
    chosen = np.zeros((n - first, N_ANSWERS), dtype=np.int64)
    expected = np.zeros((n - first, N_ANSWERS), dtype=np.float64)
    top = np.zeros((n - first, N_ANSWERS), dtype=np.float32)   # probability of the chosen number
    facts = {"reply_tokens": int(len(template)), "cache": True, "cache_check": None}
    start, lo, batches = time.time(), first, 0
    while lo < n:
        idx = range(lo, min(lo + batch_size, n))
        enc = models.encode(processor, [split.image(i) for i in idx], prompt, padding_side="left", **kw).to(model.device)
        c, e, p = read_batch(model, enc, template, places, table, cache=facts["cache"])
        if facts["cache_check"] is None:                   # the first batch is checked
            ref = read_uncached_once(model, enc, template, places, table, c)
            diff = float((p - ref).abs().max())
            same = bool((ref.argmax(-1) == c).all())
            facts["cache_check"] = {"galaxies": len(idx), "largest_probability_difference": diff,
                                    "same_numbers_chosen": same, "tolerance": CACHE_TOLERANCE}
            if diff > CACHE_TOLERANCE or not same:
                print(f"  the cached pass differs from the uncached one ({diff:.4f}): going on without a cache", flush=True)
                facts["cache"] = False
                c, e, p = read_batch(model, enc, template, places, table, cache=False)
                ref2 = read_uncached_once(model, enc, template, places, table, c)
                facts["cache_check"]["uncached_steps_against_one_pass"] = float((p - ref2).abs().max())
        if "projection_check" not in facts:                # first number of one galaxy
            one = models.encode(processor, [split.image(idx[0])], prompt, padding_side="left", **kw).to(model.device)
            facts["projection_check"] = projection_check(model, one, template, places, table)
        chosen[lo - first:lo - first + len(idx)] = c.cpu().numpy()
        expected[lo - first:lo - first + len(idx)] = e.cpu().numpy()
        top[lo - first:lo - first + len(idx)] = p.max(-1).values.cpu().numpy()
        lo += len(idx)
        batches += 1
        if log_every and batches % log_every == 0:
            print(f"  grid {lo}/{n} {time.time() - start:.0f}s", flush=True)
    secs = time.time() - start
    facts.update(seconds=secs, images_per_second=(n - first) / secs, prompt_tokens=int(enc["input_ids"].shape[1]),
                 batch_size=batch_size, mean_probability_of_chosen_number=float(top.mean()))
    readings = {"grid": chosen / 100.0, "expected": expected / 100.0}
    readings["expected_normalised"] = normalise(readings["expected"])
    return readings, facts


SAME_IN_EVERY_PART = ("model", "model_repo", "model_revision", "run", "prompt_name", "prompt", "format", "precision",
                      "split", "n", "scorer", "splits")


def merge(folders: list[str], out: Path) -> dict:
    """Join the parts of one pass (``--start``/``--stop``) and score the whole."""
    records = [json.loads((Path(f) / "record.json").read_text()) for f in folders]
    first = records[0]
    for rec in records:
        if any(rec[k] != first[k] for k in SAME_IN_EVERY_PART):
            raise SystemExit("the parts are not of the same pass")
    split = data.GalaxySplit(first["split"])
    edges = [(r["part"]["start"], r["part"]["stop"]) for r in records]
    if edges[0][0] != 0 or edges[-1][1] != len(split) or any(a[1] != b[0] for a, b in zip(edges, edges[1:])):
        raise SystemExit(f"the parts {edges} do not cover the {len(split)} galaxies once, in order")
    rows = [json.loads(line) for f in folders for line in (Path(f) / "predictions.jsonl").read_text().splitlines()]
    if [r["id"] for r in rows] != list(split.ids):
        raise SystemExit("the parts' galaxies are not the split's, in order")
    readings = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in rows[0] if k != "id"}
    results = {k: score(v, split.targets, split.votes) for k, v in readings.items()}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    seconds = sum(r["pass"]["seconds"] for r in records)
    facts = {**first["pass"], "seconds": seconds, "images_per_second": len(split) / seconds,
             "cache": all(r["pass"]["cache"] for r in records),
             "mean_probability_of_chosen_number": float(sum(
                 r["pass"]["mean_probability_of_chosen_number"] * (b - a) for r, (a, b) in zip(records, edges)) / len(split)),
             "parts": [{"start": a, "stop": b, **{k: r["pass"][k] for k in ("seconds", "cache", "cache_check",
                                                                           "projection_check", "batch_size")}}
                       for r, (a, b) in zip(records, edges)]}
    record = {**{k: first[k] for k in SAME_IN_EVERY_PART},
              "load_seconds": round(sum(r["load_seconds"] for r in records), 1),
              "peak_gpu_gb_reserved": max(r["peak_gpu_gb_reserved"] for r in records),
              "pass": facts, "repeat_of_first": first["repeat_of_first"], "result": results,
              "scored_from": "the parts' stored values (six decimals), joined in order",
              "ids_read": {"by_part": [r["ids_read"] for r in records]}, "environment": first["environment"]}
    (out / "record.json").write_text(json.dumps(record, indent=1))
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", nargs="+", help="folders of the parts of one pass, in order: joined and scored, no model")
    ap.add_argument("--model")
    ap.add_argument("--run", help="folder of a text-route training run (config.yaml, adapter/)")
    ap.add_argument("--prompt", default=None, help="a key of prompts.PROMPTS (default: the run's prompt, else seed)")
    ap.add_argument("--prompt-file", help="file with the literal prompt text")
    ap.add_argument("--format", choices=["named", "compact"], help="the grid (default: the run's answer format, else named)")
    ap.add_argument("--precision", choices=["float32", "bfloat16"], default="float32",
                    help="float32: the weights and the pass in single precision; bfloat16: as the free-text passes")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--repeat-first", type=int, default=300, help="galaxies read a second time at the end (0: none)")
    ap.add_argument("--start", type=int, default=0, help="a part of a pass: the position of the first galaxy read")
    ap.add_argument("--stop", type=int, help="a part of a pass: the position after the last galaxy read")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    if a.merge:
        record = merge(a.merge, out)
        print(json.dumps({"model": record["model"], "split": record["split"], "n": record["n"], "parts": len(a.merge),
                          **{f"rmse_{k}": r["rmse"] for k, r in record["result"].items()}}))
        return
    out.mkdir(parents=True, exist_ok=True)
    spec = models.MODELS[a.model]
    cfg = None
    if a.run:
        cfg = load_config(str(Path(a.run) / "config.yaml"))
        if cfg["model"] != a.model or cfg["route"] != "text":
            raise SystemExit("the run is not a text-route run of this model")
    t0 = time.time()
    model, processor = models.load(spec)
    if a.run:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(a.run) / "adapter"))
    if a.precision == "float32":   # about 100 times less rounding noise in the probabilities than bfloat16
        model.float()
    model.eval()
    load_seconds = time.time() - t0
    if a.prompt_file:
        prompt, prompt_name = Path(a.prompt_file).read_text(), "file"
    else:
        prompt_name = a.prompt or (cfg["prompt"] if cfg else "seed")
        prompt = prompts.PROMPTS.get(prompt_name, prompt_name)
    style = a.format or (cfg["answer_format"] if cfg else "named")
    kw = dict(image_size=cfg["image_size"], processor_kwargs=cfg["processor_kwargs"]) if cfg else {}
    data.start_read_log(out / "ids_read")
    split = data.GalaxySplit(a.split, n=a.n)
    global CACHE_TOLERANCE
    if a.precision == "bfloat16":
        CACHE_TOLERANCE = 0.1
    models.check_cached_decoding(model, processor, [split.image(i) for i in range(min(2, len(split)))], prompt, **kw)
    torch.cuda.reset_peak_memory_stats()
    batch_size = a.batch_size or models.eval_batch_size(spec)
    stop = len(split) if a.stop is None else min(a.stop, len(split))
    part = {"start": a.start, "stop": stop} if (a.start, stop) != (0, len(split)) else None
    readings, facts = run(model, processor, split, prompt, style, batch_size, kw, upto=stop, first=a.start)
    repeat = None
    if a.repeat_first and a.start == 0:
        again, _ = run(model, processor, split, prompt, style, batch_size, kw, upto=min(a.repeat_first, stop), log_every=0)
        m = len(again["grid"])
        repeat = {"galaxies": m, **{f"largest_difference_{k}": float(np.abs(again[k] - readings[k][:m]).max()) for k in again}}
    results = None if part else {k: score(v, split.targets, split.votes) for k, v in readings.items()}
    with open(out / "predictions.jsonl", "w") as fh:
        for i, gid in enumerate(split.ids[a.start:stop]):
            fh.write(json.dumps({"id": gid, **{k: [round(float(x), 6) for x in v[i]] for k, v in readings.items()}}) + "\n")
    record = {
        "model": a.model, "model_repo": spec.repo, "model_revision": spec.revision, "run": a.run,
        "prompt_name": prompt_name, "prompt": prompt, "format": style, "precision": a.precision, "split": a.split, "n": len(split),
        "load_seconds": round(load_seconds, 1), "peak_gpu_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "pass": facts, "repeat_of_first": repeat, "result": results, **({"part": part} if part else {}),
        "ids_read": data.reads_summary(out / "ids_read"), "scorer": scorer_fingerprint(),
        "splits": data.splits_fingerprint(), "environment": environment(),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({"model": a.model, "split": a.split, "n": len(split), "cache": facts["cache"],
                      "images_per_second": round(facts["images_per_second"], 2), **({"part": part} if part else {}),
                      **{f"rmse_{k}": r["rmse"] for k, r in (results or {}).items()}}))


if __name__ == "__main__":
    main()
