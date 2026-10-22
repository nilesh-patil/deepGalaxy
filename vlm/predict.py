"""Predict vote fractions (N, 30) with a base or fine-tuned model, as text or through the head."""

from __future__ import annotations

import time

import numpy as np
import torch

from .data import N_ANSWERS
from .models import encode, hidden_states, strip_reply
from .prompts import parse_answer


@torch.inference_mode()
def predict_text(model, processor, split, prompt: str, *, batch_size: int = 16, max_new_tokens: int = 256,
                 image_size=None, processor_kwargs=None, log_every: int = 0):
    """Greedy generation + parsing. Returns ``(pred, replies, stats)``."""
    model.eval()
    tok = processor.tokenizer
    pred = np.full((len(split), N_ANSWERS), np.nan)
    replies: list[str] = []
    new_tokens = 0
    start = time.time()
    lo = 0
    while lo < len(split):
        idx = range(lo, min(lo + batch_size, len(split)))
        images = [split.image(i) for i in idx]
        try:
            enc = encode(processor, images, prompt, image_size=image_size,
                         processor_kwargs=processor_kwargs, padding_side="left").to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            enc = out = None
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            print(f"  out of memory, scoring batch size -> {batch_size}", flush=True)
            continue
        gen = out[:, enc["input_ids"].shape[1]:]
        new_tokens += int((gen != tok.pad_token_id).sum())
        for j, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            text = strip_reply(text)
            replies.append(text)
            pred[j] = parse_answer(text)
        lo += len(images)
        if log_every and (lo // batch_size) % log_every == 0:
            print(f"  predict {lo}/{len(split)} {time.time() - start:.0f}s", flush=True)
    secs = time.time() - start
    stats = {"seconds": secs, "images_per_second": len(split) / secs, "new_tokens_per_image": new_tokens / len(split),
             "prompt_tokens": int(enc["input_ids"].shape[1]), "batch_size": batch_size}
    return pred, replies, stats


@torch.inference_mode()
def predict_head(model, head, processor, split, prompt: str, *, batch_size: int = 32, image_size=None,
                 processor_kwargs=None):
    """One forward pass per image through the regression head. Returns ``(pred, stats)``."""
    model.eval()
    head.eval()
    pred = np.full((len(split), N_ANSWERS), np.nan)
    start = time.time()
    lo = 0
    while lo < len(split):
        idx = range(lo, min(lo + batch_size, len(split)))
        images = [split.image(i) for i in idx]
        try:
            enc = encode(processor, images, prompt, image_size=image_size,
                         processor_kwargs=processor_kwargs).to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = hidden_states(model, enc)
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            enc = h = None
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            continue
        pred[list(idx)] = head(h, enc["attention_mask"]).float().cpu().numpy()
        lo += len(images)
    secs = time.time() - start
    return pred, {"seconds": secs, "images_per_second": len(split) / secs,
                  "prompt_tokens": int(enc["input_ids"].shape[1])}
