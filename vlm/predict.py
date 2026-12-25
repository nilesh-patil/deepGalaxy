"""Predict vote fractions (N, 30) with a base or fine-tuned model, as text or through the head."""

from __future__ import annotations

import time

import numpy as np
import torch

from .data import N_ANSWERS, symmetries
from .models import check_cached_decoding, encode, hidden_states, strip_reply
from .prompts import parse_answer, reply_after_reasoning


REASONING_NEAR_TIE = 0.1   # results/protocol_lfm3.md, Revision 4


@torch.inference_mode()
def predict_text(model, processor, split, prompt: str, *, batch_size: int = 16, max_new_tokens: int = 256,
                 image_size=None, processor_kwargs=None, log_every: int = 0, reasoning: bool = False,
                 repetition_penalty: float | None = None):
    """Greedy generation and parsing. Returns ``(pred, replies, stats)``.

    ``reasoning``: the prompt leaves the model's reasoning mode on (``models.REASONING``) and the reply is the text
    after the reasoning block. If the block was not closed the reply is empty and counted in ``stats``.
    ``repetition_penalty``: None keeps the model's shipped setting (1.0 for most), 1.0 is plain greedy decoding."""
    model.eval()
    tok = processor.tokenizer
    shipped = getattr(getattr(model, "generation_config", None), "repetition_penalty", None) or 1.0
    penalty = {} if repetition_penalty is None else {"repetition_penalty": float(repetition_penalty)}
    check_cached_decoding(model, processor, [split.image(i) for i in range(min(2, len(split)))], prompt,
                          image_size=image_size, processor_kwargs=processor_kwargs,
                          near_tie=REASONING_NEAR_TIE if reasoning else 0.0)
    pred = np.full((len(split), N_ANSWERS), np.nan)
    replies: list[str] = []
    new_tokens = not_closed = 0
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
                                     pad_token_id=tok.pad_token_id, **penalty)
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
        if reasoning:
            texts = [reply_after_reasoning(tok, row) for row in gen.tolist()]
            not_closed += sum(t is None for t in texts)
            texts = [t or "" for t in texts]
        else:
            texts = [strip_reply(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]
        for j, text in zip(idx, texts):
            replies.append(text)
            pred[j] = parse_answer(text)
        lo += len(images)
        if log_every and (lo // batch_size) % log_every == 0:
            print(f"  predict {lo}/{len(split)} {time.time() - start:.0f}s", flush=True)
    secs = time.time() - start
    stats = {"seconds": secs, "images_per_second": len(split) / secs, "new_tokens_per_image": new_tokens / len(split),
             "prompt_tokens": int(enc["input_ids"].shape[1]), "batch_size": batch_size,
             "repetition_penalty": float(penalty.get("repetition_penalty", shipped))}
    if reasoning:
        stats["reasoning_not_closed"] = not_closed
    return pred, replies, stats


@torch.inference_mode()
def predict_head(model, head, processor, split, prompt: str, *, batch_size: int = 32, image_size=None,
                 processor_kwargs=None, all_symmetries: bool = False):
    """One forward pass per image through the regression head, or the mean over the 8 symmetries of the image with
    ``all_symmetries``. Returns ``(pred, stats)``."""
    model.eval()
    head.eval()
    pred = np.full((len(split), N_ANSWERS), np.nan)
    start = time.time()
    lo = 0
    while lo < len(split):
        idx = range(lo, min(lo + batch_size, len(split)))
        images = [split.image(i) for i in idx]
        views = [symmetries(image) for image in images] if all_symmetries else [[image] for image in images]
        outs = []
        try:
            for k in range(len(views[0])):
                enc = encode(processor, [v[k] for v in views], prompt, image_size=image_size,
                             processor_kwargs=processor_kwargs).to(model.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = hidden_states(model, enc)
                outs.append(head(h, enc["attention_mask"]).float().cpu().numpy())
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            enc = h = None
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            continue
        pred[list(idx)] = outs[0] if len(outs) == 1 else np.mean(np.asarray(outs, dtype=np.float64), axis=0)
        lo += len(images)
    secs = time.time() - start
    return pred, {"seconds": secs, "images_per_second": len(split) / secs,
                  "prompt_tokens": int(enc["input_ids"].shape[1]), "views_per_image": len(views[0])}
