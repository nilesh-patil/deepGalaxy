"""The fine-tuning config, one small YAML file. The config search edits it."""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULTS = {
    "model": "qwen3.5-0.8b",
    "route": "text",            # text | head
    "prompt": "seed",           # a key of prompts.PROMPTS or the prompt text itself
    "answer_format": "named",   # named | compact (text route)
    "image_size": None,         # square resize before the processor, None keeps 424 px
    "processor_kwargs": {},     # passed to the processor (image token budget, tiling)
    "lora_rank": 16,
    "lora_layers": "all",       # attn | all
    "train_vision": False,      # adapt the vision tower and connector too
    "lr": 2.0e-4,
    "head_lr": 1.0e-3,
    "head_width": 512,
    "batch_size": 8,
    "grad_accum": 1,
    "grad_checkpoint": False,   # slower steps, larger batches fit
    "augment": "flip_rot90",    # none | flip | flip_rot90 | flip_rot
    "warmup_steps": 20,
    "weight_decay": 0.0,
    "max_new_tokens": 256,
    "seed": 0,
}

CHOICES = {
    "route": ("text", "head"),
    "answer_format": ("named", "compact"),
    "lora_layers": ("attn", "all"),
    "augment": ("none", "flip", "flip_rot90", "flip_rot"),
}

RANGES = {
    "lora_rank": (1, 256),
    "lr": (1e-6, 1e-2),
    "head_lr": (1e-6, 1e-1),
    "head_width": (16, 4096),
    "batch_size": (1, 64),
    "grad_accum": (1, 16),
    "warmup_steps": (0, 500),
    "weight_decay": (0.0, 0.3),
    "max_new_tokens": (32, 512),
}


def validate(cfg: dict) -> dict:
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    out = dict(DEFAULTS)
    out.update(cfg)
    for key, allowed in CHOICES.items():
        if out[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, got {out[key]!r}")
    for key, (lo, hi) in RANGES.items():
        if isinstance(out[key], str):  # YAML reads 1e-4 as text
            try:
                out[key] = float(out[key])
            except ValueError:
                pass
        if isinstance(DEFAULTS[key], int) and isinstance(out[key], float) and out[key].is_integer():
            out[key] = int(out[key])
        if not isinstance(out[key], (int, float)) or isinstance(out[key], bool) or not lo <= out[key] <= hi:
            raise ValueError(f"{key} must be a number in [{lo}, {hi}], got {out[key]!r}")
    if out["image_size"] is not None and not (isinstance(out["image_size"], int) and 64 <= out["image_size"] <= 1024):
        raise ValueError("image_size must be null or an integer in [64, 1024]")
    if not isinstance(out["processor_kwargs"], dict):
        raise ValueError("processor_kwargs must be a mapping")
    for key in ("train_vision", "grad_checkpoint"):
        if not isinstance(out[key], bool):
            raise ValueError(f"{key} must be true or false")
    if not isinstance(out["prompt"], str) or not out["prompt"].strip():
        raise ValueError("prompt must be non-empty text")
    return out


def parse(text: str) -> dict:
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise ValueError("the config must be a YAML mapping")
    return validate(loaded)


def load_config(path: str | None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    cfg = dict(cfg or {})
    cfg.update(overrides or {})
    return validate(cfg)
