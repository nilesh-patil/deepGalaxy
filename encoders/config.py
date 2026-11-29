"""Config of an image-encoder run, and the task text for its config search.

An encoder job is the regression-head route of the vision-language jobs without the language model, to see how much of
their score comes from the language half. The search space is the same, prompt and text settings are refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class EncoderSpec:
    key: str
    family: str           # siglip2 | dinov3
    preset: str           # KerasHub preset name
    handle: str           # download address with version
    weights_sha256: str   # of the preset's model.weights.h5
    params: int           # of the image tower as used here (with the pooling head for SigLIP 2)
    pretrained: str       # name of the weight set in the records
    native_px: int        # square input the preset was published for
    max_px: int           # largest square input a config may ask for, this project's limit
    scale: tuple          # model input = pixel (0..255) * scale + offset, per channel
    offset: tuple
    registers: int = 0    # tokens before the patch tokens, class token not counted
    patch: int = 16
    hidden: int = 768


_IMAGENET_MEAN, _IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ENCODERS = {
    e.key: e
    for e in [
        # Image tower only. 7,087,104 of the parameters are its attention-pooling head.
        EncoderSpec("siglip2-base", "siglip2", "siglip2_base_patch16_256", "kaggle://keras/siglip/keras/siglip2_base_patch16_256/1",
                    "c9c3ad5ee510eceef5f9b4fd63e8aca216d00e06b4a39f39a96719087026770a", 92_930_304,
                    "siglip2_base_patch16_256 (KerasHub preset: SigLIP 2 base, patch 16, WebLI image-text pairs)",
                    256, 512, (1 / 127.5,) * 3, (-1.0,) * 3),
        # Rotary position embeddings, so any multiple of 16 px works.
        EncoderSpec("dinov3-base", "dinov3", "dinov3_vit_base_lvd1689m", "kaggle://keras/dinov3/keras/dinov3_vit_base_lvd1689m/1",
                    "513b3a6629337da3421de282cf9104b2d69b8b2f0eead4481da59684f0d2a434", 85_660_416,
                    "dinov3_vit_base_lvd1689m (KerasHub preset: DINOv3 ViT-B/16, LVD-1689M web images, self-supervised)",
                    224, 512, tuple(1 / (255 * s) for s in _IMAGENET_STD),
                    tuple(-m / s for m, s in zip(_IMAGENET_MEAN, _IMAGENET_STD)), registers=4),
    ]
}

# The default is mixed_float16. SigLIP 2's pooling head (attention with a single query) fails in half precision on the
# L4 ("Unsupported dot precision algorithm"). DINOv3 has no such layer. It runs in float32 to be comparable,
# without having been tried in half precision.
PRECISION = {"siglip2-base": "float32", "dinov3-base": "float32"}


def precision_for(model: str) -> str:
    return PRECISION.get(model, "mixed_float16")


MIN_PX = 128
ORDER = ("model", "route", "image_size", "pool", "encoder", "lora_rank", "lora_layers", "lr", "head_lr", "head_width",
         "batch_size", "grad_accum", "augment", "warmup_steps", "weight_decay", "seed")
DEFAULTS = {
    "route": "head",          # the only one, an encoder cannot write text
    "pool": "own",            # the checkpoint's own pooled vector, not searched
    "encoder": "lora",        # frozen: head only | lora: adapters | full: every weight
    "lora_rank": 16,
    "lora_layers": "all",     # attn | all
    "lr": 2.0e-4,
    "head_lr": 1.0e-3,
    "head_width": 512,
    "batch_size": 64,
    "grad_accum": 1,
    "augment": "flip_rot90",  # none | flip | flip_rot90 | flip_rot
    "warmup_steps": 20,
    "weight_decay": 0.0,
    "seed": 0,
}
CHOICES = {
    "pool": ("own",),
    "encoder": ("frozen", "lora", "full"),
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
}
# settings of the vision-language jobs that make no sense here
NOT_HERE = ("prompt", "answer_format", "max_new_tokens", "processor_kwargs", "train_vision", "grad_checkpoint")

# The batch size is a guess for a 22 GB card, it was not measured.
SEEDS = {
    "siglip2-base": {"image_size": 256, "batch_size": 64},
    "dinov3-base": {"image_size": 224, "batch_size": 64},
}


def validate(cfg: dict) -> dict:
    model = cfg.get("model")
    if not isinstance(model, str) or model not in ENCODERS:
        raise ValueError(f"model must be one of {sorted(ENCODERS)}, got {model!r}")
    spec = ENCODERS[model]
    what = f"{model} is an image encoder without a language model"
    if cfg.get("route", "head") != "head":
        raise ValueError(f"{what}: it cannot write text, so there is no text route; route must be head")
    refused = sorted(set(cfg) & set(NOT_HERE))
    if refused:
        raise ValueError(f"{what}: {refused} do not apply to it (no prompt, no text reply, no processor options; what is "
                         "trained of the encoder is set by `encoder`); leave them out")
    unknown = set(cfg) - set(ORDER)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    base = dict(DEFAULTS, model=model, image_size=spec.native_px)
    out = {k: cfg.get(k, base[k]) for k in ORDER}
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
        if isinstance(DEFAULTS[key], int) and not isinstance(out[key], int):
            raise ValueError(f"{key} must be a whole number, got {out[key]!r}")
    px = out["image_size"]
    if not isinstance(px, int) or isinstance(px, bool) or not MIN_PX <= px <= spec.max_px or px % spec.patch:
        raise ValueError(f"image_size must be a multiple of {spec.patch} in [{MIN_PX}, {spec.max_px}] for {model}, got {px!r}")
    if not isinstance(out["seed"], int) or isinstance(out["seed"], bool):
        raise ValueError("seed must be an integer")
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


def probe_config(model: str) -> dict:
    """The starting config with a frozen encoder (stage ``linear_probe``). The head is still the MLP of ``model.py``."""
    return validate(dict(SEEDS.get(model, {}), model=model, encoder="frozen"))


# task text for the config search
OBJECTIVE = (
    "Find the training config that gives the lowest validation RMSE on Galaxy Zoo 2 vote fractions "
    "for one fixed image encoder with a regression head (no language model). The reported score is "
    "1 - RMSE, higher is better."
)

_BACKGROUND = """\
The parameter is a YAML config for one training run of an image encoder with a small regression
head: image -> encoder -> one pooled vector -> head (layer norm, one hidden layer with GELU, 30
outputs, softmax within each of the 10 questions), trained with mean squared error against volunteer
vote fractions (unasked questions are left out). There is no language model, no prompt and no text
reply. Each evaluation runs for a fixed wall-clock budget on one 24 GB GPU and is then scored on a
fixed validation subset. The clock is wall-clock and starts before the model is built: loading the
weights and compiling the training step (roughly a minute or two) are inside the budget, and a config
that makes each step slower sees fewer images. The galaxy images are 424 px square colour JPEGs; the
image loader (7 processes) decodes and resizes them, so very large batches of large images can also be
limited by the loader. Training is in 16-bit floats with 32-bit weights. GPU memory grows with
batch_size x (image_size/{patch})^2, and faster than that at large image sizes; the first config is
expected to leave most of the card free (the first run's feedback shows what it used), and a config
that runs out of memory is a lost run.

The encoder: {what}

Keys you may set (anything else is rejected; do not change `model`; `route` is always head):
  encoder: frozen | lora | full     frozen = only the head is trained; lora = LoRA adapters on the
                                    encoder's transformer layers; full = every encoder weight is trained
  lora_rank: 1..256                 (encoder: lora)
  lora_layers: attn | all           (encoder: lora) attention projections only, or attention + MLP
  image_size: a multiple of {patch} in {min_px}..{max_px}   square resize of the image; the encoder sees (image_size/{patch})^2 patches.
                                    {size_note}
  lr: 1e-6..1e-2          learning rate of the adapters (lora) or of the encoder weights (full)
  head_lr: 1e-6..1e-1     head_width: 16..4096
  batch_size: 1..64       grad_accum: 1..16     warmup_steps: 0..500    weight_decay: 0..0.3
  augment: none | flip | flip_rot90 | flip_rot
  seed: integer
Both learning rates follow one warm-up and a cosine decay to zero over the budget; the optimiser is
AdamW with gradient clipping at norm 1. Keys of vision-language models (prompt, answer_format,
max_new_tokens, processor_kwargs, train_vision, grad_checkpoint, route: text) do not exist here and
are rejected.

Feedback after each run reports steps taken, images seen, peak GPU memory, first and last
training loss, and validation RMSE overall and per question. An out-of-memory or invalid config
scores 0.

Reply with the complete new YAML config and nothing else inside the ``` block.
"""

_NOTES = {
    "siglip2": ("SigLIP 2 base, patch 16 (about 93 million parameters, 12 layers, width 768), pretrained on web "
                "image-text pairs and published for 256 px input",
                "its attention-pooling head",
                "Its position embeddings are learned for 256 px; for any other size they are resized."),
    "dinov3": ("DINOv3 ViT-B/16 (about 86 million parameters, 12 layers, width 768, a class token and 4 register "
               "tokens), self-supervised on web images and published for 224 px input",
               "the class token",
               "Its position embeddings are rotary, so every size is handled the same way."),
}


def background(model: str) -> str:
    spec = ENCODERS[model]
    what, own, size_note = _NOTES[spec.family]
    return _BACKGROUND.format(what=what, own=own, size_note=size_note, patch=spec.patch, min_px=MIN_PX, max_px=spec.max_px)
