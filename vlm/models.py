"""The vision-language models with their pinned revisions, and what is needed to load, prompt and adapt them."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .data import N_ANSWERS, QUESTION_SLICES


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str
    params_b: float  # billions, from the hub's safetensors metadata
    four_bit: bool = False  # 4-bit weights, needed to train on 24 GB
    remote_code: bool = False  # model class from the hub repo at the pinned revision, not from transformers
    env: str = "vlm"  # pixi environment of its jobs, see pixi.toml


MODELS = {
    m.key: m
    for m in [
        ModelSpec("smolvlm-256m", "HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3", 0.256),
        ModelSpec("lfm2.5-vl-450m", "LiquidAI/LFM2.5-VL-450M", "fc6221ca597f3315e4f82fc2df606783267b34ba", 0.449),
        ModelSpec("smolvlm-500m", "HuggingFaceTB/SmolVLM-500M-Instruct", "753c1752602b5e739af7a7fa6947a635051897a3", 0.507),
        ModelSpec("qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", 0.873),
        ModelSpec("lfm2.5-vl-1.6b", "LiquidAI/LFM2.5-VL-1.6B", "919fde3d022e3f90a4716006f993938ee8c2eb97", 1.597),
        ModelSpec("lfm3-vl-2b", "LiquidAI/LFM3-VL-2B", "f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e", 1.918, remote_code=True, env="lfm3"),
        ModelSpec("smolvlm2-2.2b", "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "be92141c8d0ceb98596a923c308ac2bbb4a7c466", 2.247),
        ModelSpec("qwen3.5-2b", "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", 2.274),
        ModelSpec("qwen3.5-4b", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 4.660),
        ModelSpec("gemma-4-e2b", "google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", 5.123),
        ModelSpec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 9.653, four_bit=True),
    ]
}

_VISION_WORDS = ("vision", "visual", "siglip", "connector", "projector", "multi_modal", "embed_vision")
_OTHER_MODALITY_WORDS = ("audio", "speech")
_ATTN_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "qkv", "query", "key", "value")
_MLP_LEAVES = ("gate_proj", "up_proj", "down_proj", "fc1", "fc2", "w1", "w2", "w3", "linear_fc1", "linear_fc2")


def eval_batch_size(spec: ModelSpec) -> int:
    """Batch size to start scoring with, halved when out of memory."""
    return 64 if spec.params_b < 3 else 32


def load(spec: ModelSpec, four_bit: bool | None = None):
    """``(model, processor)`` on the GPU, in bf16 or 4-bit NF4 with bf16 compute."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    four_bit = spec.four_bit if four_bit is None else four_bit
    kwargs = dict(revision=spec.revision, dtype=torch.bfloat16)
    remote = {"trust_remote_code": True} if spec.remote_code else {}
    kwargs.update(remote)
    if four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(spec.repo, **kwargs)
    if not four_bit:
        model = model.to("cuda")
    processor = AutoProcessor.from_pretrained(spec.repo, revision=spec.revision, **remote)
    model.check_cached_decoding = spec.remote_code   # read by check_cached_decoding()
    tok = processor.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, processor


def _user_message(prompt: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]


REASONING = False   # set by the scorer's --reasoning


def prompt_text(processor, prompt: str) -> str:
    """The chat-formatted prompt up to where the reply starts. Reasoning is off unless ``REASONING`` is set."""
    extra = {}
    if "enable_thinking" in (getattr(processor, "chat_template", None) or ""):
        extra["enable_thinking"] = REASONING
    return processor.apply_chat_template(_user_message(prompt), tokenize=False, add_generation_prompt=True, **extra)


def reply_suffix(processor) -> str:
    """What the chat template writes after a reply, usually an end-of-turn marker."""
    mark = "@@REPLY@@"
    msgs = _user_message("x") + [{"role": "assistant", "content": [{"type": "text", "text": mark}]}]
    rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    tail = rendered.split(mark, 1)[1]
    return tail if tail.strip() else (processor.tokenizer.eos_token or "")


def resize(img, image_size: int | None):
    if not image_size or img.size == (image_size, image_size):
        return img
    from PIL import Image

    return img.resize((image_size, image_size), Image.BICUBIC)


def encode(processor, images, prompt: str, targets: list[str] | None = None, *, image_size=None,
           processor_kwargs: dict | None = None, padding_side: str = "right"):
    """Tokenise a batch. With ``targets``, the reply text and the end-of-turn marker are appended."""
    base = prompt_text(processor, prompt)
    if targets is None:
        texts = [base] * len(images)
    else:
        suffix = reply_suffix(processor)
        texts = [base + t + suffix for t in targets]
    images = [resize(im, image_size) for im in images]
    processor.tokenizer.padding_side = padding_side
    kw = dict(text=texts, padding=True, return_tensors="pt", **(processor_kwargs or {}))
    try:
        return processor(images=[[im] for im in images], **kw)
    except Exception:
        return processor(images=images, **kw)


@torch.inference_mode()
def check_cached_decoding(model, processor, images, prompt: str, *, n_tokens: int = 12, image_size=None,
                          processor_kwargs: dict | None = None, near_tie: float = 0.0) -> None:
    """Raise if greedy decoding with a cache differs from decoding without one.

    Only for models with hub code (``remote_code``), whose cached path can break silently with a new library release. A
    token that is not the uncached first choice passes if its probability is within ``near_tie`` of it, since the two
    paths differ slightly in mixed precision."""
    if not getattr(model, "check_cached_decoding", False) or not images:
        return
    model.eval()
    tok = processor.tokenizer
    enc = encode(processor, images, prompt, image_size=image_size, processor_kwargs=processor_kwargs,
                 padding_side="left").to(model.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**enc, max_new_tokens=n_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                             repetition_penalty=1.0)   # a penalty would change the choice whatever the cache does
        cached = out[:, enc["input_ids"].shape[1]:]
        ids, mask = enc["input_ids"], enc["attention_mask"]
        rest = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        plain, gaps = [], []
        for k in range(cached.shape[1]):
            probs = model(input_ids=ids, attention_mask=mask, use_cache=False, **rest).logits[:, -1].float().softmax(-1)
            plain.append(probs.argmax(-1))
            gaps.append(probs.max(-1).values - probs.gather(1, cached[:, k:k + 1])[:, 0])
            ids = torch.cat([ids, cached[:, k:k + 1]], 1)
            mask = torch.cat([mask, torch.ones_like(cached[:, k:k + 1])], 1)
    plain, gaps = torch.stack(plain, 1), torch.stack(gaps, 1)
    differ = (cached != plain) & (cached != tok.pad_token_id)
    gap = float(gaps[differ].max()) if bool(differ.any()) else 0.0
    if gap > near_tie:
        raise RuntimeError("cached decoding differs from decoding without a cache: "
                           f"{tok.batch_decode(cached)!r}; uncached first choices {tok.batch_decode(plain)!r}; "
                           f"largest probability gap {gap:.4f}")
    print(f"  decoding check passed: {cached.shape[1]} cached tokens against the uncached first choices on {len(images)} "
          f"images, {int(differ.sum())} differ (largest probability gap {gap:.4f}, allowed {near_tie})", flush=True)


def lora_targets(model, layers: str = "all", train_vision: bool = False) -> list[str]:
    """Full names of the Linear layers that get an adapter.

    ``layers`` is ``attn`` or ``all`` (attention and MLP). Vision tower and connector need ``train_vision``.
    """
    leaves = _ATTN_LEAVES + (_MLP_LEAVES if layers == "all" else ())
    names = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) and mod.__class__.__name__ not in ("Linear4bit", "Linear8bitLt"):
            continue
        low = name.lower()
        if any(w in low for w in _OTHER_MODALITY_WORDS) or "lm_head" in low:
            continue
        is_vision = any(w in low for w in _VISION_WORDS)
        if is_vision and not train_vision:
            continue
        if name.rsplit(".", 1)[-1] in leaves:
            names.append(name)
    if not names:
        raise RuntimeError("no LoRA target layers matched")
    return names


def add_lora(model, rank: int = 16, alpha: int | None = None, dropout: float = 0.05,
             layers: str = "all", train_vision: bool = False):
    from peft import LoraConfig, get_peft_model

    if getattr(model, "is_quantized", False) or getattr(model, "is_loaded_in_4bit", False):
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    cfg = LoraConfig(r=rank, lora_alpha=alpha or 2 * rank, lora_dropout=dropout,
                     target_modules=lora_targets(model, layers, train_vision), bias="none")
    return get_peft_model(model, cfg)


def hidden_size(model) -> int:
    cfg = model.config
    text = getattr(cfg, "text_config", None)
    return int(getattr(text, "hidden_size", None) or cfg.hidden_size)


def hidden_states(model, inputs) -> torch.Tensor:
    """Last-layer hidden states (B, T, H), without the vocabulary projection if the model allows it."""
    inner = _unwrap(model)
    backbone = getattr(inner, "model", None)
    if backbone is not None and backbone is not inner:
        out = backbone(**inputs)
        if getattr(out, "last_hidden_state", None) is not None:
            return out.last_hidden_state
    out = inner(**inputs, output_hidden_states=True)
    return out.hidden_states[-1]


def _unwrap(model):
    inner = model
    for attr in ("base_model", "model"):  # PeftModel.base_model.model
        if inner.__class__.__name__.startswith("Peft") or inner.__class__.__name__ == "LoraModel":
            inner = getattr(inner, attr)
    return inner


def reply_loss(model, inputs: dict, labels: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Cross-entropy on the reply tokens, equal to the model's own ``loss``.

    The vocabulary projection runs in chunks over the reply positions, because the full logits of a 250k-word vocabulary
    need more memory than the rest of the training step.
    """
    h = hidden_states(model, inputs)[:, :-1]
    target = labels[:, 1:]
    keep = target != -100
    h_sel, y = h[keep], target[keep]
    inner = _unwrap(model)
    lm_head = inner.get_output_embeddings() or inner.lm_head
    text_cfg = inner.config.get_text_config() if hasattr(inner.config, "get_text_config") else inner.config
    cap = getattr(text_cfg, "final_logit_softcapping", None)  # some models squash their logits
    proxy = h_sel.detach().requires_grad_(True)
    total = 0.0
    for lo in range(0, y.shape[0], chunk):
        logits = lm_head(proxy[lo:lo + chunk]).float()
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        part = torch.nn.functional.cross_entropy(logits, y[lo:lo + chunk], reduction="sum") / y.shape[0]
        part.backward()
        total += float(part)
    # value and gradient of the full loss, passed on through the hidden states
    through = (h_sel.float() * proxy.grad.float()).sum()
    return through + (total - float(through))


class FractionHead(torch.nn.Module):
    """Hidden state of the last prompt token -> 30 vote fractions, with a softmax per question."""

    def __init__(self, hidden: int, width: int = 512):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden), torch.nn.Linear(hidden, width), torch.nn.GELU(),
            torch.nn.Linear(width, N_ANSWERS),
        )

    def forward(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        idx = attention_mask.shape[1] - 1 - attention_mask.flip(1).argmax(1)  # last real token
        pooled = last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), idx]
        logits = self.net(pooled.float())
        return torch.cat([logits[:, sl].softmax(-1) for sl in QUESTION_SLICES.values()], dim=1)


def strip_reply(text: str) -> str:
    """The reply without its reasoning block."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
