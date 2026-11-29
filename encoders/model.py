"""Build and train one image encoder with the regression head (Keras 3 on JAX).

    encoder   image tower of a KerasHub preset (``config.ENCODERS``)
    pooling   the checkpoint's own pooled vector (the mean of the patch tokens is coded but not allowed by the config)
    head      layer norm, dense, GELU, dense(30), softmax within each question, as in the vision-language jobs
    loss      mean squared error over the answers of questions that were asked
    training  AdamW, gradient clipping at norm 1, warm-up, cosine decay to zero over the time budget

LoRA is Keras's ``enable_lora`` with alpha = 2 x rank, frozen biases and no dropout. ``train`` is called by the training
file that ``encoders/run.py`` writes.
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing
import re
from pathlib import Path

import numpy as np

from .config import ENCODERS
from .loader import batches, init_worker, to_array

WORKERS = 7           # loader processes
PREDICT_BATCH = 64
MARGIN = 20           # seconds left at the end for the last step and saving
ATTENTION = ("query", "key", "value", "attention_output", "q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("fc1", "fc2", "up_proj", "down_proj")
HEAD = ("head_norm", "head_hidden", "head_out")


def question_slices():
    from vlm import data

    return [(s.start, s.stop) for s in data.QUESTION_SLICES.values()]


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells with a target. Unasked questions are NaN."""
    from keras import ops

    mask = ops.isfinite(y_true)
    diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
    return ops.sum(diff ** 2) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


def sublayers(layer, prefix=""):
    for sub in layer._flatten_layers(include_self=False, recursive=False):
        yield prefix + sub.name, sub
        yield from sublayers(sub, prefix + sub.name + "/")


def same_weight(path: str) -> str:
    """The path without the counter Keras appends to unnamed weights (``variable_1``)."""
    return re.sub(r"(/variable)_\d+$", r"\1", path)


def load_encoder(spec, px: int, precision: str):
    """The preset's image tower rebuilt for ``px`` input, with the published weights, and a description of it. SigLIP
    2's learned position embeddings are resized (bicubic) if the size is not the native one."""
    import keras
    import keras_hub
    from keras import ops

    info = {"preset": spec.preset, "handle": spec.handle}
    if spec.family == "siglip2":
        published = keras_hub.models.SigLIPBackbone.from_preset(spec.preset).vision_encoder
    else:
        published = keras_hub.models.DINOV3Backbone.from_preset(spec.preset)
    cfg = published.get_config()
    cfg["image_shape"] = (px, px, 3)
    cfg["dtype"] = precision
    encoder = type(published).from_config(cfg)
    if len(encoder.weights) != len(published.weights):
        raise RuntimeError("the rebuilt encoder does not have the preset's weights")
    resized = 0
    for new, old in zip(encoder.weights, published.weights):
        value = old.numpy()
        if same_weight(new.path) != same_weight(old.path):
            raise RuntimeError(f"weight order differs: {new.path} / {old.path}")
        if tuple(new.shape) != value.shape:
            if new.path.endswith("position_ids"):   # positions 0..n-1, right for the new size already
                continue
            if "position_embedding" not in new.path:
                raise RuntimeError(f"{new.path}: shape {tuple(new.shape)} does not match the preset's {value.shape}")
            side_old, side_new = int(round(value.shape[0] ** 0.5)), px // spec.patch
            grid = value.reshape(side_old, side_old, -1)
            value = np.asarray(ops.image.resize(grid, (side_new, side_new), interpolation="bicubic")).reshape(side_new ** 2, -1)
            info["position_embedding"] = f"resized from {side_old}x{side_old} to {side_new}x{side_new} (bicubic)"
            resized += 1
        new.assign(value)
    if spec.family == "siglip2" and px != spec.native_px and resized != 1:
        raise RuntimeError("expected exactly one position embedding to resize")
    del published
    gc.collect()
    return encoder, info


def set_trainable(encoder, cfg: dict) -> dict:
    mode = cfg["encoder"]
    if mode == "full":
        encoder.trainable = True
        return {}
    encoder.trainable = True
    for _, layer in sublayers(encoder):
        layer.trainable = False
    if mode == "frozen":
        encoder.trainable = False
        return {}
    names = ATTENTION + (MLP if cfg["lora_layers"] == "all" else ())
    rank, adapted = cfg["lora_rank"], []
    for path, layer in sublayers(encoder):
        parts = path.split("/")
        if parts[-1] not in names or any(p.endswith("_head") for p in parts) or not hasattr(layer, "enable_lora"):
            continue   # no adapter on the pooling head of SigLIP 2
        layer.trainable = True
        layer.enable_lora(rank, lora_alpha=2 * rank)
        if getattr(layer, "bias", None) is not None:
            layer.bias.trainable = False
        adapted.append(path)
    if not adapted:
        raise RuntimeError("no LoRA target layers matched")
    stray = [v.path for v in encoder.variables if v.trainable and "lora" not in v.path]
    if stray:
        raise RuntimeError(f"weights other than adapters are trainable: {stray[:3]}")
    return {"lora_layers_adapted": len(adapted), "lora_rank": rank, "lora_alpha": 2 * rank}


def build(cfg: dict, precision: str = "mixed_float16"):
    """Return ``(model, info)``. The model maps uint8 images (B, px, px, 3) to 30 vote fractions."""
    import keras
    from keras import layers, ops

    spec = ENCODERS[cfg["model"]]
    px = cfg["image_size"]
    keras.mixed_precision.set_global_policy(precision)
    # JAX's fused GPU attention fails in half precision on the L4 ("Unsupported dot precision algorithm", from SigLIP
    # 2's one-query pooling head), so use the layers' own code.
    keras.config.disable_flash_attention()
    encoder, info = load_encoder(spec, px, precision)
    info.update(set_trainable(encoder, cfg))

    images = keras.Input((px, px, 3), dtype="uint8", name="images")
    x = layers.Rescaling(scale=list(spec.scale), offset=list(spec.offset), name="normalise")(images)
    if spec.family == "siglip2":
        if cfg["pool"] == "own":
            pooled = encoder({"images": x})
        else:   # take the tokens before the pooling head, which then drops out of the model
            norm = next(layer for layer in encoder.layers if layer.name.endswith("post_layer_norm"))
            pooled = ops.mean(keras.Model(encoder.input, norm.output, name="patch_tokens")({"images": x}), axis=1)
    else:
        tokens = encoder({"pixel_values": x})
        pooled = tokens[:, 0] if cfg["pool"] == "own" else ops.mean(tokens[:, 1 + spec.registers:], axis=1)

    hidden, width = spec.hidden, cfg["head_width"]

    def dense(units, fan_in, name):   # same initial weights as torch.nn.Linear: uniform in +-1/sqrt(fan_in)
        bound = 1.0 / math.sqrt(fan_in)
        return layers.Dense(units, name=name, dtype="float32",
                            kernel_initializer=keras.initializers.VarianceScaling(1.0 / 3.0, "fan_in", "uniform"),
                            bias_initializer=keras.initializers.RandomUniform(-bound, bound))

    h = layers.LayerNormalization(epsilon=1e-5, name="head_norm", dtype="float32")(ops.cast(pooled, "float32"))
    h = dense(width, hidden, "head_hidden")(h)
    h = layers.Activation(keras.activations.gelu, name="head_gelu", dtype="float32")(h)
    logits = dense(30, width, "head_out")(h)
    fractions = ops.concatenate([ops.softmax(logits[:, lo:hi], axis=-1) for lo, hi in question_slices()], axis=1)
    model = keras.Model(images, fractions, name=cfg["model"].replace("-", "_").replace(".", "_"))

    def count(variables):
        return int(sum(int(np.prod(v.shape)) for v in variables))

    head_vars = [v for v in model.trainable_variables if v.path.split("/")[0] in HEAD]
    info.update(params_total=int(model.count_params()), trainable_params=count(model.trainable_variables),
                head_params=count(head_vars),
                encoder_params=count([v for v in model.variables if v.path.split("/")[0] not in HEAD
                                      and "lora" not in v.path and "float" in str(v.dtype)]),   # no index tables
                image_tokens=(px // spec.patch) ** 2 + (1 + spec.registers if spec.family == "dinov3" else 0),
                precision=precision)
    if cfg["encoder"] == "frozen" and info["trainable_params"] != info["head_params"]:
        raise RuntimeError("the encoder is not frozen")
    return model, info


def optimizer_for(model, cfg: dict):
    """AdamW with ``head_lr`` for the head and ``lr`` for everything else."""
    import keras
    from keras import ops

    ratio = cfg["head_lr"] / cfg["lr"]
    fast = {v.path for v in model.trainable_variables if v.path.split("/")[0] in HEAD}

    class TwoRateAdamW(keras.optimizers.AdamW):
        def update_step(self, gradient, variable, learning_rate):
            if variable.path in fast:
                learning_rate = learning_rate * ratio
            super().update_step(gradient, variable, learning_rate)

        def _apply_weight_decay(self, variables):   # decay follows each weight's own rate
            if self.weight_decay is None:
                return
            for variable in variables:
                if self._use_weight_decay(variable):
                    lr = ops.cast(self.learning_rate, variable.dtype) * (ratio if variable.path in fast else 1.0)
                    variable.assign(variable - variable * ops.cast(self.weight_decay, variable.dtype) * lr)

    return TwoRateAdamW(learning_rate=cfg["lr"], weight_decay=float(cfg["weight_decay"]), epsilon=1e-8, global_clipnorm=1.0,
                        gradient_accumulation_steps=cfg["grad_accum"] if cfg["grad_accum"] > 1 else None)


def set_learning_rate(model, value: float) -> None:
    optimizer = getattr(model.optimizer, "inner_optimizer", model.optimizer)
    optimizer.learning_rate = value


def predictor(model, px: int):
    def predict(images):
        x = np.stack([to_array(im, px) for im in images])
        n = len(x)
        if n < PREDICT_BATCH:   # one fixed shape, compiled once
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.uint8)])
        return np.asarray(model.predict_on_batch(x), dtype=np.float64)[:n]

    return predict


def save_trained(model, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    variables = model.trainable_variables
    np.savez(folder / "trained.npz", *[np.asarray(v.numpy()) for v in variables])
    (folder / "trained.json").write_text(json.dumps([v.path for v in variables]))


def load_trained(model, folder: Path) -> None:
    paths = json.loads((folder / "trained.json").read_text())
    variables = model.trainable_variables
    if paths != [v.path for v in variables]:
        raise RuntimeError("the saved weights do not belong to this config")
    with np.load(folder / "trained.npz") as stored:
        for i, v in enumerate(variables):
            v.assign(stored[f"arr_{i}"])


def train(ctx, cfg: dict, folder, max_steps: int | None = None, precision: str = "mixed_float16") -> dict:
    import keras
    import keras_hub

    folder = Path(folder)
    spec = ENCODERS[cfg["model"]]
    keras.utils.set_random_seed(cfg["seed"])
    split = ctx.train_split()
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=init_worker, initargs=(split,))
    feed = batches(pool, len(split), cfg["batch_size"], cfg["image_size"], cfg["augment"], cfg["seed"])
    model, info = build(cfg, precision)
    model.compile(optimizer=optimizer_for(model, cfg), loss=masked_mse)
    info["seconds_until_model_built"] = round(ctx.train_seconds - ctx.time_left(), 1)

    step = 0
    try:
        while ctx.time_left() > MARGIN and not (max_steps and step >= max_steps):
            x, y = next(feed)
            warm = min(1.0, (step + 1) / max(1, cfg["warmup_steps"]))
            spent = 1.0 - ctx.time_left() / ctx.train_seconds
            set_learning_rate(model, cfg["lr"] * warm * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, spent)))))
            model.reset_metrics()   # else the returned loss is the mean over all steps so far
            loss = model.train_on_batch(x, y)
            step += 1
            ctx.step(len(x), float(loss))
    finally:
        pool.terminate()   # also after an error, or the process would wait on its loaders
    save_trained(model, folder / "adapter")

    notes = dict(info, config=cfg, kind="image encoder, no language model",
                 framework="Keras 3 on the JAX backend, weights from a KerasHub preset",
                 pretrained=spec.pretrained, input_px=cfg["image_size"], encoder_training=cfg["encoder"],
                 loader_processes=WORKERS, versions={"keras_hub": keras_hub.__version__})
    if cfg["encoder"] == "frozen":
        notes["stage_label"] = "linear-probe"
        notes["note"] = ("frozen encoder, only the regression head is trained: a probe of the published features, not a "
                         "model as shipped (an image encoder gives no answer without a trained head). The head has one "
                         "hidden layer, as in every other run.")
    (folder / "encoder_notes.json").write_text(json.dumps(notes, indent=1))
    return {"predict": predictor(model, cfg["image_size"]), "model": model}
