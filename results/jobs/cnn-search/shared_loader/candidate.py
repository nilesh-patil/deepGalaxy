"""The best rung (layer-wise learning rates on ConvNeXtTiny 160 px), trained from the shared loader.

The model and the recipe are those of the winning file:
  head (and the backbone's final norm)  4.0e-4
  stage 3                               3.0e-4
  stage 2 (9 blocks) + its downsampling 2.25e-4
  stage 1                               1.7e-4
  stage 0                               1.27e-4
  stem                                  0.95e-4
with the wall-clock cosine schedule, the EMA of the weights and the 8-view dihedral TTA.

What the shared loader forces:
  * training batches come from ctx.batches (cached views, dihedral augmentation done by the loader);
    the file's own worker pool, decoding, sampling and training augmentation are gone;
  * cache_view() is the view the cache is built from and the view predict() starts from
    (the old preprocess(img, train=False));
  * one sigmoid output layer per head of feed.heads, named after the head, all on the same features;
    with the first head alone the model is the winning model;
  * the loss is the masked MSE of the first head plus the mean masked MSE of the other heads that
    have a counting cell in the batch (with the first head alone: the masked MSE as before).
"""

import math
import re

import numpy as np

SEED = 0

IDEA = "the winning layer-wise-decay ConvNeXtTiny 160 px EMA file, trained from the shared loader with one output head per campaign"
CATEGORY = "engineering"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: ConvNeXtTiny (keras.applications weights='imagenet')"
INPUT_PX = 160
LOSS = "mean squared error on the vote fractions of asked questions (sigmoid outputs)"
CACHE_VIEW = "centre crop of half the side (212 of 424 px), resized to 160x160 px with PIL bilinear, RGB uint8"

BATCH = 64
HEAD_LR = 4e-4
LAYER_DECAY = 0.75
N_STAGES = 4
FALLBACK_MULT = 1.5e-4 / 4e-4    # used for the whole backbone if no stage name is recognised
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.04
CROP_FRAC = 0.50
LOADER_WORKERS = 4
STOP_MARGIN = 60
EMA_START = 0.5
EMA_WINDOW = 0.10
EMA_EVERY = 4


def cache_view(img):
    """PIL image (decoded at full size) -> (INPUT_PX, INPUT_PX, 3) uint8: centre crop, bilinear resize."""
    from PIL import Image

    if img.mode != "RGB":
        img = img.convert("RGB")
    s = img.size[0]
    side = CROP_FRAC * s
    cx = cy = s / 2.0
    half = side / 2.0
    out = img.resize((INPUT_PX, INPUT_PX), resample=Image.BILINEAR,
                     box=(cx - half, cy - half, cx + half, cy + half))
    x = np.asarray(out, dtype=np.uint8)
    return np.ascontiguousarray(x)


def make_loss(head_ranges):
    """head_ranges: list of (start, stop) column ranges, the first one the scored head."""

    def multi_head_masked_mse(y_true, y_pred):
        from keras import ops

        y_pred = ops.cast(y_pred, "float32")
        mask = ops.isfinite(y_true)
        diff = ops.where(mask, y_pred - ops.where(mask, y_true, 0.0), 0.0)
        sq = diff ** 2
        maskf = ops.cast(mask, "float32")

        a, b = head_ranges[0]
        total = ops.sum(sq[:, a:b]) / ops.maximum(ops.sum(maskf[:, a:b]), 1.0)
        if len(head_ranges) > 1:
            other_sum = 0.0
            other_cnt = 0.0
            for a, b in head_ranges[1:]:
                n = ops.sum(maskf[:, a:b])
                has = ops.cast(n > 0.0, "float32")
                other_sum = other_sum + has * (ops.sum(sq[:, a:b]) / ops.maximum(n, 1.0))
                other_cnt = other_cnt + has
            total = total + other_sum / ops.maximum(other_cnt, 1.0)
        return total

    return multi_head_masked_mse


def build_model(heads, answer_means):
    import keras

    backbone = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(INPUT_PX, INPUT_PX, 3),
        pooling="avg", include_preprocessing=True)
    inp = keras.Input(shape=(INPUT_PX, INPUT_PX, 3))
    x = backbone(inp)
    x = keras.layers.LayerNormalization(epsilon=1e-6, dtype="float32", name="head_norm")(x)
    x = keras.layers.Dropout(0.2)(x)
    means = np.asarray(answer_means, np.float64)
    outs = []
    for name, (a, b) in heads:
        p = np.clip(means[a:b], 1e-3, 1 - 1e-3)
        bias = np.log(p / (1 - p)).astype(np.float32)
        outs.append(keras.layers.Dense(b - a, activation="sigmoid", dtype="float32",
                                       bias_initializer=keras.initializers.Constant(bias),
                                       name=str(name))(x))
    if len(outs) == 1:
        out = outs[0]
    else:
        out = keras.layers.Concatenate(axis=-1, dtype="float32", name="all_heads")(outs)
    return keras.Model(inp, out, name="convnext_tiny_votes_lld"), backbone


def stage_depth(name):
    """0 = stem, 1..4 = ConvNeXt stages 0..3 (a downsampling block belongs to the stage after it)."""
    if "stem" in name:
        return 0
    m = re.search(r"downsampling_(?:layernorm|conv|block)_(\d+)", name)
    if m:
        return int(m.group(1)) + 2
    m = re.search(r"_stage_(\d+)_", name)
    if m:
        return int(m.group(1)) + 1
    return None


def layer_multipliers(backbone):
    def leaves(layer):
        subs = getattr(layer, "layers", None)
        if subs:
            for s in subs:
                yield from leaves(s)
        else:
            yield layer

    mult = {}
    matched = 0
    for leaf in leaves(backbone):
        depth = stage_depth(leaf.name)
        if depth is None:
            depth = N_STAGES + 1          # the backbone's final norm: head level
        else:
            matched += 1
        for w in leaf.trainable_weights:
            mult[id(w)] = LAYER_DECAY ** (N_STAGES + 1 - depth)
    if matched == 0:
        for k in mult:
            mult[k] = FALLBACK_MULT
    return mult


def _dihedral(x):
    views = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        views.append(r)
        views.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def train(ctx):
    import jax
    import jax.numpy as jnp
    import keras

    class LayerwiseAdamW(keras.optimizers.AdamW):
        """AdamW whose learning rate is multiplied per variable (keyed by the variable object)."""

        def __init__(self, lr_mult, **kw):
            super().__init__(**kw)
            self._lr_mult = dict(lr_mult)

        def update_step(self, gradient, variable, learning_rate):
            m = self._lr_mult.get(id(variable), 1.0)
            return super().update_step(gradient, variable, learning_rate * m)

    keras.utils.set_random_seed(SEED)
    feed = ctx.batches(batch_size=BATCH, augment="dihedral", seed=SEED, workers=LOADER_WORKERS)
    heads = []
    for name, sl in feed.heads.items():
        a = int(sl.start) if sl.start is not None else 0
        b = int(sl.stop)
        heads.append((name, (a, b)))
    main_a, main_b = heads[0][1]
    n_cols = max(b for _, (_, b) in heads)

    keras.mixed_precision.set_global_policy("mixed_float16")
    model, backbone = build_model(heads, feed.answer_means)
    mult = layer_multipliers(backbone)
    opt = LayerwiseAdamW(mult, learning_rate=HEAD_LR * 0.01, weight_decay=WEIGHT_DECAY)
    try:
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "layer_scale"])
    except Exception:
        pass
    model.compile(optimizer=opt, loss=make_loss([r for _, r in heads]))

    @jax.jit
    def ema_update(ema, params, decay):
        return [e * decay + (1.0 - decay) * p.astype(jnp.float32) for e, p in zip(ema, params)]

    tvars = model.trainable_variables
    ema = None
    decay = 0.99
    step = 0
    rate_mark = None

    t_avail = max(ctx.time_left() - STOP_MARGIN, 1.0)
    while ctx.time_left() > STOP_MARGIN:
        frac = min(max(1.0 - (ctx.time_left() - STOP_MARGIN) / t_avail, 0.0), 1.0)
        lr = HEAD_LR * min(1.0, max(frac, 0.002) / WARMUP_FRAC) * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.learning_rate = float(lr)
        x, y, mask = next(feed)
        y = np.where(np.asarray(mask) > 0, np.asarray(y, np.float32), np.nan).astype(np.float32)
        logs = model.train_on_batch(x.astype(np.float32), y, return_dict=True)
        step += 1
        ctx.step(len(x), float(logs["loss"]))

        if step == 20:
            rate_mark = (ctx.time_left(), step)
        if frac >= EMA_START and step % EMA_EVERY == 0:
            if ema is None:
                total_steps = None
                if rate_mark is not None:
                    dt = rate_mark[0] - ctx.time_left()
                    if dt > 1.0:
                        total_steps = (step - rate_mark[1]) / dt * t_avail
                if total_steps is None:
                    total_steps = 2.0 * step
                decay = 1.0 - EMA_EVERY / max(EMA_WINDOW * total_steps, 10.0 * EMA_EVERY)
                decay = float(min(max(decay, 0.9), 0.9999))
                ema = [jnp.array(v.value, dtype=jnp.float32) for v in tvars]
            else:
                ema = ema_update(ema, [v.value for v in tvars], jnp.float32(decay))

    if ema is not None:
        for v, e in zip(tvars, ema):
            v.assign(e)

    model.predict_on_batch(np.zeros((8 * BATCH, INPUT_PX, INPUT_PX, 3), np.float32))

    def predict(images):
        x = np.stack([cache_view(im) for im in images]).astype(np.float32)
        n = len(x)
        if n < BATCH:
            x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], np.float32)])
        p = np.asarray(model.predict_on_batch(_dihedral(x)), np.float64).reshape(8, BATCH, n_cols).mean(0)
        p = p[:, main_a:main_b]
        return np.clip(p, 0.0, 1.0)[:n]

    return {"predict": predict, "model": model}
