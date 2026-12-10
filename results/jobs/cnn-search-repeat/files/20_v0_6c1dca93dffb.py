"""Rung: EfficientNetV2-S at 224 px in the zoomed Dirichlet-multinomial recipe.

The EfficientNetV2 rung so far was B0 at 176 px (0.1751, level with ConvNeXt-Tiny at 176 px).
arXiv:2512.23691 puts EfficientNetV2-S among its modern baselines. Its ImageNet weights were trained
at large inputs, so this rung gives it a 224 px view of the zoomed field. The field is the central
240/424 of the frame, decoded at full resolution, so the 224 px are close to native pixels.

At about 240 images/s the GPU is the limit. The jpegs are decoded straight into batches by 7
loader processes (PIL at full resolution takes a few ms per image, so 7 processes give well over
1000 images/s), so no image cache is needed. That avoids writing a ~30 GB cache that would not fit
in RAM, for a run that sees each image less than twice.

From the best rung 4a994b62572d: the backbone (ConvNeXt-Base -> EfficientNetV2-S, its own batch-norm
momentum 0.9 and stochastic depth) at its natural input size of 224 px instead of 128 px, with the same
field of view. Loss, optimiser, LR schedule, dihedral augmentation, random crop of 224/252 and 8-view
TTA are unchanged.
"""

import math
import multiprocessing
from collections import deque

import numpy as np
from PIL import Image

IDEA = "EfficientNetV2 step: ImageNet-pretrained EfficientNetV2-S at 224 px (near its own training scale) in the zoomed 240/424 Dirichlet-multinomial recipe, jpegs decoded straight into batches by loader processes"
CATEGORY = "architecture"
FAMILY = "modern-convnet"
PRETRAINED = "imagenet: keras.applications EfficientNetV2S weights='imagenet'"
INPUT_PX = 224
LOSS = "Dirichlet-multinomial negative log-likelihood of the vote counts, summed over questions (unasked questions add nothing)"

VIEW_PX = 252          # the central CROP_FRAC of the frame is resized to this; a random CROP_PX crop is taken
CROP_PX = 224
CROP_FRAC = 240 / 424
BATCH = 64
TTA_VIEWS = 8
PEAK_LR = 2e-4
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 300
FINAL_LR_FRAC = 0.02
RESERVE_S = 40.0
FIRST_STEP_MIN_S = 150.0
WORKERS = 7
AHEAD = 16


def decode(img, size):
    """Jpeg decode at the smallest scale that still covers the crop, central CROP_FRAC, resized to size."""
    need = int(math.ceil(size / CROP_FRAC))
    try:
        img.draft("RGB", (need, need))
    except Exception:
        pass
    img = img.convert("RGB")
    w, h = img.size
    cw, ch = w * CROP_FRAC, h * CROP_FRAC
    box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR, box=box), dtype=np.uint8)


# --- loader processes: each holds the training split and turns row numbers into an augmented batch ---
_W = {}


def _init_worker(split):
    _W["split"] = split


def _load_batch(args):
    rows, seed = args
    rng = np.random.default_rng(seed)
    split = _W["split"]
    room = VIEW_PX - CROP_PX
    x = np.empty((len(rows), CROP_PX, CROP_PX, 3), np.uint8)
    for j, i in enumerate(rows):
        a = decode(split.image(int(i)), VIEW_PX)
        sy, sx = (int(v) for v in rng.integers(0, room + 1, 2))
        a = a[sy:sy + CROP_PX, sx:sx + CROP_PX]
        a = np.rot90(a, int(rng.integers(0, 4)))
        if rng.integers(0, 2):
            a = a[:, ::-1]
        x[j] = a
    return x


def row_batches(n, seed=0):
    rng = np.random.default_rng(seed)
    k = 0
    while True:
        order = rng.permutation(n)
        for lo in range(0, n - BATCH + 1, BATCH):
            k += 1
            yield order[lo:lo + BATCH], k


def question_matrix(questions):
    sizes = [len(a) for a in questions.values()]
    q = np.zeros((sum(sizes), len(sizes)), np.float32)
    i = 0
    for j, s in enumerate(sizes):
        q[i:i + s, j] = 1.0
        i += s
    return q


def vote_counts(split, q):
    """(N, 30) vote counts per answer; 0 where the question was not asked."""
    qidx = np.argmax(q, axis=1)
    frac = np.nan_to_num(np.asarray(split.targets, np.float64), nan=0.0)
    votes = np.asarray(split.votes, np.float64)[:, qidx]
    return np.rint(frac * votes).astype(np.float32)


def dihedral_views(x):
    out = []
    for k in range(4):
        r = np.rot90(x, k, axes=(1, 2))
        out.append(r)
        out.append(r[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(out), dtype=np.float32)


def predict_input(images):
    off = (VIEW_PX - CROP_PX) // 2
    x = np.zeros((BATCH, CROP_PX, CROP_PX, 3), np.uint8)
    for j, im in enumerate(images):
        x[j] = decode(im, VIEW_PX)[off:off + CROP_PX, off:off + CROP_PX]
    return x


def lr_at(step, frac):
    warm = min(1.0, (step + 1) / WARMUP_STEPS)
    cos = FINAL_LR_FRAC + (1.0 - FINAL_LR_FRAC) * 0.5 * (1.0 + np.cos(np.pi * min(1.0, max(0.0, frac))))
    return float(PEAK_LR * warm * cos)


def make_dirichlet_multinomial_loss(q):
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    qj = jnp.asarray(q)

    def dirichlet_multinomial_nll(y_true, y_pred):
        k = jnp.asarray(y_true, jnp.float32)
        alpha = jnp.asarray(y_pred, jnp.float32)
        a_sum = alpha @ qj
        n_sum = k @ qj
        ll = jnp.sum(gammaln(a_sum) - gammaln(n_sum + a_sum), axis=-1) \
            + jnp.sum(gammaln(k + alpha) - gammaln(alpha), axis=-1)
        return -jnp.mean(ll)

    return dirichlet_multinomial_nll


def build_model(keras, q, answer_means):
    from keras import layers, ops

    class Concentration(layers.Layer):
        def call(self, logits):
            return 1.0 + 99.0 * ops.sigmoid(ops.cast(logits, "float32"))

    inp = keras.Input((CROP_PX, CROP_PX, 3))
    # include_preprocessing: the network takes RGB 0..255 and rescales internally
    base = keras.applications.EfficientNetV2S(include_top=False, include_preprocessing=True, weights="imagenet",
                                              input_shape=(CROP_PX, CROP_PX, 3), pooling="avg")
    feats = layers.Dropout(0.1)(base(inp))
    head = layers.Dense(q.shape[0], dtype="float32",
                        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01))
    out = Concentration(dtype="float32")(head(feats))
    model = keras.Model(inp, out)
    p = np.clip(30.0 * np.asarray(answer_means, np.float64) / 99.0, 1e-4, 0.99)
    head.bias.assign(np.log(p / (1.0 - p)).astype("float32"))
    return model


def train(ctx):
    split = ctx.train_split()
    q = question_matrix(ctx.questions)
    table = vote_counts(split, q)

    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))
    source = row_batches(len(split), 0)
    pending = deque()

    def refill():
        while len(pending) < AHEAD:
            rows, k = next(source)
            pending.append((rows, pool.apply_async(_load_batch, ((rows, 1000 + k),))))

    refill()  # loaders start decoding while the model is built and compiled

    import keras

    keras.utils.set_random_seed(0)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_model(keras, q, ctx.answer_means)
    opt = keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY, clipnorm=1.0)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=make_dirichlet_multinomial_loss(q))

    qq = (q @ q.T).astype(np.float64)

    def predict(images):
        x = predict_input(images)
        alpha = np.asarray(model.predict_on_batch(dihedral_views(x)), np.float64)
        frac = alpha / (alpha @ qq)
        frac = frac.reshape(TTA_VIEWS, BATCH, -1).mean(0)
        return np.clip(frac[:len(images)], 0.0, 1.0).astype(np.float32)

    blank = [Image.new("RGB", (424, 424))]
    t_begin = ctx.time_left()
    span = max(1.0, t_begin - RESERVE_S)
    step = 0
    warmed = False
    try:
        while ctx.time_left() > RESERVE_S:
            if step == 0 and ctx.time_left() < FIRST_STEP_MIN_S:
                break
            refill()
            rows, res = pending.popleft()
            try:
                xb = res.get(timeout=max(1.0, ctx.time_left() - RESERVE_S))
            except multiprocessing.TimeoutError:
                break
            x = xb.astype(np.float32)
            y = table[rows]
            opt.learning_rate = lr_at(step, (t_begin - ctx.time_left()) / span)
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
            step += 1
            if not warmed:
                predict(blank)
                warmed = True
    finally:
        try:
            pool.terminate()
        except Exception:
            pass

    predict(blank)
    return {"predict": predict, "model": model}
