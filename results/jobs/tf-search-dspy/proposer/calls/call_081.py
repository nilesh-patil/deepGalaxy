"""Polar tokenisation on top of the best formulation so far (80cf30826068, validation RMSE 0.1829).

WHAT CHANGES (tokenisation, the one change):
The best file cut a 128 px Cartesian centre view (central 256 px at half resolution) into an 8x8 grid of 16 px
patches with shifted patch tokenisation, and augmented with the 8 dihedral symmetries. A galaxy has no preferred
orientation, but the dihedral group only offers 4 rotations. Here every galaxy is resampled once, on the CPU, onto
a polar grid centred on the image centre (where the galaxy sits):
  * the 2x2 block average of the 424 px image (212 px, the same half resolution the best file saw) is sampled
    bilinearly at 64 radii (0.625 .. 79.4 half-res px, spacing 1.25 px) x 384 angles (0.94 degree steps), which
    covers a disc of diameter 160 half-res px (the best file's 128 px square had inscribed radius 64, corners 90);
  * a rotation of the galaxy is then a cyclic roll along the angle axis and a mirror image is a reversal of
    it, so training uses a random roll by any of the 384 angles plus a random mirror (continuous rotation
    augmentation, a cheap numpy gather on the cached uint8 array), and test time averages 8 views
    (rolls of 0, 90, 180, 270 degrees, each with and without mirror);
  * tokens: the same shifted patch tokenisation as the best file, now in polar coordinates: the grid plus 4
    diagonal copies shifted by half a patch (8 radii, 12 angles; cyclic along the angle, zero-filled along the
    radius), 15 channels, cut into cells of 16 radii x 24 angles (a 4 x 16 grid, 64 tokens of 5760 numbers),
    a LayerNorm and ONE Dense layer to width 192, learned positions. The cutting and shifting are plain array
    operations (roll, slice, concatenate, reshape) inside a custom layer; no convolution at all.
The sequence length (64) and the network are unchanged, so the step cost stays close to the best file's.
Expected effect: more varied augmentation for a model that is short of signal (training loss ends close to the
validation error), and a centre-heavy sampling (inner tokens cover the bulge finely) that may help the
bulge questions; the risk is coarser angular sampling in the outskirts (about 1.3 half-res px at r = 80).

WHAT STAYS (the best file's recipe): per-question softmax and cross-entropy against the vote fractions of the
asked questions; 6 pre-norm blocks of width 192, 3 heads, MLP 768, mean over the tokens; bf16 mixed precision
with the output layer in float32; uint8 batches cast inside the model; AdamW (wd 0.05), batch 128, peak 5e-4,
5% warm-up then cosine to zero over the time budget; a uint8 cache of the resampled views filled by spawn
loader processes during the first pass while training already samples from the filled part, then sampler
threads feeding augmented batches from the cache. (The cache is held in RAM, 12.7 GB, not in a file.)
"""

import multiprocessing
import queue
import threading
import time
from collections import deque

import numpy as np

IDEA = "polar tokenisation: galaxy resampled to a 64 radius x 384 angle grid so rotation is a cyclic roll (continuous rotation aug + rotation TTA), rest as best file"
CATEGORY = "tokenisation"
FAMILY = "transformer"
PRETRAINED = "none"
INPUT_PX = 160
LOSS = "per-question cross-entropy against the vote fractions of asked questions, averaged over asked (galaxy, question) pairs"
FORMULATION_INPUT = "half-res disc of radius 80 px resampled to a 64x384 (radius x angle) polar grid; shifted-patch tokens of 16x24 cells (4x16 grid), LayerNorm, one Dense, learned positions"
FORMULATION_OUTPUT = "30 logits from the mean of the 64 output tokens, one softmax per question, cross-entropy against vote fractions; random angle roll and mirror as augmentation"
OUTPUT_RULE = "per-question softmax probabilities averaged over 8 views (4 angle rolls x mirror) are the 30 vote fractions"
TOKENS_PER_IMAGE = 64
SEQUENCE_LENGTH = 64

N_RAD = 64             # radii of the polar grid
N_ANG = 384            # angles of the polar grid
R_MAX = 80.0           # outer radius in half-resolution pixels
P_RAD = 16             # radii per token cell
P_ANG = 24             # angles per token cell
G_RAD = N_RAD // P_RAD     # 4
G_ANG = N_ANG // P_ANG     # 16
S_RAD = P_RAD // 2     # half-cell shifts of the shifted patch tokenisation
S_ANG = P_ANG // 2
CHANNELS = 15          # the grid plus 4 shifted copies, 3 bands each
WIDTH = 192
DEPTH = 6
HEADS = 3
MLP_UNITS = 768
BATCH = 128
PEAK_LR = 5e-4
WEIGHT_DECAY = 0.05
WARMUP = 0.05
PREDICT_BATCH = 64
WORKERS = 6            # loader processes for the first pass
SAMPLERS = 4           # threads assembling augmented batches from the cache
CHUNK = 128            # images per loader task
AHEAD = 48             # loader tasks in flight
MIN_FILLED = 2048      # cached views needed before training starts
TTA_SHIFTS = (0, N_ANG // 4, N_ANG // 2, 3 * N_ANG // 4)

# --- polar resampling (plain numpy, in the loader processes and in predict) ---
_TABLES = {}


def _table(h, w):
    key = (h, w)
    if key not in _TABLES:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        r = R_MAX * (np.arange(N_RAD) + 0.5) / N_RAD
        t = 2.0 * np.pi * np.arange(N_ANG) / N_ANG
        y = cy + r[:, None] * np.sin(t)[None, :]
        x = cx + r[:, None] * np.cos(t)[None, :]
        y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
        x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
        wy = np.clip(y - y0, 0.0, 1.0)
        wx = np.clip(x - x0, 0.0, 1.0)
        i00 = (y0 * w + x0).ravel()
        idx = (i00, i00 + 1, i00 + w, i00 + w + 1)
        wts = tuple(np.asarray(v, np.float32).ravel()[:, None] for v in
                    ((1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx))
        _TABLES[key] = (idx, wts)
    return _TABLES[key]


def polar(img):
    """One 424 px image as a (64, 384, 3) uint8 polar grid (radius x angle) of its half-resolution version."""
    half = np.asarray(img.reduce(2))
    if half.ndim == 2:
        half = np.stack([half] * 3, -1)
    half = half[..., :3].astype(np.float32)
    h, w = half.shape[:2]
    (i00, i01, i10, i11), (w00, w01, w10, w11) = _table(h, w)
    flat = half.reshape(-1, 3)
    v = flat[i00] * w00 + flat[i01] * w01 + flat[i10] * w10 + flat[i11] * w11
    return np.clip(v + 0.5, 0, 255).astype(np.uint8).reshape(N_RAD, N_ANG, 3)


def roll_views(x, shifts, mirror):
    """Per-sample rotation (cyclic roll along the angle axis) and mirror (reversal of the angle)."""
    j = np.arange(N_ANG)
    s = np.asarray(shifts)[:, None]
    idx = np.where(np.asarray(mirror)[:, None], (s - j) % N_ANG, (s + j) % N_ANG)
    return np.take_along_axis(x, idx[:, None, :, None], axis=2)


# --- loader processes ---
_SPLIT = None


def _init_worker(split):
    global _SPLIT
    _SPLIT = split


def _load_chunk(rows):
    return np.stack([polar(_SPLIT.image(int(i))) for i in rows])


def build_model(sizes):
    import keras
    from keras import layers, ops

    class ToUnit(layers.Layer):
        """uint8 pixels to the compute dtype, divided by 255."""

        def call(self, x):
            return ops.cast(x, self.compute_dtype) * (1.0 / 255.0)

    class PolarShiftedPatches(layers.Layer):
        """Shifted patch tokenisation on the polar grid: the grid and 4 diagonal half-cell shifts (cyclic in
        angle, zero-filled in radius) stacked on the band axis, then cut into 16x24 cells, flattened."""

        def call(self, x):
            def rshift(v, d):
                pad = ops.zeros_like(v[:, :abs(d)])
                if d > 0:
                    return ops.concatenate([pad, v[:, :-d]], axis=1)
                return ops.concatenate([v[:, -d:], pad], axis=1)

            views = [x]
            for dr, da in ((S_RAD, S_ANG), (S_RAD, -S_ANG), (-S_RAD, S_ANG), (-S_RAD, -S_ANG)):
                views.append(rshift(ops.roll(x, da, axis=2), dr))
            x = ops.concatenate(views, axis=-1)
            x = ops.reshape(x, (-1, G_RAD, P_RAD, G_ANG, P_ANG, CHANNELS))
            x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
            return ops.reshape(x, (-1, G_RAD * G_ANG, P_RAD * P_ANG * CHANNELS))

    class AddPositions(layers.Layer):
        """One learned vector per position of the sequence, added to the tokens."""

        def build(self, shape):
            self.table = self.add_weight(shape=(1, shape[1], shape[2]), name="table",
                                         initializer=keras.initializers.RandomNormal(stddev=0.02))

        def call(self, tokens):
            return tokens + self.table

    class TokenMean(layers.Layer):
        """Mean over the output tokens."""

        def call(self, x):
            return ops.mean(x, axis=1)

    class PerQuestionSoftmax(layers.Layer):
        """One softmax per question over its answers."""

        def __init__(self, group_sizes, **kw):
            super().__init__(**kw)
            self.group_sizes = list(group_sizes)

        def call(self, logits):
            parts, lo = [], 0
            for s in self.group_sizes:
                parts.append(ops.softmax(logits[:, lo:lo + s], axis=-1))
                lo += s
            return ops.concatenate(parts, axis=-1)

    image = keras.Input((N_RAD, N_ANG, 3), dtype="uint8", name="polar_image")
    x = ToUnit(name="to_unit")(image)
    x = PolarShiftedPatches(name="polar_shifted_patches")(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="patch_norm")(x)
    x = layers.Dense(WIDTH, name="patch_embedding")(x)
    x = AddPositions(name="positions")(x)
    for _ in range(DEPTH):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(MLP_UNITS, activation="gelu")(h)
        h = layers.Dense(WIDTH)(h)
        x = layers.Add()([x, h])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = TokenMean(name="token_mean")(x)
    logits = layers.Dense(sum(sizes), dtype="float32", name="answer_logits")(x)
    out = PerQuestionSoftmax(sizes, dtype="float32", name="answers")(logits)
    return keras.Model(image, out, name="polar_encoder")


def make_loss(group_matrix):
    def per_question_ce(y_true, y_pred):
        from keras import ops

        y_true = ops.cast(y_true, "float32")
        p = ops.cast(y_pred, "float32")
        mask = ops.isfinite(y_true)
        t = ops.where(mask, y_true, 0.0)
        cell = -t * ops.log(ops.clip(p, 1e-7, 1.0))
        g = ops.convert_to_tensor(group_matrix)
        asked = ops.cast(ops.matmul(ops.cast(mask, "float32"), g) > 0.5, "float32")
        return ops.sum(cell) / ops.maximum(ops.sum(asked), 1.0)

    return per_question_ce


def rate(done):
    if done < WARMUP:
        return PEAK_LR * max(done, 1e-3) / WARMUP
    return PEAK_LR * 0.5 * (1.0 + np.cos(np.pi * min(1.0, (done - WARMUP) / (1.0 - WARMUP))))


def train(ctx):
    split = ctx.train_split()
    n_rows = len(split)
    order = np.random.default_rng(0).permutation(n_rows)
    targets = np.asarray(split.targets, dtype=np.float32)[order]   # cache row j holds image order[j]
    pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_init_worker, initargs=(split,))

    stop = threading.Event()
    state = {"filled": 0, "error": None}
    cache = np.empty((n_rows, N_RAD, N_ANG, 3), dtype=np.uint8)
    batches = queue.Queue(maxsize=16)

    def filler():
        try:
            pending = deque()
            starts = iter(range(0, n_rows, CHUNK))
            while not stop.is_set():
                while len(pending) < AHEAD:
                    lo = next(starts, None)
                    if lo is None:
                        break
                    pending.append((lo, pool.apply_async(_load_chunk, (order[lo:lo + CHUNK],))))
                if not pending:
                    break
                lo, res = pending.popleft()
                while True:
                    try:
                        arr = res.get(timeout=1.0)
                        break
                    except multiprocessing.TimeoutError:
                        if stop.is_set():
                            return
                cache[lo:lo + len(arr)] = arr
                state["filled"] = lo + len(arr)
        except Exception as exc:  # reported to the training loop
            state["error"] = exc

    def sampler(seed):
        rng = np.random.default_rng(seed)
        try:
            while not stop.is_set():
                n = state["filled"]
                if n < MIN_FILLED:
                    time.sleep(0.05)
                    continue
                idx = np.sort(rng.integers(0, n, BATCH))
                x = roll_views(cache[idx], rng.integers(0, N_ANG, BATCH), rng.random(BATCH) < 0.5)
                item = (x, targets[idx])
                while not stop.is_set():
                    try:
                        batches.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        pass
        except Exception as exc:
            state["error"] = exc

    threads = [threading.Thread(target=filler, daemon=True)]
    threads += [threading.Thread(target=sampler, args=(k + 1,), daemon=True) for k in range(SAMPLERS)]
    for th in threads:
        th.start()

    try:
        import keras

        keras.utils.set_random_seed(0)
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
        sizes = [len(a) for a in ctx.questions.values()]
        group_matrix = np.zeros((sum(sizes), len(sizes)), np.float32)
        lo = 0
        for q, s in enumerate(sizes):
            group_matrix[lo:lo + s, q] = 1.0
            lo += s
        model = build_model(sizes)
        model.compile(optimizer=keras.optimizers.AdamW(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
                      loss=make_loss(group_matrix))

        stop_before = 15 if ctx.train_seconds >= 300 else 5
        while ctx.time_left() > stop_before:
            try:
                x, y = batches.get(timeout=1.0)
            except queue.Empty:
                if state["error"] is not None:
                    raise state["error"]
                continue
            model.optimizer.learning_rate.assign(rate(1.0 - ctx.time_left() / ctx.train_seconds))
            model.reset_metrics()
            logs = model.train_on_batch(x, y, return_dict=True)
            ctx.step(len(x), float(logs["loss"]))
    finally:
        stop.set()
        pool.terminate()
        for th in threads:
            th.join(timeout=2.0)

    n_views = 2 * len(TTA_SHIFTS)
    view_shifts = [s for s in TTA_SHIFTS for _ in (0, 1)]
    view_mirror = [m for _ in TTA_SHIFTS for m in (False, True)]

    def predict(images):
        x = np.stack([polar(im) for im in images])
        n = len(x)
        if n < PREDICT_BATCH:
            x = np.concatenate([x, np.zeros((PREDICT_BATCH - n,) + x.shape[1:], np.uint8)])
        views = [roll_views(x, np.full(PREDICT_BATCH, s), np.full(PREDICT_BATCH, m))
                 for s, m in zip(view_shifts, view_mirror)]
        p = np.asarray(model.predict_on_batch(np.concatenate(views)), dtype=np.float64)
        p = p.reshape(n_views, PREDICT_BATCH, -1).mean(axis=0)[:n]
        return np.clip(p, 0.0, 1.0)

    return {"predict": predict, "model": model}
