"""Training file for the open model search. This first version is the baseline: the 2018 DenseNet
port with its 2018 image pipeline. Everything in this file may be changed.

Interface (fixed): IDEA, CATEGORY, and train(ctx) returning {"predict": ..., "model": ...}.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import torch
from skimage.exposure import equalize_adapthist
from skimage.transform import resize, rotate

from baseline.densenet_port import get_densenet

IDEA = "starting point: the 2018 DenseNet port as the baseline runs it (75 px input, MSE, Adam 1e-3, dropout averaging)"
CATEGORY = "architecture"

BATCH = 64
LR = 1e-3
INPUT = 75          # pixels after the resize
SPREAD = 125        # half-width of the central crop taken from the 424 px image
PREDICT_PASSES = 50  # dropout stays on at prediction time; the prediction is the mean of this many passes
WORKERS = 7


def preprocess(img, train, rng=None):
    """Central 250 px crop -> 75 px -> adaptive histogram equalisation (+ flips and a 0-45 degree rotation)."""
    x = np.asarray(img)
    c = x.shape[0] // 2
    x = x[c - SPREAD:c + SPREAD, c - SPREAD:c + SPREAD, :]
    x = resize(x, (INPUT, INPUT))
    x = equalize_adapthist(x)
    if train:
        state = int(rng.integers(0, 4))
        if state in (1, 3):
            x = np.fliplr(x)
        if state in (2, 3):
            x = np.flipud(x)
        x = rotate(x, int(rng.integers(0, 45)), mode="reflect")
    return np.ascontiguousarray(x, dtype=np.float32)


class TrainImages(torch.utils.data.Dataset):
    def __init__(self, split):
        self.split = split

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        rng = np.random.default_rng([i, int.from_bytes(os.urandom(4), "little")])
        return preprocess(self.split.image(i), True, rng), self.split.targets[i]


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    mask = torch.isfinite(y_true)
    diff = (y_pred - torch.where(mask, y_true, torch.zeros_like(y_true))) * mask
    return (diff ** 2).sum() / mask.sum().clamp(min=1)


def train(ctx):
    keras.utils.set_random_seed(0)
    model = get_densenet()  # a Keras model on the PyTorch backend: 30 sigmoid outputs
    model.cuda()
    opt = keras.optimizers.Adam(learning_rate=LR)
    loader = torch.utils.data.DataLoader(TrainImages(ctx.train_split()), batch_size=BATCH, shuffle=True, drop_last=True,
                                         num_workers=WORKERS, persistent_workers=True, prefetch_factor=8)
    done = False
    while not done:
        for x, y in loader:
            if ctx.time_left() < 5:
                done = True
                break
            x, y = x.cuda(), y.cuda()
            model.zero_grad()
            pred = model(x, training=True)
            mse = masked_mse(y, pred)
            loss = mse + sum(model.losses)  # the L2 penalties on weights
            loss.backward()
            with torch.no_grad():
                opt.apply([v.value.grad for v in model.trainable_weights], model.trainable_weights)
            ctx.step(x.shape[0], float(mse))
    del loader

    def predict(images):
        x = torch.from_numpy(np.stack([preprocess(im, False) for im in images])).cuda()
        with torch.no_grad():
            return torch.stack([model(x, training=False) for _ in range(PREDICT_PASSES)]).mean(0).float().cpu().numpy()

    return {"predict": predict, "model": model}
