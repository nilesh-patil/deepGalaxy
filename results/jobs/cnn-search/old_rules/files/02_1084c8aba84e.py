"""Training file for the open model search.

This version replaces the from-scratch 2018 DenseNet and its slow 75 px CLAHE pipeline with a
torchvision ResNet-50 pretrained on ImageNet. Images get a cheap PIL pipeline (reduced-scale JPEG
decode when available, central crop, resize to 160 px, random rotation and flip) and the model
trains with bf16 autocast. The masked-MSE objective and the sigmoid outputs stay the same.

Interface (fixed): IDEA, CATEGORY, and train(ctx) returning {"predict": ..., "model": ...}.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

IDEA = "ImageNet-pretrained ResNet-50 at 160 px with a fast PIL pipeline and bf16, replacing the scratch 75 px DenseNet (same masked MSE)"
CATEGORY = "architecture"

BATCH = 64
LR = 6e-4
WD = 1e-4
INPUT = 160          # pixels fed to the network
CROP = 240           # side of the central crop taken from the 424 px image
WORKERS = 8
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255.0
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255.0


def load(img, train, rng=None):
    """Central crop -> INPUT px uint8 HWC array (+ random rotation and flip when training)."""
    try:
        img.draft("RGB", (212, 212))  # decode at half scale if still an undecoded jpeg
    except Exception:
        pass
    img = img.convert("RGB")
    w, h = img.size
    s = w / 424.0
    half = CROP * s / 2.0
    cx, cy = w / 2.0, h / 2.0
    if train:
        # rotate about the centre on a slightly larger crop so the corners stay filled
        big = half * 1.42
        box = (int(cx - big), int(cy - big), int(cx + big), int(cy + big))
        img = img.crop(box)
        img = img.rotate(float(rng.uniform(0, 360)), resample=Image.BILINEAR)
        bw = img.size[0]
        c = bw / 2.0
        img = img.crop((int(c - half), int(c - half), int(c + half), int(c + half)))
    else:
        img = img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    img = img.resize((INPUT, INPUT), Image.BILINEAR)
    if train and rng.integers(0, 2):
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


class TrainImages(torch.utils.data.Dataset):
    def __init__(self, split):
        self.split = split
        self.targets = np.asarray(split.targets, dtype=np.float32)

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        rng = np.random.default_rng([i, int.from_bytes(os.urandom(4), "little")])
        x = load(self.split.image(i), True, rng)
        return torch.from_numpy(x), torch.from_numpy(self.targets[i])


def masked_mse(y_true, y_pred):
    """Mean squared error over the cells that have a target (an unasked question has none)."""
    mask = torch.isfinite(y_true)
    diff = (y_pred - torch.where(mask, y_true, torch.zeros_like(y_true))) * mask
    return (diff ** 2).sum() / mask.sum().clamp(min=1)


def build_model(answer_means):
    try:
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    except Exception:
        net = torchvision.models.resnet50(weights=None)
    head = nn.Linear(net.fc.in_features, 30)
    nn.init.normal_(head.weight, std=0.01)
    m = np.clip(np.asarray(answer_means, dtype=np.float64), 1e-3, 1 - 1e-3)
    with torch.no_grad():
        head.bias.copy_(torch.tensor(np.log(m / (1 - m)), dtype=torch.float32))
    net.fc = nn.Sequential(nn.Dropout(0.2), head)
    return net


def to_input(x_uint8, device):
    x = x_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    x = (x - MEAN.to(device)) / STD.to(device)
    return x.contiguous(memory_format=torch.channels_last)


def train(ctx):
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"

    model = build_model(ctx.answer_means).to(device).to(memory_format=torch.channels_last)
    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body_params, "lr": LR}, {"params": head_params, "lr": LR * 3}],
                            lr=LR, weight_decay=WD)
    base_lrs = [g["lr"] for g in opt.param_groups]

    loader = torch.utils.data.DataLoader(TrainImages(ctx.train_split()), batch_size=BATCH, shuffle=True,
                                         drop_last=True, num_workers=WORKERS, persistent_workers=True,
                                         prefetch_factor=6, pin_memory=True)

    margin = 12.0
    t_total = max(ctx.time_left() - margin, 1.0)
    t_start_left = ctx.time_left()
    warm = min(0.05 * t_total, 60.0)

    model.train()
    done = False
    while not done:
        for xb, yb in loader:
            left = ctx.time_left()
            if left < margin:
                done = True
                break
            elapsed = t_start_left - left
            frac = min(elapsed / t_total, 1.0)
            scale = min(1.0, (elapsed + 1.0) / max(warm, 1.0)) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * scale

            x = to_input(xb, device)
            y = yb.to(device, non_blocking=True)
            # random 90-degree rotation of the whole batch (free on GPU)
            k = int(torch.randint(0, 4, (1,)))
            if k:
                x = torch.rot90(x, k, dims=(2, 3))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            pred = torch.sigmoid(logits.float())
            loss = masked_mse(y, pred)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ctx.step(x.shape[0], float(loss))
    del loader

    model.eval()

    def predict(images):
        x = torch.from_numpy(np.stack([load(im, False) for im in images]))
        x = to_input(x, device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = torch.sigmoid(model(x).float())
        return np.clip(out.float().cpu().numpy(), 0.0, 1.0)

    return {"predict": predict, "model": model}