# Score a trained model

The trained weights are in the repository, in Git LFS, and a clone leaves them out. This page fetches the weights of one
model and runs it on the 18,797 test galaxies. You need Linux, an NVIDIA graphics card (GPU) with a driver recent enough
for CUDA 13, and [Git LFS](https://git-lfs.com).

:::{note}
I put the scoring commands together from the scripts' arguments and have not run them against the `weights/` folder.
:::

Fetch the labels and pictures first, if you haven't: `pixi run --frozen fetch-data`, about 2.5 GB.

## Fetch and score

Please take only the model you need. The downloads count against a small monthly limit. Test errors below are root mean
square error, where lower is better.

::::{tab-set}

:::{tab-item} Qwen3.5 0.8B

This vision-language model uses a regression head, and its weights take 156 MB. It is the second start of its 2-hour
run, the one that learned.

```bash
git lfs pull --exclude "" --include "weights/qwen35-08b/f_second_start/**"
pixi run --frozen -e vlm evaluate --model qwen3.5-0.8b \
    --run weights/qwen35-08b/f_second_start --split test --out runs/w/q08b
```

The recorded test error is 0.1780. The recorded pass took 467 seconds on an NVIDIA L4.
:::

:::{tab-item} SigLIP 2

This image encoder uses the same head, and its weights take 229 MB.

```bash
git lfs pull --exclude "" --include "weights/enc-siglip2/f/**"
pixi run --frozen -e jax encoder-evaluate --model siglip2-base \
    --run weights/enc-siglip2/f --split test --out runs/w/siglip2
```

The recorded test error is 0.1758. The recorded pass took 124 seconds on an NVIDIA L4.
:::

:::{tab-item} The 2018 network

The retrained DenseNet takes 24 MB.

```bash
git lfs pull --exclude "" --include "weights/baseline/best.weights.h5"
pixi run --frozen -e vlm baseline-rescore \
    --weights weights/baseline/best.weights.h5 --recalibrate 30 \
    --splits test --out runs/w/baseline
```

`--recalibrate 30` computes the batch-norm statistics again from 30 batches of training images. The recorded test error
with it is 0.1980.
:::

::::

The first `pixi` command in a new environment installs it. Qwen3.5 0.8B and SigLIP 2 also download their base models
from their publishers.

## What comes out

Each command prints the error, `rmse`, in a line of JSON at the end. The output folder gets a `record.json` with the
settings and package versions. For the first two models it also writes `predictions.jsonl` with the 30 shares for each
galaxy. For the 2018 network it writes an array, `test_pred.npy`.

To try the first two on fewer galaxies, use `--split val --n 300`. That is the validation set the searches used to pick
winners. The recorded errors there are 0.1799 for Qwen3.5 0.8B and 0.1786 for SigLIP 2.

## Checking the files

Replace the path in quotes with the model you fetched:

```bash
cd weights
grep "qwen35-08b/f_second_start/" SHA256SUMS | sha256sum -c
```

It says `OK` for each file, or `FAILED` for a file that has not been fetched.

[The weights page](../reference/weights.md) says what else is there and under which terms.

Next: [train a run again](train-again.md).
