# A first look

This page reads a results table, draws it, and loads the stored predictions of two models. It needs neither a graphics
card nor the Galaxy Zoo labels.

Plotting needs matplotlib, which is in the environment of this website. Start Python with it in the folder of the
repository:

```bash
pixi run --manifest-path docs/pixi.toml --frozen python
```

## A table

The results are 75 CSV files in `results/tables/`. One of them, `approaches.csv`, has a row for every stage of every
model except LFM3-VL-2B, which came later and has tables of its own. Stage `f` is the first 2-hour training run. In the
`order` column, 9 is the image encoders and 10 is the vision-language models. The column `test_rmse` is the root mean
square error on the test split, where lower is better.

```python
import pandas as pd
import matplotlib.pyplot as plt

table = pd.read_csv("results/tables/approaches.csv")
runs = table[(table.stage == "f") & table["order"].isin([9, 10])]
runs = runs.sort_values("test_rmse")
network = table[table.stage == "recomputed_bn_best"].test_rmse.iloc[0]
print(runs[["job", "test_rmse"]].round(4).to_string(index=False))
print("2018 network", round(network, 4))
```

```text
          job  test_rmse
  enc-siglip2     0.1758
 lfm25-vl-16b     0.1765
 smolvlm-256m     0.1767
    qwen35-2b     0.1790
lfm25-vl-450m     0.1791
 smolvlm2-22b     0.1791
    qwen35-4b     0.1796
    qwen35-9b     0.1844
   enc-dinov3     0.1936
   gemma4-e2b     0.1940
   qwen35-08b     0.2771
2018 network 0.198
```

This draws the same numbers as a plot:

```python
plt.figure(figsize=(6, 3.6))
plt.plot(runs.test_rmse, runs.job, "o")
plt.axvline(network, linestyle="--", color="grey")
plt.xlabel("test error (RMSE), lower is better")
plt.tight_layout()
plt.savefig("first-look.png", dpi=150)
```

:::{image} first-look.png
:alt: Dot plot of the test error of eleven models after two hours of training. Ten lie between 0.176 and 0.194, left of a dashed line for the 2018 network at 0.198. qwen35-08b is far to the right at 0.277.
:width: 560px
:::

The dashed line is the 2018 network. The dot on the far right is Qwen3.5 0.8B, which
[learned nothing on its first start](../guide/fine-tuning.md#the-start-that-collapsed). Its second start is stage
`f_second_start` in the same table, at 0.1780.

## The stored predictions

Behind most scores there is a file with 30 predicted vote shares per galaxy, in `results/predictions/<job>/`. Those
numbers are the shares of volunteers' votes across the ten questions about each galaxy. The function `load` takes the
job, the stage and the split. The names are in the [glossary](../reference/glossary.md).

```python
from search import predictions
from vlm.data import ANSWER_KEYS

new = predictions.load("enc-siglip2", "f", "test")
old = predictions.load("baseline", "recomputed_bn_best", "test")
print(new.shape, predictions.ids("test")[0])

for i, (question, answer) in enumerate(ANSWER_KEYS[:9]):
    print(f"{question:20} {answer:17} {new[0, i]:.2f}  {old[0, i]:.2f}")
```

```text
(18797, 30) 587722981742346376.jpg
smooth-or-featured   smooth            0.07  0.26
smooth-or-featured   featured-or-disk  0.92  0.71
smooth-or-featured   artifact          0.01  0.03
disk-edge-on         yes               0.02  0.05
disk-edge-on         no                0.98  0.95
has-spiral-arms      yes               0.98  0.67
has-spiral-arms      no                0.02  0.33
bar                  yes               0.35  0.32
bar                  no                0.65  0.68
```

These are the first nine answers for the first test galaxy, from SigLIP 2 on the left and the 2018 network on the right.
The volunteers' votes are not in these files. They come with the labels, which [the next page](rebuild.md) downloads.

The [example gallery](../gallery/index.rst) has ten longer scripts of this kind.
