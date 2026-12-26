"""
Shared mistakes
===============

A CNN from 2018, an image encoder and a vision-language model have little in common inside. If they still miss the
same galaxies in the same direction, the cause is likely to be one they share, in the pictures or in the votes.

The first chart is the correlation of the errors (prediction minus vote share) between pairs of models, read from
``results/tables/residual_correlation.csv``. The mean error is not removed first, so a bias that two models share
counts as well. The second is the correlation of the predictions themselves, computed
here from the arrays in ``results/predictions/``, which needs no labels. Both use the full test split. I planned the
comparison of errors after seeing test scores.
"""

# %%

# sphinx_gallery_start_ignore
import sys
from pathlib import Path

# The repository root, found from this file, or from the working folder during the site build.
START = Path(globals().get("__file__", "here")).resolve()
ROOT = next(p for p in START.parents if (p / "results" / "tables").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "examples" / "_shared")]
# sphinx_gallery_end_ignore
import matplotlib.pyplot as plt
import numpy as np

import gallery_style as style
from search import predictions

style.use()

MODELS = {"baseline/recomputed_bn_best": "2018 network", "cnn-search/f": "CNN search",
          "tf-search/f": "Transformer search", "enc-siglip2/f": "SigLIP 2", "enc-dinov3/f": "DINOv3",
          "lfm25-vl-16b/f": "LFM2.5-VL 1.6B", "smolvlm-256m/f": "SmolVLM 256M", "qwen35-9b/f": "Qwen3.5 9B"}
table = style.table("residual_correlation.csv").set_index(["set_a", "set_b"]).corr_raw
errors = np.eye(len(MODELS))
for i, a in enumerate(MODELS):
    for j, b in enumerate(MODELS):
        if i != j:
            errors[i, j] = table[(a, b)] if (a, b) in table.index else table[(b, a)]


def heatmap(values, title):
    """A square of correlations with the number written in each cell."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(values, cmap="Blues", vmin=0.4, vmax=1)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.75 else style.INK)
    ax.set_xticks(range(len(MODELS)), MODELS.values(), rotation=35, ha="right", color=style.INK)
    ax.set_yticks(range(len(MODELS)), MODELS.values(), color=style.INK)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    plt.show()


off = ~np.eye(len(MODELS), dtype=bool)
print(f"error correlation between {errors[off].min():.2f} and {errors[off].max():.2f}")
heatmap(errors, "Correlation of the errors")

# %%
# For the predictions I correlate the two models answer by answer over the galaxies, then average the 30 values.
# Without that split, the difference between common and rare answers would push every pair close to 1.
# ``predictions.load`` gives one row per galaxy and one column per answer.

arrays = [predictions.load(*key.split("/"), "test") for key in MODELS]
centred = [(p - p.mean(axis=0)) / p.std(axis=0) for p in arrays]
same = np.array([[np.mean(a * b) for b in centred] for a in centred])
print(f"prediction correlation between {same[off].min():.2f} and {same[off].max():.2f}")
heatmap(same, "Correlation of the predictions, per answer")

# %%
# Part of the shared error is counting noise: every model is measured against the same volunteers. The table also has a
# version with an estimate of that noise taken out, in its ``rho_star`` columns. What happens when predictions are
# combined is under `averaging several runs <../guide/fine-tuning.html#averaging-several-runs>`__.
