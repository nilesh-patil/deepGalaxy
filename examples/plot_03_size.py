"""
Model size against test error
=============================

Every model marked here had the same two hours of training on one GPU. A big model takes longer per image,
so it sees fewer of them in that time. This page asks whether size still pays off under such a budget.

The chart puts parameters against test error, the root mean square error (RMSE) over vote shares, lower is better.
The area of each marker grows with the square root of the number of training images seen. The dashed line is the 2018
network, which trained for longer than two hours. The numbers come from ``results/tables/approaches.csv``. LFM3-VL-2B
is left out because that table does not have it.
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

import gallery_style as style

style.use()

approaches = style.table("approaches.csv")
JOBS = {  # job: stage of its two-hour run, where its name goes (parameters, RMSE), colour
    "smolvlm-256m": ("f", (1.8e8, 0.1718), style.BLUE), "lfm25-vl-450m": ("f", (3.3e8, 0.1827), style.BLUE),
    "qwen35-08b": ("f_second_start", (6.5e8, 0.1738), style.BLUE), "lfm25-vl-16b": ("f", (1.6e9, 0.1715), style.BLUE),
    "qwen35-2b": ("f", (1.4e9, 0.1845), style.BLUE), "smolvlm2-22b": ("f", (4.5e9, 0.1737), style.BLUE),
    "qwen35-4b": ("f", (4.5e9, 0.1828), style.BLUE), "gemma4-e2b": ("f", (4.2e9, 0.1955), style.BLUE),
    "qwen35-9b": ("f", (9e9, 0.1878), style.BLUE), "enc-siglip2": ("f", (4.5e7, 0.1737), style.GREEN),
    "enc-dinov3": ("f", (3.2e7, 0.1943), style.GREEN), "cnn-search": ("f", (2.8e7, 0.1895), style.ORANGE),
    "tf-search": ("f", (1.3e7, 0.2176), style.ORANGE),
}
table = approaches[approaches.order != 11].set_index(["job", "stage"])  # order 11 is post-training
runs = table.loc[[(job, stage) for job, (stage, _, _) in JOBS.items()]]
for (job, _), r in runs.iterrows():
    print(f"{style.NAMES[job]:20s} {r.parameters / 1e6:8.0f}M  RMSE {r.test_rmse:.4f}  {r.images_seen:12,.0f} images")

# %%
# Qwen3.5 0.8B is drawn at its second start, because the first one collapsed to a constant answer.

fig, ax = plt.subplots(figsize=(7, 5))
for (job, stage), r in runs.iterrows():
    _, place, colour = JOBS[job]
    ax.scatter(r.parameters, r.test_rmse, s=r.images_seen ** 0.5 / 8, color=colour, alpha=0.55, lw=0)
    ax.plot(r.parameters, r.test_rmse, ".", color=colour, ms=4)
    ax.annotate(style.NAMES[job], (r.parameters, r.test_rmse), place, ha="center", va="center", fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": style.RULE, "lw": 0.6, "shrinkB": 5})
network = table.test_rmse["baseline", "recomputed_bn_best"]
print(f"2018 network: {table.train_seconds['baseline', 'recomputed_bn_best'] / 3600:.1f} hours of training")
ax.axhline(network, color=style.RULE, ls="--", lw=1)
ax.text(1.4e10, network + 0.0007, f"2018 network {network:.3f}", ha="right", va="bottom", fontweight="bold",
        fontsize=9)
ax.set_xscale("log")
ax.set_xlim(2e6, 1.6e10)
ax.set_ylim(0.168, 0.224)
ax.yaxis.grid(True)
ax.set_xlabel("parameters (log scale)")
ax.set_ylabel("test RMSE (share of votes, lower is better)")
for images in (50_000, 500_000, 50_000_000):
    ax.scatter([], [], s=images ** 0.5 / 8, color=style.RULE, label=f"{images:,}")
ax.legend(title="images seen", loc="upper right", fontsize=8.5, title_fontsize=9, labelspacing=1.6, borderpad=0.8)
for y, (colour, text) in enumerate(((style.BLUE, "vision-language model + head"), (style.GREEN, "image encoder + head"),
                                    (style.ORANGE, "searched network"))):
    ax.text(0.3, 0.96 - 0.06 * y, text, transform=ax.transAxes, color=colour, fontweight="bold", fontsize=9)
plt.show()

# %%
# The chart can't separate size from the amount of training, since the two move together, and most points are a single
# run. The models and what was trained in each are in :doc:`../guide/models` and :doc:`../guide/fine-tuning`.
