"""
Averaging the predictions of several models
===========================================

If two models err in different ways, the mean of their predictions should score lower than either. Six such averages
were computed after the runs had finished. I had seen the test scores by the time I planned them.

Each row shows the members' own test errors and the error of the average. The error is the root mean square error
(RMSE) over vote shares, lower is better. The first two rows average two runs of one
network that differ only in their random seed. The numbers come from ``results/tables/ensemble_algebra.csv`` and
``approaches.csv``; the members are listed there and printed below.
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

ensembles = style.table("ensemble_algebra.csv").query("split == 'full test split'").set_index("ensemble")
approaches = style.table("approaches.csv")
scores = approaches[approaches.order != 11].set_index(["job", "stage"]).test_rmse  # order 11 is post-training
LABELS = {"E4": "CNN search,\ntwo seeds", "E5": "transformer search,\ntwo seeds",
          "E1": "LFM2.5-VL 1.6B,\nSmolVLM 256M, SigLIP 2", "E3": "LFM2.5-VL 1.6B,\nSigLIP 2, CNN search",
          "E6": "CNN search, transformer\nsearch, DINOv3", "E2": "twelve ahead of 2018\non validation"}

members = {}
for name in LABELS:
    keys = [tuple(m.split("/")) for m in ensembles.members[name].split("; ")]
    members[name] = scores.loc[keys]
    print(f"{name}: average {ensembles.rmse_ensemble[name]:.4f}, best member {members[name].min():.4f}")
    print("    " + ", ".join(f"{style.NAMES[job]} ({stage}) {value:.4f}" for (job, stage), value in members[name].items()))

# %%
# A grey dot is one member. The orange diamond is the average of their predictions.

fig, ax = plt.subplots(figsize=(7, 4.4))
for y, name in enumerate(LABELS):
    ax.plot([members[name].min(), members[name].max()], [y, y], color=style.GRID, lw=3)
    ax.plot(members[name], [y] * len(members[name]), "o", color=style.SOFT, ms=6, alpha=0.8)
    value = ensembles.rmse_ensemble[name]
    ax.plot(value, y, "D", color=style.ORANGE, ms=8)
    ax.text(value, y - 0.25, f"{value:.4f}", ha="center", va="bottom", fontsize=8.5, color=style.ORANGE,
            fontweight="bold")
ax.set_yticks(range(len(LABELS)), LABELS.values(), color=style.INK)
ax.set_ylim(len(LABELS) - 0.5, -0.8)
ax.set_xlim(0.168, 0.197)
ax.xaxis.grid(True)
ax.set_xlabel("test RMSE (share of votes, lower is better)")
ax.set_title("Grey: members. Orange: their average")
plt.show()

# %%
# In the fifth row one member already scores lower than the average. The last row takes every first final whose
# validation error was lower than the 2018 network's. The planned comparison sets each average against the member that
# was best on validation data, and its intervals are in ``results/tables/posttraining.csv``. There is more under
# `averaging several runs <../guide/fine-tuning.html#averaging-several-runs>`__.
