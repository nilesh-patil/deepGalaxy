"""
Validation error during the two-hour runs
=========================================

The model at the end of a training run need not be the best one the run produced. Seven two-hour runs, which I planned
after seeing test scores, copied their weights every five minutes, and each copy was scored afterwards. A reading is
that score.

The lines are the root mean square error (RMSE) over vote shares on the validation galaxies, lower is better. The ring
marks the reading that was kept, the one with the lowest error. Each panel also gives the test error of the kept copy
and of the last one. The numbers come from ``results/tables/readings.csv`` and ``later_runs.csv``.

In the two DSPy runs, the instructions of the proposer model had been optimised with the DSPy library. A proposer model
is a language model that writes the candidate training files. That optimisation used most of the same validation
galaxies, so those two validation curves are not independent of the search.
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

readings = style.table("readings.csv").query("stage == 'f_bestval'")
runs = style.table("later_runs.csv").query("stage == 'f_bestval'").set_index("job")
PANELS = {"cnn-search": "CNN search", "cnn-search-repeat": "CNN search, repeat",
          "cnn-search-dspy": "CNN search, DSPy", "enc-dinov3": "DINOv3", "tf-search": "Transformer search",
          "tf-search-repeat": "Transformer, repeat", "tf-search-dspy": "Transformer, DSPy"}
for job, name in PANELS.items():
    r = runs.loc[job]
    print(f"{name:22s} kept at minute {r.kept_minute:5.1f}, test RMSE kept {r.kept_test_rmse:.3f}, "
          f"last {r.last_test_rmse:.3f}")

# %%
# All panels share their axes. The dashed line is the 20 minutes that a run inside the searches was given.

fig, axes = plt.subplots(2, 4, figsize=(7, 4.8), sharex=True, sharey=True)
for ax, (job, name) in zip(axes.flat, PANELS.items()):
    line = readings[readings.job == job].sort_values("minute")
    ax.plot(line.minute, line.val_pool_rmse, color=style.BLUE, lw=1.8)
    best = line.loc[line.val_pool_rmse.idxmin()]
    ax.plot(best.minute, best.val_pool_rmse, "o", color=style.INK, mfc="none", ms=9, mew=1.6)
    ax.axvline(20, color=style.RULE, ls="--", lw=1)
    r = runs.loc[job]
    ax.set_title(f"{name}\ntest {r.kept_test_rmse:.3f} / {r.last_test_rmse:.3f}", fontsize=8.5)
    if line.val_pool_rmse.max() > 0.245:
        height = 0.7 if job == "enc-dinov3" else 0.06  # where the line leaves room
        ax.text(0.96, height, f"peak {line.val_pool_rmse.max():.2f}", transform=ax.transAxes, ha="right",
                fontsize=8.5, color=style.BLUE)
    ax.yaxis.grid(True)
axes[0, 0].set_ylim(0.165, 0.245)
axes[0, 0].set_xticks([0, 60, 120])
axes[1, 3].axis("off")
axes[1, 3].text(0, 0.45, "ring: the kept copy\ndashed: length of\na search run\ntitles: test RMSE,\nkept / last", transform=axes[1, 3].transAxes,
                fontsize=9, color=style.SOFT)
axes[0, 3].tick_params(labelbottom=True)
print(f"highest reading shown off the scale: {readings.val_pool_rmse.max():.2f}")
fig.supxlabel("minutes of training", fontsize=10)
fig.supylabel("validation RMSE (share of votes)", fontsize=10)
plt.show()

# %%
# The kept reading is the lowest of many on the same galaxies that chose it, so its validation value is a little too
# good; the test values in the panels are not affected in that way. Why the searched files trained for too long is in
# :doc:`../guide/searches`.
