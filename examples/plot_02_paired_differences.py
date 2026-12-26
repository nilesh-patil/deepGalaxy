"""
Paired differences between neighbouring scores
==============================================

Several of the two-hour training runs end within a few thousandths of each other. All of them were scored on the same
galaxies, so their difference can be measured galaxy by galaxy and resampled: draw the test galaxies again with
replacement, many times, and see where the difference lands.

Each row compares one model with the next one down the ranking, from the best of the first finals to the 2018 network.
The score is the root mean square error (RMSE) over vote shares, lower is better, and the bar is the 95% interval of
the difference. The numbers come from ``results/tables/bootstrap_adjacent.csv`` and ``approaches.csv``.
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

rows = style.table("bootstrap_adjacent.csv").query("comparison == 'adjacent'").sort_values("rank_a")
last = rows.index[rows.job_b == "baseline"][0]  # stop at the first comparison with the 2018 network
rows = rows.loc[:last]
touching = rows[rows.interval_excludes_zero == False]
print(f"{len(rows)} comparisons, {len(touching)} of the intervals include zero, "
      f"{rows.n_resamples.iloc[0]:,} resamples each")

# %%
# A negative difference means that the first model of the pair has the lower error. The models above the last row had
# two hours of training each. The 2018 network in the last row trained for longer:

approaches = style.table("approaches.csv").query("order != 11")  # order 11 is post-training
network = approaches[(approaches.job == "baseline") & (approaches.stage == "recomputed_bn_best")]
print(f"2018 network: {network.train_seconds.iloc[0] / 3600:.1f} hours of training")

# %%
# The chart has one row per pair.

labels = [f"{style.NAMES[r.job_a]} vs {style.NAMES[r.job_b]}" for r in rows.itertuples()]
fig, ax = plt.subplots(figsize=(7, 5))
for y, r in enumerate(rows.itertuples()):
    colour = style.ORANGE if r.Index in touching.index else style.BLUE
    ax.plot([r.low, r.high], [y, y], color=colour, lw=6, solid_capstyle="butt")
    ax.plot(r.delta, y, "o", color=colour, mfc="white", ms=8, mew=2)
    ax.text(r.low - 0.00015, y, f"{r.delta:+.5f}", ha="right", va="center", fontsize=8.5)
ax.axvline(0, color=style.INK, lw=1)
ax.set_yticks(range(len(rows)), labels, color=style.INK, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(rows.low.min() - 0.0017, 0.0006)
ax.xaxis.grid(True)
ax.set_xlabel("difference in test RMSE, first minus second (share of votes)")
ax.set_title("Orange: the interval includes zero")
plt.show()

# %%
# The interval covers one thing only, which galaxies happened to be in the test split. It says nothing about training
# the same model again, and that can move a score much further. DINOv3 is the clearest case here, with the same config
# trained twice:

twice = approaches[(approaches.job == "enc-dinov3") & approaches.stage.isin(["f", "f_bestval_kept"])]
for r in twice.itertuples():
    print(f"DINOv3, {r.stage:15s} {r.test_rmse:.3f}")

# %%
# More on what can be compared with what is in :doc:`../guide/comparing-runs`.
