"""
Error by the number of votes
============================

The volunteers answer up to ten questions about a galaxy, and a question far down the tree may reach only one of them.
The target is then 0 or 1. The charts show how much of the error comes from such answers, and how far a model is from
the best that the votes allow. The error is the root mean square error (RMSE) over vote shares, lower is better. I
planned this analysis after I had seen test scores.

Counting noise sets a floor: with few voters the share they produce is itself uncertain, and no model can predict
which way it will fall. The floor assumes that volunteers vote independently. The numbers come from
``results/tables/noise_floor.csv``, ``noise_floor_by_model.csv`` and ``noise_floor_by_votes.csv``, all on the full
test split.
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

models = style.table("noise_floor_by_model.csv").query("split == 'full test split'").set_index("set")
floor = style.table("noise_floor.csv").query("split == 'full test split' and question == 'all'").set_index("stratum")
groups = {"C1": "1 vote", "C2-9": "2 to 9 votes", "C10+": "10 or more"}
cnn = models.loc["cnn-search-repeat/f_bestval_kept"]  # the searched CNN with the lowest validation error
shown = {"training average": (models.loc["mean predictor/train_answer_means"], style.SOFT),
         "2018 network": (models.loc["baseline/recomputed_bn_best"], style.GREEN), "searched CNN": (cnn, style.BLUE)}

answers = floor.n_cells[list(groups)] / floor.n_cells[list(groups)].sum()
error = [cnn[f"share_sq_error_{g}"] for g in groups]
for (g, name), a, e in zip(groups.items(), answers, error):
    print(f"{name:13s} {a:6.1%} of scored answers, {e:6.1%} of the CNN's squared error")

# %%
# The upper panel compares how many answers each group has with how much of the squared error it holds. The lower one
# gives the error inside each group, with the floor as an upright bar.

fig, (top, low) = plt.subplots(2, 1, figsize=(7, 5.2), height_ratios=[1, 1.25])
for y, values, label, colour in ((-0.19, answers, "share of scored answers", style.RULE),
                                 (0.19, error, "share of the searched CNN's squared error", style.BLUE)):
    for i, v in enumerate(values):
        top.barh(i + y, 100 * v, height=0.36, color=colour, label=label if i == 0 else None)
        top.text(100 * v + 0.6, i + y, f"{v:.1%}", va="center", fontsize=9)
top.set_yticks(range(3), groups.values(), color=style.INK)
top.invert_yaxis()
top.set_xlabel("per cent")
top.set_xlim(0, 62)
top.set_title("Share of the answers and of the error")
fig.legend(*top.get_legend_handles_labels(), loc="outside upper left", ncols=2, fontsize=9)

for i, g in enumerate(groups):
    for k, (name, (row, colour)) in enumerate(shown.items()):
        value, y = row[f"rmse_{g}"], i + 0.26 * (k - 1)
        low.plot(value, y, "o", color=colour, ms=6.5, label=name if i == 0 else None)
        low.text(value + 0.008, y, f"{value:.3f}", va="center", fontsize=8.5, color=colour)
    if g != "C1":  # with one vote the table's lower bound says nothing
        low.plot([floor.F_lo_rmse[g]] * 2, [i - 0.38, i + 0.38], color=style.INK, lw=2.5)
        low.text(floor.F_lo_rmse[g] - 0.008, i, f"floor {floor.F_lo_rmse[g]:.3f}", ha="right", va="center",
                 fontsize=8.5)
low.set_yticks(range(3), groups.values(), color=style.INK)
low.set_ylim(2.5, -0.55)
low.set_xlim(0, 0.43)
low.xaxis.grid(True)
low.set_xlabel("RMSE within the group (share of votes, lower is better)")
low.legend(loc="center left", bbox_to_anchor=(0, 0.66), fontsize=9)
plt.show()

# %%
# A finer split of the votes shows the same thing as a curve. Here the line is the lowest error that any stored set of
# predictions reaches in each bin. It was picked on the test split, so read it as a little flattering.

fine = style.table("noise_floor_by_votes.csv").query("split == 'full test split' and question == 'all'")
fig, ax = plt.subplots(figsize=(7, 3.6))
x = range(len(fine))
ax.plot(x, fine.best_set_mse ** 0.5, "o-", color=style.BLUE)
ax.plot(x, fine.F_lo ** 0.5, "o--", color=style.INK)
ax.text(1.15, fine.best_set_mse.iloc[1] ** 0.5 + 0.015, "lowest of any stored model", color=style.BLUE)
ax.text(0.75, 0.105, "counting-noise floor")
ax.set_xticks(x, fine.n_bin)
ax.set_ylim(0, 0.38)
ax.yaxis.grid(True)
ax.set_xlabel("votes on the question")
ax.set_ylabel("RMSE (share of votes)")
plt.show()

# %%
# How the score is defined, and where the floor comes from, is in :doc:`../guide/score`.
