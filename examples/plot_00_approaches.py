"""
Every approach against the 2018 network
=======================================

This page puts every way I tried of getting vote shares out of a galaxy picture next to the CNN I trained in 2018.
The score is the test error, the root mean square error (RMSE) over the vote shares. Lower is better.

Each mark is one model or one run, scored on the whole test split. Two dashed lines give the scales: the 2018 network,
and a script that answers the training average for every galaxy. The numbers come from
``results/tables/approaches.csv``, ``lfm3_ladder.csv`` and ``lfm3_pairs.csv``.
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
lfm3 = style.table("lfm3_ladder.csv").query("split == 'full test'").set_index("row")
pairs = style.table("lfm3_pairs.csv").query("reference == 'mean predictor' and split == 'full test'")
network = approaches.query("job == 'baseline' and stage == 'recomputed_bn_best'").test_rmse.iloc[0]
average = pairs.rmse_reference.iloc[0]
print(f"2018 network {network:.3f}, training average {average:.3f}, {pairs.n_galaxies.iloc[0]:,} test galaxies")

# %%
# The rows of the chart are the ``order`` column of the table. In the text route the model answers each question with a
# letter or a digit, and the score comes from the probabilities of those. I leave out the last copy of each run that was
# scored twice, and the runs on the shared image loader. Those are in the chart of readings, the validation scores taken
# during training, on :doc:`../guide/searches`.

ROWS = {1: ("Plain prompt", "rung 1"), 2: ("Optimised prompt", "rung 2"), 3: ("Searched program", "rung 3"),
        4: ("Prompt on an adapter", "rung 4"), 5: ("Text route", "rung 5"), 10: ("Regression head", "rung 7 seed 0"),
        9: ("Image encoder + head", None), 7: ("Transformer search", None), 8: ("CNN search", None)}
kept = approaches[approaches.test_rmse.notna() & ~approaches.stage.str.startswith("shared_")
                  & ~approaches.stage.str.endswith("_last")]

# %%
# A filled dot belongs to the first comparison. A ring was decided on after I had seen test scores. A cross had
# collapsed: its error was within 0.002 of what its own average answer, given to every galaxy, would score. LFM3-VL-2B
# was run after the other models. It is drawn as an orange diamond, or as an orange cross where it had collapsed.

fig, ax = plt.subplots(figsize=(7, 5))
for y, (order, (label, rung)) in enumerate(ROWS.items()):
    marks = [(r.test_rmse, "x" if r.collapsed_to_constant == True else "o", style.BLUE,
              r.decided_after_test_scores_seen == "yes") for r in kept[kept.order == order].itertuples()]
    if rung:
        marks.append((lfm3.rmse[rung], "x" if lfm3.collapsed[rung] == True else "D", style.ORANGE, True))
    taken = []
    for value, marker, colour, hollow in sorted(marks):
        offset = next(o for o in (0, -0.17, 0.17, -0.34, 0.34, -0.48, 0.48)
                      if all(abs(value - v) > 0.003 or o != p for v, p in taken))
        taken.append((value, offset))
        face = "white" if hollow and marker != "x" else colour
        ax.plot(value, y + offset, marker, color=colour, mfc=face, ms=5.5, mew=1.3)

for value, text in ((network, f"2018 network\n{network:.3f}"), (average, f"training average\n{average:.3f}")):
    ax.axvline(value, color=style.RULE, ls="--", lw=1)
    ax.text(value, -0.95, text, ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.set_yticks(range(len(ROWS)), [label for label, _ in ROWS.values()], color=style.INK)
ax.set_ylim(len(ROWS) - 0.4, -0.8)
ax.set_xlim(0.16, 0.415)
ax.set_xlabel("test RMSE of the vote shares (share of votes, lower is better)")
ax.xaxis.grid(True)
for marker, face, colour, text in (("o", style.BLUE, style.BLUE, "first comparison"),
                                   ("o", "white", style.BLUE, "decided after seeing test scores"),
                                   ("x", style.BLUE, style.BLUE, "collapsed"),
                                   ("D", "white", style.ORANGE, "LFM3-VL-2B")):
    ax.plot([], [], marker, color=colour, mfc=face, mew=1.3, ls="", label=text)
fig.legend(loc="outside upper left", ncols=4, fontsize=8.5, handletextpad=0.2, columnspacing=1)
plt.show()

# %%
# Most of these models were trained once, so two marks very close together could swap places in another run. What each
# approach does is described in :doc:`../guide/models`, and how to read two close scores in
# :doc:`../guide/comparing-runs`.
