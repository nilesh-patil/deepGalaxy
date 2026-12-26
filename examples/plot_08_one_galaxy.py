"""
One galaxy, the votes and two models
====================================

The score, the root mean square error (RMSE) over vote shares where lower is better, is an average over many galaxies. This page
looks at single ones: the volunteers' vote shares stand next to the predictions of the 2018 network and of LFM2.5-VL 1.6B with a regression head.

These galaxies are not typical. They were chosen because the two models disagree on them: the one where the newer
model's error is furthest below the old network's, and the one where it is furthest above. I picked them this way after
the test scores were known. The numbers come from
``results/tables/ladder_examples.csv`` and ``ladder_examples_questions.csv``.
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

style.use()


def pick(name, direction):
    """The first row of each direction for LFM2.5-VL 1.6B."""
    rows = style.table(name)
    return rows[(rows.rung == "fine_tuned") & (rows.kind == "all") & (rows.job == "lfm25-vl-16b")
                & (rows.direction == direction) & (rows["rank"] == 1)]


def draw(direction, title):
    galaxy = pick("ladder_examples.csv", direction).iloc[0]
    rows = pick("ladder_examples_questions.csv", direction)
    rows = rows[rows.is_scored == True].reset_index(drop=True)
    labels = [f"{r.answer.replace('-', ' ')}" for r in rows.itertuples()]
    print(f"galaxy {galaxy.galaxy_id.removesuffix('.jpg')}, {galaxy.n_volunteers} volunteers")
    print(f"mean squared error: LFM2.5-VL {galaxy.error_rep:.3f}, 2018 network {galaxy.error_2018:.3f}")

    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.24 * len(rows) + 0.2 * rows.question.nunique()))
    y, question, ticks = 0.0, None, []
    for r in rows.itertuples():
        if r.question != question:  # a heading with the number of votes, before each question
            question = r.question
            ax.text(0, y, f"{question.replace('-', ' ')}  (votes: {r.question_votes})", va="center", fontweight="bold",
                    fontsize=8.5)
            y += 1
        ax.barh(y, r.vol_fraction, height=0.7, color=style.GRID)
        ax.plot(r.pred_2018, y, "s", color=style.GREEN, ms=5)
        ax.plot(r.pred_rep, y, "o", color=style.BLUE, ms=5.5)
        ticks.append(y)
        y += 1
    ax.set_yticks(ticks, labels, color=style.INK, fontsize=8.5)
    ax.set_ylim(y - 0.4, -0.8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("share of the votes on the question")
    ax.set_title(title)
    ax.barh(np.nan, 0, color=style.GRID, label="volunteers")
    ax.plot([], [], "o", color=style.BLUE, label="LFM2.5-VL 1.6B")
    ax.plot([], [], "s", color=style.GREEN, label="2018 network")
    fig.legend(loc="outside upper left", ncols=3, fontsize=9)
    plt.show()


draw("better_than_2018", "LFM2.5-VL 1.6B closer to the votes")

# %%
# And the other direction.

draw("worse_than_2018", "LFM2.5-VL 1.6B further from the votes")

# %%
# Two galaxies picked this way say nothing about which model is better; the test error over all galaxies does. What the
# questions are and how the tree works is in :doc:`../guide/task`.
