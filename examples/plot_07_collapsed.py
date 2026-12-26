"""
What a collapsed model looks like
=================================

A score near 0.277 on this task can mean that a model learned nothing about single galaxies. It answers the same 30
numbers whatever the picture shows. I call that collapsed. The score is the root mean square error (RMSE) over vote
shares, and lower is better.

Qwen3.5 0.8B gives a clean example. The first start of its two-hour run collapsed, and a second start of the same run
worked. Both sets of test predictions are stored in ``results/predictions/qwen35-08b/``; the scores come from
``results/tables/approaches.csv``.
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

# A run counts as collapsed when its error is within 0.002 of what its own average answer, given to every galaxy, would
# score. The tables judge this on a subset of the test split, so both numbers are printed for that subset.

scores = style.table("approaches.csv").query("job == 'qwen35-08b' and order != 11").set_index("stage")
runs = {"first start": ("f", style.ORANGE), "second start": ("f_second_start", style.BLUE)}
loaded = {name: predictions.load("qwen35-08b", stage, "test") for name, (stage, _) in runs.items()}
for name, (stage, _) in runs.items():
    r = scores.loc[stage]
    print(f"{name}: test RMSE {r.test_rmse:.3f}. On the 2,000 test-subset galaxies {r.test_subset_rmse:.4f}, "
          f"its own average answer {r.constant_answer_rmse:.4f}")

# %%
# The first chart is the predicted share of votes for "smooth", the first answer of the first question, over all test
# galaxies. The second is the standard deviation of each of the 30 predicted shares from galaxy to galaxy.

fig, (hist, spread) = plt.subplots(2, 1, figsize=(7, 5.2))
for name, (_, colour) in runs.items():
    hist.hist(loaded[name][:, 0], bins=np.linspace(0, 1, 101), color=colour)
hist.set_yscale("log")
value = loaded["first start"][:, 0].mean()
hist.annotate(f"first start: every galaxy\ngets about {value:.2f}", (value - 0.008, 9e3), (0.02, 6e3),
              color=style.ORANGE, fontweight="bold", arrowprops={"arrowstyle": "->", "color": style.ORANGE})
hist.text(0.02, 7e2, "second start", color=style.BLUE, fontweight="bold")
hist.set_ylim(top=4e4)
hist.set_xlabel('predicted share of votes for "smooth"')
hist.set_ylabel("galaxies (log scale)")
hist.set_title('Predicted share for "smooth"')

answers = np.arange(30)
for k, (name, (_, colour)) in enumerate(runs.items()):
    spread.bar(answers + 0.4 * k - 0.2, loaded[name].std(axis=0), width=0.4, color=colour, label=name)
largest = loaded["first start"].std(axis=0).max()
print(f"largest standard deviation of any answer at the first start: {largest:.2g}")
spread.text(0, 0.37, f"first start: {largest:.1g} at most, too small to see", color=style.ORANGE, fontsize=9)
spread.set_xticks([0, 9, 19, 29], ["1", "10", "20", "30"])
spread.set_ylim(0, 0.42)
spread.set_xlabel("answer (1 to 30, in the scorer's order)")
spread.set_ylabel("standard deviation\n(share of votes)")
spread.legend(loc="upper right", fontsize=9)
plt.show()

# %%
# A check that needs no labels is therefore enough to catch this: look at how much the predictions vary. The tables
# compare each score with that of the run's own average answer, explained in :doc:`../guide/score`.
