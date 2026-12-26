"""
A search, round by round
========================

In the text route the vision-language model answers each question with a letter or a digit, and a search looks for the
prompt, the training and the parsing code around it. Each round a proposer model, which is another language model,
suggests a program. The program is then trained briefly and scored on 300 validation galaxies. I planned this search
after I had seen test scores.

The score is the root mean square error (RMSE) over vote shares, lower is better. The first chart follows the search for
Qwen3.5 2B: every candidate, the ones that failed and why, and the best score so far. The second counts failures over
all models. The numbers come from ``results/tables/program_search.csv`` and ``approaches.csv``.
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

search = style.table("program_search.csv").dropna(subset=["round"])
# The table's short names for why a candidate failed, in plain words.
REASONS = {"harness": "the search's own code failed", "endpoint": "model server or connection failed",
           "trial": "failed its short trial run"}
search["failure"] = search.failure.replace(REASONS)
one = search.query("job == 'qwen35-2b' and variant == 'B'").sort_values("round")
failed, done = one[one.state == "failed"], one[one.state == "done"]
winner = done[done.winner == True].iloc[0]
approaches = style.table("approaches.csv")
final = approaches.query("job == 'qwen35-2b' and stage == 't'").test_rmse.iloc[0]
print(f"{len(one)} candidates, {len(done)} scored, {len(failed)} failed")
print(f"winner: round {winner['round']:.0f}, RMSE {winner.val_rmse:.3f} on {winner.val_n:.0f} galaxies")
print(f"its 2-hour final: test RMSE {final:.3f}")

# %%
# A collapsed candidate gives about the same answer for every galaxy. It has a score and can still be useless.

fig, ax = plt.subplots(figsize=(7, 4.6))
flat = done.val_collapsed == True
ax.plot(done["round"][~flat], done.val_rmse[~flat], "o", color=style.BLUE, ms=6)
ax.plot(done["round"][flat], done.val_rmse[flat], "x", color=style.BLUE, ms=7, mew=1.8)
for r in done[flat].itertuples():
    ax.annotate("collapsed", (r.round, r.val_rmse), (0, 8), textcoords="offset points", ha="center", fontsize=8.5)
best = one.val_rmse.cummin().ffill()
ax.step(one["round"], best, where="post", color=style.INK, lw=1.4)
ax.text(20.3, best.iloc[-1] - 0.004, "best so far", va="top", ha="right", fontsize=9)
for r in failed.itertuples():
    ax.plot(r.round, 0.31, "v", color=style.ORANGE, ms=7)
    ax.text(r.round, 0.306, r.failure, rotation=90, ha="center", va="top", fontsize=8, color=style.ORANGE)
ax.set_xticks([1, 5, 10, 15, 20])
ax.set_xlim(0.3, 20.7)
ax.set_ylim(0.2, 0.318)
ax.yaxis.grid(True)
ax.set_xlabel("round of the search")
ax.set_ylabel("RMSE on 300 validation galaxies")
ax.set_title("Qwen3.5 2B, text route (triangles: failed)")
plt.show()

# %%
# A failed round costs a slot and leaves no score. A second search, for a prompt program, does no training. Over all
# models, the rounds of the two searches failed for these reasons:

counts = search[search.state == "failed"].groupby(["failure", "variant"]).size().unstack(fill_value=0)
counts = counts.loc[counts.sum(axis=1).sort_values().index]
print(counts.rename(columns={"A": "prompt program", "B": "text route"}))

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(counts.index, counts["A"], color=style.BLUE, label="prompt program search")
ax.barh(counts.index, counts["B"], left=counts["A"], color=style.ORANGE, label="text-route search")
for y, total in enumerate(counts.sum(axis=1)):
    ax.text(total + 0.5, y, str(total), va="center", fontsize=9)
ax.tick_params(axis="y", labelcolor=style.INK)
ax.set_xlabel("failed candidates, all models")
ax.legend(loc="lower right", fontsize=9)
plt.show()

# %%
# The scores used to pick a winner come from the same 300 galaxies every round, so the winner's score is no independent
# check. How the searches work is in :doc:`../guide/searches`.
