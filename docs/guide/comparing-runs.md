# Comparing runs

Many scores on this site lie within 0.002 of each other. This page is about how much such a difference means: what
happens when the same thing is trained twice, how sure one can be on 18,797 test galaxies, and what none of the numbers
can show.

## A second run of the same recipe

I set up a new machine from nothing and trained two of the recorded 2-hour runs again. Nothing was tuned to make them
agree. Test error (RMSE) on the full test split, lower is better:

| run | recorded | again | difference |
|---|---:|---:|---:|
| SmolVLM 256M with a head | 0.176679 | 0.176766 | +0.000087 |
| CNN of the first search, first 2-hour run | 0.185384 | 0.185187 | -0.000197 |

Two reruns that agree do not say how far a third could land. Four cases in the records are much further apart:

* DINOv3 was trained twice for two hours with the same settings and scored 0.1936 and 0.1749. I planned the second run
  after seeing the first score.
* Qwen3.5 0.8B was started twice with the same seed. The first start collapsed at 0.2771, the second reached 0.1780.
* The 20-minute text run of SmolVLM 256M gave 0.357 on a second machine and 0.360 on the first, on 300 validation
  galaxies. The recorded prompt on that new adapter gave 0.344 in place of 0.311, because many more values could not be
  read. The prompt had been written for the old adapter.
* The searched program for Qwen3.5 2B was scored twice on the same 300 galaxies, with no training in between. The two
  scores differ by 0.0028. Most other programs that were scored twice moved by less than 0.0001.

Runs differ because the budget is set by the clock, so the number of steps varies a little, and because the random
changes to the training pictures and the arithmetic on the graphics card do not repeat exactly.

## The paired bootstrap

The intervals on this site come from resampling the test galaxies. I draw 18,797 galaxies from the test split with
replacement, compute the error of both models on that draw, and take the difference. After 10,000 draws the middle 95%
of the differences is the interval. (The tables of the error analyses use 2,000.) Both models are scored on the same
draw each time, so a hard galaxy counts against both. That makes the interval much narrower than the one for a single
model.

As an example, SigLIP 2 scores 0.1758 and LFM2.5-VL 1.6B 0.1765. The difference is -0.0007 with an interval from -0.0009
to -0.0004. Another set of galaxies of the same kind would very likely give the same order for these two trained models.
The next pair, LFM2.5-VL 1.6B and SmolVLM 256M, can't be told apart: the interval of the difference reaches zero.

The interval knows only the trained models it is given. It says nothing about what a second training run would do.

Example: [paired differences between neighbouring scores](../gallery/plot_02_paired_differences.rst)

## Seeds

A seed fixes the random choices of a training run. Most models here were trained with one seed, because each run costs
two hours of a graphics card. Where I have two or three, they are close:

| recipe | seeds | test errors |
|---|---:|---|
| LFM3-VL-2B with a head | 3 | 0.1795, 0.1793, 0.1794 |
| CNN of the first search, best reading | 2 | 0.1744, 0.1746 |
| the same with more data | 2 | 0.1719, 0.1719 |
| transformer of the first search, best reading | 2 | 0.1783, 0.1782 |
| the same with more data | 2 | 0.1776, 0.1766 |

The last pair is 0.0010 apart. The top three of the first comparison, SigLIP 2, LFM2.5-VL 1.6B and SmolVLM 256M, lie
within 0.001. If I add a seed difference of the size measured for the two searched networks and rank the 17 finals of
the first comparison, SigLIP 2 comes first in 77% to 88% of the draws. For the three models themselves the spread
between seeds was not measured, and DINOv3 shows that two runs of one recipe can land much further apart. The order of
these three is open.

## Validation galaxies that chose a winner

Each search picks its winner by the error on the first 300 validation galaxies. The winner's score on those 300 tends to
be too good, since luck helped it win. I checked this for the nine winners of the prompt-program search on the other
1,700 validation galaxies. The effect is too small to see there: the two errors can't be told apart for any of the nine,
and seven score lower on the other 1,700.

I still compare models on the test split only.

## Runs planned after seeing test scores

The first comparison was planned without looking at test scores. It has the retrained 2018 network, the plain and
optimised prompts, the optimised prompt on a short adapter, the regression heads, the two image encoders and the first
2-hour runs of the two file searches. Everything that came later was decided when those scores were known:

* the searched prompt programs and the text route
* the best reading of a run, the runs with more data and the repeated file searches
* all of LFM3-VL-2B
* averages of several models and other steps after training
* the analyses of noise and votes

Most of these have rules that were written down before the new scores were computed, in the `protocol_` files under
[`results/`](https://github.com/nilesh-patil/deepGalaxy/tree/master/results). That does not make them independent tests.
I kept working on what looked promising on these same 18,797 galaxies. In the tables such rows carry
`decided_after_test_scores_seen`.

## What the comparison does not show

It is one dataset, with pictures from one survey. Nothing here says how the models do on another.

It is one kind of graphics card, an NVIDIA L4 with 24 GB. All budgets are in minutes and not in steps or pictures. On a
faster card every model would see more pictures, and the order could change.

The frameworks differ between the groups, and so do the searches that chose the settings. When a head on SigLIP 2 comes
out ahead of a head on a 9-billion model, the reason can be the model, its speed, or a lucky setting.

[How to rebuild the tables](../getting-started/rebuild.md) and [train a run again](../getting-started/train-again.md)
are in Getting started. For the numbers themselves see [the tables](../reference/tables.md).
