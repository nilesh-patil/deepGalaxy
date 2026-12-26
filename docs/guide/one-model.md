# One model through every step

LFM3-VL-2B is a vision-language model with 1.9 billion parameters. It came last, so I could take one model through every
step the other nine had gone through and see what each step adds on the same galaxies. By then I had seen every test
score of the other models. This page describes one more model and is no blind test.

## The steps

:::{image} ../figures/lfm3-light.svg
:alt: Six steps of LFM3-VL-2B from 0.337 with a plain prompt to 0.179 with a regression head. At step 2 the score equals that of the model's own average answer, and from step 3 on it pulls away from it.
:class: only-light
:::
:::{image} ../figures/lfm3-dark.svg
:alt: Six steps of LFM3-VL-2B from 0.337 with a plain prompt to 0.179 with a regression head. At step 2 the score equals that of the model's own average answer, and from step 3 on it pulls away from it.
:class: only-dark
:::

The marker is the test error (RMSE), lower is better. The upright tick is the error of the model's own average answer. A
marker left of its tick means that the answers follow the single galaxy at least in part. All steps are scored on the
full test split except step 6, which was scored on the 2,000 galaxies of the test subset only and is missing from the
chart.

| step | what | test error |
|---:|---|---:|
| 1 | [plain prompt](prompting.md#the-plain-prompt) | 0.3369 |
| 2 | [optimised prompt](prompting.md#the-optimised-prompt), collapsed | 0.3168 |
| 3 | [searched prompt program](prompting.md#the-searched-prompt-program) | 0.2876 |
| 4 | prompt on an adapter trained for 20 minutes | 0.2498 |
| 5 | [text route](fine-tuning.md#the-text-route), 2 hours | 0.2201 |
| 6 | best 20-minute regression head, on the test subset | 0.1872 |
| 7 | [regression head](fine-tuning.md#adapter-and-head), 2 hours, first seed | 0.1795 |

The training average scores 0.2771 and the 2018 network 0.1980. Step 2 has a better score than step 1 and yet follows
the votes less. The mean correlation between answers and votes falls from 0.080 to 0.045. Its gain comes from a better
average answer. Step 3 is the first to beat its own average, step 4 the first to beat the training average, and only the
heads pass the 2018 network.

In step 4 the prompt was optimised again on the trained adapter, and the plain prompt won.

The model can also reason in text before it answers, which is switched off in all steps. With reasoning on there was
nothing to score. None of the 2,000 replies on the test subset was finished after 1,024 tokens, and the 0.3586
recorded for it is the score of the fill-in value.

## The repetition penalty

LFM3-VL-2B ships with a setting called repetition penalty, at 1.1. It makes words the model has already written less
likely. For ordinary text that avoids loops. Here the reply is ten lines of similar numbers, so the setting can change
which number comes out.

The searches had run with the setting on. I then read steps 1, 2 and 4 again without it, always taking the most likely
next token, which is called plain greedy decoding.

| step | penalty 1.1 | plain greedy |
|---|---:|---:|
| 1, plain prompt | 0.3369 | 0.3399 |
| 2, optimised prompt | 0.3168 | 0.3168 |
| 4, prompt on the adapter | 0.2498 | 0.2643 |

Without the penalty the error is slightly higher in step 1 and clearly higher in step 4. The protocol for this model
does not say which column counts, so both are in the tables.

## Reading probabilities

The written numbers of step 4 can also be replaced by an expected value. The reply is forced into the required format,
and for each number the model's probabilities for 0 to 100 are averaged. With the values of each question divided by
their sum, step 4 goes from 0.2643 to 0.2277, with no more training. That is most of the distance to step 5, which had
two hours, although the numerical precision also differs between the two passes. For steps 1 and 2 no such reading helps
enough to beat the training average.

## Seeds and a second attempt

The final of step 7 was trained three times, with the same settings and different random numbers. The errors on the full
test split are 0.17946, 0.17934 and 0.17940, less than 0.0002 apart. The text route of step 5 has one seed.

The search for step 5 was started twice. I stopped the first attempt after 12 candidates because a faulty check of the
running model had failed 4 of them, and began again. The second attempt counts. Its winner had 0.2286 on the 300
validation galaxies. Four candidates of the first attempt had a lower error there, the best 0.2115, but none of them was
trained longer or tested.

## The combined final

At the end I combined what had helped before, by a recipe written down before any test prediction of this model was
read.

| step of the recipe | test error |
|---|---:|
| the head of step 7, first seed | 0.1795 |
| mean of the three seeds | 0.1787 |
| each picture read in its 8 flips and quarter-turns, outputs averaged | 0.1777 |

The recipe had three more points. Training on the other campaigns was left out, since this training code can't do it.
Keeping the best reading changed nothing, as these runs have one reading each. Moving each question's shares so that
they sum to 1 changed nothing visible either.

Most of the gain comes from the 8 views. The first seed alone gets 0.1780 with them. SigLIP 2, a single run without any
averaging, is still lower at 0.1758.

## Draft models

A draft model is a small model that guesses the next words, and the large one only checks them. That is meant to save
time, so I measured the time and counted how many replies stay the same. On the 2,000 galaxies of the test subset, plain
decoding took 3.05 seconds per galaxy. With the draft model DSpark it took 1.55 and with DFlash2 1.83, and 1,834 and
1,887 of the 2,000 replies were equal to those of plain decoding. The second pass of DFlash2 did not finish, because the
machine reached its time limit.

The [reference](../reference/experiments.md#lfm3-vl-2b) has the intervals, a decision model built on LFM3-VL-2B and the
commands. The GPU hours are on the [cost page](../reference/cost.md).

Next: [comparing runs](comparing-runs.md).
