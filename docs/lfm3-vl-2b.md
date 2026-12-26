# One model through every step: LFM3-VL-2B

[Back to the README](../README.md) · [what the stage letters mean](glossary.md)

LFM3-VL-2B (`LiquidAI/LFM3-VL-2B`, 1.9 billion parameters) came after the other nine models. I took it through every
step they had gone through, then through five decoding experiments and one combined final. By then I had seen every test
score of the earlier models, so nothing here is a blind test.

The rules and their six revisions are in [`protocol_lfm3.md`](../results/protocol_lfm3.md). Revisions 3 to 6 were added
after some test scores of this model had been read; 3 and 5 say which. The tables of the nine models leave this one out.
Its own are `results/tables/lfm3_*.csv`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lfm3-dark.svg">
  <img src="figures/lfm3-light.svg" width="880" alt="Six steps of LFM3-VL-2B from 0.337 with a plain prompt to 0.179 with a regression head. At step 2 the score equals that of the model's own average answer; from step 3 on it pulls away from it.">
</picture>

The marker is the model's score. The upright tick is the score of the same answers after each has been replaced by its
average over all galaxies, so a marker left of its tick means the answers follow the single galaxy at least in part.
With the plain prompt the marker is right of the tick, which is worse. The optimised prompt has a better average answer,
but the replies follow the votes even less than before (mean correlation 0.045, down from 0.080). Step 3, the searched
program, is the first to beat its own average, and step 4, after 20 minutes of training, the first to beat the training
average. Step 6 is missing from the chart because it was scored on the test subset only.

## The ladder

Full test split, 95% intervals over the galaxies. The tables call the steps `rung 1` to `rung 7`.

| step | stage | what | RMSE, as run | 95% interval | plain greedy | own average answer |
|---|---|---|---:|---|---:|---:|
| 1 | `o` | plain prompt | 0.33691 | 0.33604 to 0.33778 | 0.33988 | 0.32714 |
| 2 | `d` | optimised prompt (collapsed) | 0.31677 | 0.31544 to 0.31812 | 0.31677 | 0.31655 |
| 3 | `p` | program found by the program search | 0.28760 | 0.28651 to 0.28873 | | 0.30805 |
| 4 | `b` | 20-minute text adapter; prompt optimisation on it kept the plain prompt | 0.24977 | 0.24861 to 0.25094 | 0.26429 | 0.28067 |
| 5 | `t` | text route: adapter and program searched together, 2 hours, one seed | 0.22013 | 0.21921 to 0.22108 | | 0.27794 |
| 6 | `f20` | best 20-minute regression head, on the **test subset only** | 0.18721 | 0.18384 to 0.19051 | | 0.27626 |
| 7 | `f` | the settings of step 6 for 2 hours, seed 0 | 0.17946 | 0.17834 to 0.18058 | | 0.27744 |
| 7 | | seed 1 | 0.17934 | 0.17821 to 0.18046 | | 0.27749 |
| 7 | | seed 2 | 0.17940 | 0.17828 to 0.18051 | | 0.27757 |

Steps 1, 2 and 4 answer in text. "As run" is that text under the repetition penalty of 1.1 the model ships with. Plain
greedy decoding was read afterwards. The protocol does not choose between them. "As run" comes first here because the
searches ran that way, and it is also the lower score for steps 1 and 4.

The text route of step 5 trained six times as long as the adapter of step 4 and stays behind the 2018 network (+0.02216
[+0.02159, +0.02275]). Most of its gain over step 4 is there already when the 20-minute adapter is read from its number
probabilities (D2n below); against that reading step 5 is only 0.00758 better [0.00684, 0.00829].

The heads pass the 2018 network. Step 6 does so on the test subset (-0.00928 [-0.01060, -0.00799]) and step 7 on the
full test with every seed (seed 0: -0.01851 [-0.01904, -0.01799]). On the test subset, the extra training time of step 7
is worth 0.00987 [0.00886, 0.01092] over step 6.

## Other ways to read steps 1, 2 and 4

D1 forces the reply onto the task's grid: 30 whole numbers from 0 to 100 and everything else fixed. D2 takes the
expected value over the 101 allowed numbers in the same pass. D2n also divides each question's values by their sum. All
three run without the penalty, so hold them against plain greedy. They also ran in single precision where the text ran
in mixed, which is part of any difference. Full test; c is collapsed, w is worse than its own average answer.

| reading | step 1, plain prompt | step 2, optimised prompt | step 4, 20-minute adapter |
|---|---:|---:|---:|
| text, plain greedy | 0.33988 w | 0.31677 c | 0.26429 |
| D1, forced onto the grid | 0.34000 w | 0.31703 c | 0.26408 |
| D2, expected value | 0.33064 c | 0.31505 c | 0.23462 |
| D2n, normalised per question | 0.33159 c | 0.31426 c | 0.22772 |

Dropping the penalty makes the adapter's text worse (+0.01452 [+0.01387, +0.01519]). The grid gains no accuracy over
plain greedy (step 4: -0.00021 [-0.00046, +0.00004]) but removes the values that could not be parsed, 12,178 in step 1
under plain greedy and 22,175 as run. The expected value helps the trained adapter most (D2: -0.02967 [-0.03009,
-0.02925]). For the untrained model none of the readings helps enough: it stays collapsed or worse than its own average,
and behind the training average.

Step 5 is not in this table. Its program is answered in single letters and reads their probabilities already. With the
model's reasoning left on there is no usable score, because 2,000 of 2,000 replies had not finished reasoning after
1,024 tokens.

## A decision model beside the ladder

`LiquidAI/d1-2B` is built on LFM3-VL-2B and returns a probability per option of a choice question. It is another
checkpoint, so it is not a step. As shipped (D4) it scores 0.31796 on the full test, better than its own average answer
(0.33411) and worse than the training average. After 2 hours of training on the vote shares with the best of six
20-minute settings (D5), three seeds score 0.18513, 0.18482 and 0.18515. That beats the 2018 network and loses to step 7
(seed 0 of each: +0.00567 [+0.00533, +0.00601]). Adapter rank, batch size and images seen differ too, so this is no
clean comparison of the two ways of answering.

## The combined final

The recipe below was fixed in the protocol before any test prediction of this model was read. It scores 0.17769, which
is 0.02028 better than the 2018 network [0.01978, 0.02079]. SigLIP 2, one run without any averaging, is still ahead at
0.17577.

| step of the recipe | what | RMSE, full test | against step 7, seed 0 |
|---|---|---:|---|
| 1 route | the head, 0.17782 against 0.21939 for the text route on 1,400 validation galaxies neither was selected on | | |
| 2 members | the mean of the three seeds | 0.17868 | -0.00078 [-0.00087, -0.00069] |
| 3 more training data | **left out**: this trainer has no place for the shared loader's image cache or for a head per campaign | as 2 | |
| 4 kept reading | no change: these runs have one validation reading each, at their end | as 2 | |
| 5 symmetries | each image read in its 8 symmetries (`evaluate --all-symmetries`), outputs averaged | 0.17769 | -0.00177 [-0.00191, -0.00164] |
| 6 projection | each question moved to the nearest shares that sum to 1 | 0.17769 | -0.00177 [-0.00191, -0.00164] |

Most of the gain comes without the other two trainings. Seed 0 alone, read in the 8 symmetries, scores 0.17799.

## Draft models

D3 measures speed only. A draft model is a small model that guesses the next tokens, and the large model checks them.
DSpark and DFlash2 are the drafters published for LFM3-VL-2B. The runs used the model as shipped, the plain prompt,
llama.cpp and the test subset. Plain decoding took 3.05 and 3.06 seconds per galaxy in its two passes. With DSpark it
was 1.55 twice. DFlash2 took 1.83 in its one pass; the second did not finish because the machine reached its run limit.
Of the draft tokens 31.9% (DSpark) and 57.3% (DFlash2) were accepted. Plain decoding repeats itself exactly. With a
drafter 1,834 and 1,887 of the 2,000 replies equal the plain ones.

## What it cost, and what went wrong

190.8 GPU-hours of machines running, one L4 each. Step 3 took 32.9 and step 5 took 67.4.

The search of step 5 was started twice. I stopped the first attempt after 12 rounds, 10.6 GPU-hours in, because a faulty
check of the served model had failed 4 of its candidates (Revision 6). The second attempt counts. Its winner, round 17
of 20, had 0.22858 on the 300 validation galaxies after 20 minutes. The first attempt had reached a lower 0.21152 there
in round 2, on the galaxies the search selects on, and that candidate was not trained longer or tested.

The full test of step 5 was started three times. The machine driving it froze once and was reset once, and what was
running then was lost: 17.5 hours of the first start, which kept two smaller passes, and 1.8 of the second.
`lfm3_gpu_hours.csv` has every step.

## Commands

The model's code decodes wrongly under the transformers release of the `vlm` environment, so it runs in `lfm3`: the same
pins with transformers 5.21.0. The searches use the same tasks as for the other models (`job` with `--pixi`, then
`program-search`, `text-search` and the tasks after them, `--job lfm3-vl-2b`). D3 ran llama.cpp itself and has no task.

```
pixi run -e lfm3 evaluate --model lfm3-vl-2b --split test --repetition-penalty 1.0 --out runs/greedy   # step 1, greedy
pixi run -e lfm3 constrained --model lfm3-vl-2b --split test --out runs/grid                           # step 1: D1, D2, D2n
pixi run -e lfm3 decision score --split test --out runs/d4                                             # D4; D5 needs `decision train` first
pixi run lfm3-export                       # records and predictions from runs/ into results/lfm3
pixi run --frozen lfm3-tables              # results/tables/lfm3_*.csv from results/ and the labels, no GPU
```

For step 2, `evaluate` and `constrained` take `--prompt-file <its prompt>`. For step 4 they take `--run <the adapter's
run folder>`.

## Tables

| table | what it answers |
|---|---|
| `lfm3_ladder.csv` | what every row scored on every split, with interval, own average answer and values that could not be parsed |
| `lfm3_pairs.csv` | whether one row beats another on the same galaxies. For reasoning left on it holds the fill value only. The last rows, against Qwen3.5 2B and SigLIP 2, are not in the protocol and were added afterwards |
| `lfm3_seeds.csv` | how far apart three seeds are, beside the resampling interval of one |
| `lfm3_combined.csv` | what each step of the combined final changes, on the validation pool and both test sets |
| `lfm3_draft.csv` | how much time a draft model saves, and whether the replies stay the same |
| `lfm3_text_search.csv` | every round of both attempts at the search of step 5 |
| `lfm3_gpu_hours.csv` | GPU-hours by step |
| `lfm3_checks.csv` | whether the stored predictions give the recorded RMSE, and whether two readings of 300 galaxies agree (37 passes were read once; all 9 stored second readings that hold values differ somewhere) |
