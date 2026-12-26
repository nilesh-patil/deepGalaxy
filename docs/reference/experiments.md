# Experiments

This page lists the rules, budgets and settings of each search and each later run, with the commands and tables that
belong to them. The [guide](../guide/index.md) says what came out and what it means. This page is for looking up how
something was done.

Scores are root mean square error (RMSE) on the full test split unless a line says otherwise. Lower is better. The
training average scores 0.2771 and the 2018 network 0.1980. Stage letters are in the [glossary](glossary.md#stages).

## Four ways to get 30 numbers out of a language model

| way | code | used for |
|---|---|---|
| the model writes percentages and a parser reads the reply | `vlm/prompts.py` | stages `o`, `d`, `b` and the text runs of the config search |
| a small regression head reads the hidden state of the last prompt token, trained with squared error | `vlm/models.py` | stages `f20`, `f` and `f_second_start` |
| the reply is forced onto the number grid, and the probabilities of the number tokens give an expected value | `vlm/constrained.py` | [LFM3-VL-2B](#other-ways-to-read-steps-1-2-and-4), D1, D2 and D2n |
| a decision model returns a probability per option | `vlm/decision.py` | [once](#a-decision-model-beside-the-ladder), D4 and D5 |

Stage `t` is called the text route too, but its finals parse nothing. They read the probabilities of the first answer
letter or digit (`ask_probabilities` in `search/program_api.py`). In every config search that tried both, the head won
over the text.

## The first comparison

It started with nine vision-language models at four stages: as shipped (`o`), with an optimised prompt (`d`), after LoRA
training (`f`), and an optimised prompt on a trained adapter (`b`). Stages `p` and `t` were added later.

| stage | starts from | what is done |
|---|---|---|
| `o` | the model as shipped | plain prompt |
| `d` | the model as shipped | prompt optimised |
| candidates | the model as shipped | 20 configs, 20 minutes of training each |
| `f20` | the candidates | the one with the lowest validation error |
| `f` | the config of `f20` | trained for 2 hours from the start |
| `b` | the best text adapter among the candidates | prompt optimised on it |
| `p` | the model as shipped | [program search](#searching-for-a-prompt-program-variant-a) |
| `t` | the model as shipped | [text-route search](#searching-the-text-route-variant-b) |

The prompts were optimised with DSPy GEPA on 50 training galaxies to learn from and 50 to choose on
(`search/prompt_gepa.py`).

### The config search

`search/config_search.py` proposes 20 training configs per model, trains each for 20 minutes on one L4 and scores it on
the first 300 galaxies of the validation pool. A config may use the text route or the regression head. The winner always
used the head, so stage `b` sits on the best text-route adapter of the search instead of on the final. The one text run
of Qwen3.5 9B ran out of GPU memory in training, which left that model without a stage `b`.

### The image encoders

Two image encoders without a language half went through the same config search with the same head: SigLIP 2 base and
DINOv3 ViT-B/16, using KerasHub weights in Keras 3 on JAX. The head is layer norm, a dense layer, GELU, dense 30 and a
softmax per question. The width of the dense layer was searched; both encoder winners have 512. Each also has a run with
the encoder frozen, stored as `linear_probe`.

### The file searches

The other two searches write whole training files. A candidate is one Python file run by `cnn/harness.py`, which starts
a 20-minute clock before importing it, scores it with the frozen scorer and counts which images it opened.

* `cnn-search` may use any network. It started from the 2018 convnet and DenseNet (`cnn/rungs/`) and settled on
  ImageNet-pretrained ConvNeXt, the Tiny size with 27.8M parameters. Two runs from before the search, listed as
  `cnn-search (old rules)`, are not among its 20 candidates.
* `tf-search` is held to a plain transformer from random weights: no pretrained weights, at most one convolution and
  only as the patch projection, no pooling over image grids. `transformer/rules.py` checks both the file and the trained
  model. What a candidate may change is how a galaxy becomes a sequence and how the 30 shares are asked for. The two
  starting files use 16 px patches, one with 30 sigmoids and one with a softmax per question. The winner resamples the
  galaxy onto a log-polar grid, where turning the galaxy is a shift along one axis.

### The 2018 network

The baseline is the 2018 DenseNet on current Keras (`baseline/`), with the 2018 penalty on layer outputs switched off.
With it on, the network did not learn. It trained for 24,000 seconds. Its batch-norm statistics lag behind the weights,
and computing them again from training images took the score from 0.2031 to 0.1980. Both numbers belong to the weights
with the lowest validation error, step 29,282 of 32,616. This site uses the second.

The `.py` files at the top level of the repository are the 2017-18 code, unchanged. The networks are in `model_*.py` and
`*_utils.py`, and the image pipeline is in `data.py` and `generator.py`. That pipeline handles cropping, resizing,
adaptive histogram equalisation, flips and rotations. The old code uses Keras 2, and most of it won't import with the
packages pinned now. `baseline/` is the version that runs. It takes its network from `densenet_utils.py`, which still
works.

## Later runs: best reading and more data

The 2-hour finals of the two file searches came out worse than their own 20-minute runs. I saw that on validation and on
test data before planning anything in this section, so none of it is a test of the first finals. The rules are in
[`protocol_phase3.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/protocol_phase3.md), written
before these runs were scored on test data.

A 2-hour run is repeated with its weights copied every 5 minutes (`cnn/readings.py`). After the clock stops, every copy
is scored on the 2,000 validation galaxies. The copy with the lowest error is `kept`, the final one is `last`, and test
data is scored for those two only.

| stage | trains on | seeds |
|---|---|---|
| `f_bestval` | Galaxy Zoo 2, the winning file with its own input code | 0 |
| `shared_f_bestval` | Galaxy Zoo 2, through the [shared loader](data-details.md#the-shared-loader) | 0, 1 |
| `shared_f_moredata_desi` | the same and Galaxy Zoo DESI | 0 |
| `shared_f_moredata_all` | the same and DESI, Hubble and CANDELS | 0, 1 |

`f_bestval` was run for the two file searches, their [repeats](#the-file-searches-repeated-variant-c) and DINOv3. The
other models with a head did not get such a run. For the first searched CNN it takes the score from 0.1853 at the last
reading to 0.1742 at the best one, minute 70. That pair is not in the [chart of the
readings](../guide/searches.md#two-hours-of-training), which has the runs on the shared loader.

The protocol compares `shared_f_moredata_all` with `shared_f_bestval` for the same seed, using the kept weights on the
full test split. More data helped both networks with both seeds:

| network | seed | Galaxy Zoo 2 alone | with three more campaigns | difference [95% interval] |
|---|---|---:|---:|---|
| CNN | 0 | 0.1744 | 0.1719 | -0.0025 [-0.0027, -0.0022] |
| CNN | 1 | 0.1746 | 0.1719 | -0.0027 [-0.0029, -0.0025] |
| transformer | 0 | 0.1783 | 0.1776 | -0.0007 [-0.0009, -0.0004] |
| transformer | 1 | 0.1782 | 0.1766 | -0.0016 [-0.0018, -0.0013] |

With Galaxy Zoo DESI alone as the extra data, using seed 0 and the same comparison, the CNN scores 0.1720 (-0.0023
[-0.0026, -0.0021]) and the transformer scores 0.1778 (-0.0005 [-0.0007, -0.0003]).

The intervals cover which galaxies are in the test split and nothing else. At the last reading the gap is far wider
(0.192 against 0.172 for the CNN, seed 0) because the runs on Galaxy Zoo 2 alone had been overfitting for an hour and a
half.

The shared loader itself changed little. The CNN's kept weights score 0.1742 on its own input code and 0.1744 on the
loader.

Tables: `later_runs.csv`, `readings.csv`, `later_runs_bootstrap.csv`, `more_data_verdict.csv`,
`later_curves_equal_gz2.csv` (the same curves compared at equal numbers of Galaxy Zoo 2 images, on validation
data).

## The file searches repeated (variant C)

Running the same search again finds other files, so both file searches were run twice more. Each repeat used 20
candidates of 20 minutes with the same harness and the same two starting files, picked its winner on the first 300
galaxies of the validation pool, and then finished with a 2-hour run of the winner with the best reading kept.

| | original | repeat, plain proposer | repeat, optimised proposer |
|---|---:|---:|---:|
| CNN | 0.1742 | 0.1721 | 0.1728 |
| transformer | 0.1783 | 0.1808 | 0.1828 |

Optimising the proposer did not help. For the CNN its result lies between the two plain searches and for the transformer
it is behind both. The repeat of the CNN search went to ConvNeXt-Large with 196M parameters, seven times the size of the
first winner.

The optimised proposer is a DSPy program (`search/proposer_program.py`). Its inputs are those of the plain request:
background, the table of earlier candidates, the files shown, how many files are wanted and how many are left. Its
starting instructions reproduce the plain request byte for byte, and `dspy.GEPA` may change the instruction text only
(`search/proposer_gepa.py`). A metric call asks for one file, trains it for 300 seconds and scores it on the 1,700 pool
galaxies outside the 300, with a cap of 60 training runs and 10 GPU-hours per search. For the CNN nothing beat the
starting instructions, so they were used as they were.

For the first 15 candidates of the original CNN search the proposer had a tool for reading files, which it did not have
for the other five or in any other file search. The final of `tf-search-dspy` was trained twice, because in the first
run every 5-minute reading had scored the final weights instead of the copy from that minute. That run is kept as
`bestval_failed_flat`, marked failed, with no test score.

Rules:
[`protocol_dspy_autoresearch.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/protocol_dspy_autoresearch.md).
Tables: `proposer_search.csv`, `proposer_search_comparisons.csv`.

## Searching for a prompt program (variant A)

This is stage `p`. A candidate is a file with a `dspy.Module` and its optimiser settings, run against the model as
shipped (`search/program_search.py`, `search/program_run.py`). It may change how the model is asked and read: one call
per question, following the question tree, examples from training galaxies, answer-token probabilities, several samples,
its own parser. It may not touch weights or fit numbers of its own, and `search/program_check.py` rejects files that
try. There were 20 candidates per model, 20 minutes each, in generations of four, with every earlier score in view.

The winner's file was read by hand before any test pass (`winner_check.json`), then scored once on each split. Long
passes were cut into id ranges, one per machine, and joined with a check that every id is there once.

On the full test the searched program beat the optimised prompt for seven of the nine models, lost for one and could not
be told apart for one. All nine stayed behind the training average.

For Gemma 4 E2B the harness had dropped the proposer's files for candidates 13 to 16. I reopened the search after seeing
test scores and ran them last, so candidates 17 to 20 had been proposed without their scores. Number 13 became the
winner, and the old one is in the tables as `p_superseded`.

For Qwen3.5 2B the winner is byte for byte the program the search was given. As a candidate it scored 0.2956, against
0.2984 for the program as given on the same 300 galaxies. That difference is the noise between two scoring passes.

## Searching the text route (variant B)

This is stage `t`. Here a candidate is a training config without a regression head, together with the program that asks
the questions (`search/text_search.py`). All nine winners read the probabilities of the first answer letter or digit;
none parses a written reply. The winner trains for 2 hours. Its readings are scored on the second 300 of the pool and
the best is kept. GEPA then runs once on the kept adapter, and a rule fixed in advance picks the program from before or
after it. The final was read by hand (`final_check.json`) before it was scored on the pool, the test subset and the full
test.

The search of Qwen3.5 4B had the same fault and was reopened in the same way. Its candidates 13 to 20 ran late, and
number 18 won.

Eight of the nine models ended between 0.191 and 0.227. SmolVLM2 2.2B collapsed at 0.277. The regression head beat the
text route for every model, by 0.012 for Qwen3.5 2B and by 0.017 to 0.033 for the other seven that did not collapse. For
Qwen3.5 0.8B that counts the second start of the head; the first one collapsed at 0.277, behind its text route at 0.205.

Tables for both variants: `program_search.csv` (every candidate, with the reason where it failed),
`program_search_winners.csv`, `text_search_final.csv`, `prompt_rows_full_test.csv`, `program_search_comparisons.csv`.

## Steps after training

Four things were tried on runs that already existed
([`protocol_posttraining.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/protocol_posttraining.md)).
Nothing was trained for them, and all four were decided after test scores had been seen.

| step | what it does | what came of it |
|---|---|---|
| ensembles | the plain mean of several runs' predictions; six member lists picked by rules on validation scores | the three first finals with the lowest validation error together score 0.1743; alone, LFM2.5-VL 1.6B (the best of them on validation) scores 0.1765 and SigLIP 2 0.1758. The list with the lowest error on the first 300 validation galaxies, two more-data runs and DINOv3, was 0.0004 worse than its best member. All six are [below](#the-six-ensembles) |
| question-tree consistency | moves each question's shares to the nearest set that is non-negative and sums to 1 | at most 0.0092 better, never worse |
| recalibration | one line per answer, fitted on validation predictions | helps the searched programs (stage `p`, up to 0.051) and the overfitted last weights of the file searches (up to 0.030). Text-route finals gain up to 0.003, though two gain nothing, kept weights move by less than 0.001, and the heads get slightly worse, by about 0.001 at most. Stages `o`, `d`, `b` and `f20` have no stored validation predictions, so it could not be fitted for them |
| test-time augmentation | averages the 8 flips and quarter-turns of the image | DINOv3 0.1749 to 0.1738; nothing for the transformer |

Test-time augmentation was not run for the CNN, whose predict function already averages those 8 views. For SigLIP 2,
SmolVLM 256M and LFM2.5-VL 1.6B the table says "weights not kept", but `weights/` has all three now, so for those it
could still be done.

`posttraining_choices.csv` is written first, from validation data only, and `posttraining.csv` after it. A step that
could not be computed has a row that says why.

### The six ensembles

The reference is the member with the lowest validation error. For E1 to E3 that error is on the first 300 validation
galaxies, for E4 to E6 on the pool of 2,000. A fifth step in the table, `combined`, is E6 with the question-tree
consistency on top; it scores 0.1723 as well.

| list | members | best member | ensemble | difference [95% interval] |
|---|---|---:|---:|---|
| E1 | the three first finals with the lowest validation error: LFM2.5-VL 1.6B, SmolVLM 256M, SigLIP 2 | 0.1765 | 0.1743 | -0.0021 [-0.0022, -0.0020] |
| E2 | all twelve first finals with a lower validation error than the 2018 network | 0.1765 | 0.1757 | -0.0007 [-0.0009, -0.0005] |
| E3 | the best of E2 from each family: LFM2.5-VL 1.6B, SigLIP 2, the first searched CNN | 0.1765 | 0.1741 | -0.0024 [-0.0026, -0.0021] |
| E4 | the searched CNN on the shared loader, Galaxy Zoo 2 alone, kept weights of both seeds | 0.1744 | 0.1733 | -0.0010 [-0.0011, -0.0009] |
| E5 | the same for the transformer | 0.1782 | 0.1769 | -0.0014 [-0.0015, -0.0012] |
| E6 | the more-data CNN (seed 0), the more-data transformer (seed 1) and the second run of DINOv3, kept weights | 0.1719 | 0.1723 | +0.0004 [+0.0002, +0.0005] |

For Qwen3.5 0.8B list E2 takes the second start.

## LFM3-VL-2B

LFM3-VL-2B (`LiquidAI/LFM3-VL-2B`, 1.9 billion parameters) came after the other nine models. I took it through every
step they had gone through, then through five decoding experiments and one combined final. By then I had seen every test
score of the earlier models, so nothing here is a blind test. [The guide](../guide/one-model.md) has the chart and the
explanation.

The rules and their six revisions are in
[`protocol_lfm3.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/protocol_lfm3.md). Revisions 3 to 6
were added after some test scores of this model had been read; 3 and 5 say which. The tables of the nine models leave
this one out.

### The ladder

Scores are on the full test split, except in step 6, with 95% intervals over the galaxies. The tables call the steps
`rung 1` to `rung 7`.

| step | stage | what | RMSE, as run | 95% interval | plain greedy | own average answer |
|---|---|---|---:|---|---:|---:|
| 1 | `o` | plain prompt | 0.33691 | 0.33604 to 0.33778 | 0.33988 | 0.32714 |
| 2 | `d` | optimised prompt (collapsed) | 0.31677 | 0.31544 to 0.31812 | 0.31677 | 0.31655 |
| 3 | `p` | program found by the program search | 0.28760 | 0.28651 to 0.28873 | | 0.30805 |
| 4 | `b` | 20-minute text adapter; prompt optimisation on it kept the plain prompt | 0.24977 | 0.24861 to 0.25094 | 0.26429 | 0.28067 |
| 5 | `t` | text route: adapter and program searched together, 2 hours, one seed | 0.22013 | 0.21921 to 0.22108 | | 0.27794 |
| 6 | `f20` | best 20-minute regression head, on the test subset only | 0.18721 | 0.18384 to 0.19051 | | 0.27626 |
| 7 | `f` | the settings of step 6 for 2 hours, seed 0 | 0.17946 | 0.17834 to 0.18058 | | 0.27744 |
| 7 | | seed 1 | 0.17934 | 0.17821 to 0.18046 | | 0.27749 |
| 7 | | seed 2 | 0.17940 | 0.17828 to 0.18051 | | 0.27757 |

Steps 1, 2 and 4 answer in text. "As run" is that text under the repetition penalty of 1.1 the model ships with. Plain
greedy decoding takes the most likely next token without that penalty. It was read afterwards. The protocol does not
choose between the two. "As run" comes first here because the searches ran that way, and it is also the lower score for
steps 1 and 4.

The optimised prompt of step 2 has a better average answer than the plain one, but its replies follow the votes even
less than before (mean correlation 0.045, down from 0.080).

The text route of step 5 trained six times as long as the adapter of step 4 and stays behind the 2018 network (+0.02216
[+0.02159, +0.02275]). Most of its gain over step 4 is there already when the 20-minute adapter is read from its number
probabilities (D2n below); against that reading step 5 is only 0.00758 better [0.00684, 0.00829].

The heads pass the 2018 network. Step 6 does so on the test subset (-0.00928 [-0.01060, -0.00799]) and step 7 on the
full test with every seed (seed 0: -0.01851 [-0.01904, -0.01799]). On the test subset, the extra training time of step 7
is worth 0.00987 [0.00886, 0.01092] over step 6.

### Other ways to read steps 1, 2 and 4

D1 forces the reply onto the task's grid: 30 whole numbers from 0 to 100 and everything else fixed. D2 takes the
expected value over the 101 allowed numbers in the same pass. D2n also divides each question's values by their sum. All
three run without the penalty, so hold them against plain greedy. They also ran in single precision where the text ran
in mixed, which is part of any difference. Scores below are on the full test split: c marks a collapsed run, and w marks
a run worse than its own average answer.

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
model's reasoning left on there is no usable score, because none of the 2,000 replies on the test subset had finished
reasoning after 1,024 tokens.

### A decision model beside the ladder

`LiquidAI/d1-2B` is built on LFM3-VL-2B and returns a probability per option of a choice question. It is another
checkpoint, so it is not a step. As shipped (D4) it scores 0.31796 on the full test, better than its own average answer
(0.33411) and worse than the training average. After 2 hours of training on the vote shares with the best of six
20-minute settings (D5), three seeds score 0.18513, 0.18482 and 0.18515. That beats the 2018 network and loses to step 7
(seed 0 of each: +0.00567 [+0.00533, +0.00601]). Adapter rank, batch size and images seen differ too, so this is no
clean comparison of the two ways of answering.

### The combined final

The recipe below was fixed in the protocol before any test prediction of this model was read. It scores 0.17769, which
is 0.02028 better than the 2018 network [0.01978, 0.02079]. SigLIP 2, one run without any averaging, is still ahead at
0.17577.

| step of the recipe | what | RMSE, full test | against step 7, seed 0 |
|---|---|---:|---|
| 1 route | the head, 0.17782 against 0.21939 for the text route on 1,400 validation galaxies neither was selected on | | |
| 2 members | the mean of the three seeds | 0.17868 | -0.00078 [-0.00087, -0.00069] |
| 3 more training data | left out: this trainer has no place for the shared loader's image cache or for a head per campaign | as 2 | |
| 4 kept reading | no change: these runs have one validation reading each, at their end | as 2 | |
| 5 symmetries | each image read in its 8 symmetries (`evaluate --all-symmetries`), outputs averaged | 0.17769 | -0.00177 [-0.00191, -0.00164] |
| 6 projection | each question moved to the nearest shares that sum to 1 | 0.17769 | -0.00177 [-0.00191, -0.00164] |

Most of the gain comes without the other two trainings. Seed 0 alone, read in the 8 symmetries, scores 0.17799.

### Draft models

D3 measures speed only. A draft model is a small model that guesses the next tokens, and the large model checks them.
DSpark and DFlash2 are the drafters published for LFM3-VL-2B. The runs used the model as shipped, the plain prompt,
llama.cpp and the test subset. Plain decoding took 3.05 and 3.06 seconds per galaxy in its two passes. With DSpark it
was 1.55 twice. DFlash2 took 1.83 in its one pass; the second did not finish because the machine reached its run limit.
Of the draft tokens 31.9% (DSpark) and 57.3% (DFlash2) were accepted. Plain decoding repeats itself exactly. With a
drafter 1,834 and 1,887 of the 2,000 replies equal the plain ones.

### Interrupted runs

The search of step 5 was started twice. I stopped the first attempt after 12 rounds, 10.6 GPU-hours in, because a faulty
check of the served model had failed 4 of its candidates (Revision 6). The second attempt counts. Its winner, round 17
of 20, had 0.22858 on the 300 validation galaxies after 20 minutes. Four candidates of the first attempt had a lower
error on these galaxies, the best 0.21152 in round 2, and none of them was trained longer or tested.

The full test of step 5 was started three times. The machine driving it froze once and was reset once, and what was
running then was lost. [Cost](cost.md#lfm3-vl-2b) has the hours.

### LFM3-VL-2B commands

The model's code decodes wrongly under the transformers release of the `vlm` environment, so it runs in `lfm3`: the same
pins with transformers 5.21.0. The searches use the same tasks as for the other models (`job` with `--pixi`, then
`program-search`, `text-search` and the tasks after them, `--job lfm3-vl-2b`). D3 ran llama.cpp itself and has no task.

```bash
# step 1, greedy
pixi run --frozen -e lfm3 evaluate --model lfm3-vl-2b --split test \
    --repetition-penalty 1.0 --out runs/greedy

# step 1: D1, D2, D2n
pixi run --frozen -e lfm3 constrained --model lfm3-vl-2b --split test \
    --out runs/grid

# D4; D5 needs `decision train` first
pixi run --frozen -e lfm3 decision score --split test --out runs/d4

# records and predictions from runs/ into results/lfm3
pixi run --frozen lfm3-export

# results/tables/lfm3_*.csv from results/ and the labels, no GPU
pixi run --frozen lfm3-tables
```

For step 2, `evaluate` and `constrained` take `--prompt-file <its prompt>`. For step 4 they take `--run <the adapter's
run folder>`.

### LFM3-VL-2B tables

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

## Second runs

One new machine was set up from nothing with the steps of
[training a recorded run again](commands.md#training-a-recorded-run-again), and two recorded 2-hour finals were trained
again. Each ran once and nothing was tuned to make them agree. The records of these reruns are not in the repository, so
the numbers in the rerun column can't be checked against a file.

| rerun | split | recorded | rerun | difference |
|---|---|---:|---:|---:|
| smolvlm-256m, final | validation, first 300 | 0.178385 | 0.178404 | +0.000019 |
| | test subset | 0.174432 | 0.174860 | +0.000428 |
| | full test | 0.176679 | 0.176766 | +0.000087 |
| cnn-search winner, final | validation, first 300 | 0.191012 | 0.191249 | +0.000237 |
| | test subset | 0.183880 | 0.185094 | +0.001214 |
| | full test | 0.185384 | 0.185187 | -0.000197 |

Two reruns are too few to say how large the spread is, and four cases in the records are much further apart:

* The winning config of `enc-dinov3` was trained twice for 2 hours and scored 0.19358 and 0.17491 on the full test. The
  best reading of the second run was its last, so picking a reading explains none of it.
* The winning config of `qwen35-08b` was started twice with the same seed. The first start collapsed (0.2789 on the
  first 300), and the second learned (0.1799). The logs don't say why.
* Stage `b` of `smolvlm-256m` did not come back on a second new machine. All numbers here are on the first 300
  validation galaxies. The 20-minute text run gave 0.356895 against 0.359640. The recorded prompt on that new adapter
  gave 0.344240 against 0.311251, because 1,309 of 9,000 values could not be parsed, up from 124. The prompt had been
  optimised for the old adapter.
* `qwen35-2b`'s program search returned the program it was given, and two scoring passes of that program differ by
  0.0028 on the same 300 galaxies. The next largest gap between two passes of one program is 0.00015. The same prompt
  asked through two different harnesses differs by up to 0.0011. The median over the whole table,
  `scoring_repeatability.csv`, is 0.00003.

The other rerun commands were each tried once from a clean install, on the first 300 validation galaxies. Stage `o` of
`smolvlm-256m` gave 0.356796 again, which only shows that the fallback is deterministic, since no reply could be parsed
either time. Stage `d` gave 0.339699 against 0.340393. A 5-minute `candidate` and a 5-minute `probe` of `enc-siglip2`
ran through. I did not try `tf-search`, 20-minute candidates of `cnn-search`, a 2-hour encoder final or the training of
the baseline.

Things that differ between two runs of one record:

* The augmentation draws. The trainers seed them from the clock or the operating system.
* The number of steps, since the clock decides (5,878 against 5,934 for `smolvlm-256m`, 89,544 against 89,592 for the
  CNN). The learning-rate schedule then ends at another point.
* GPU arithmetic.
* Which replies can be parsed, for the stages that read text.

Configs carry their own seed. That seed is 0 in all search runs and first finals except round 20 of `qwen35-4b`. Runs
made to measure the spread between seeds use 1 and 2. The examples in the prompt were drawn with seed 7.

What this means for reading the scores is in [comparing runs](../guide/comparing-runs.md). What it all cost is under
[cost](cost.md).
