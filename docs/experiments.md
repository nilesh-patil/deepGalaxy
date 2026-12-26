# How the experiments were run

[Back to the README](../README.md) · [what the stage letters mean](glossary.md)

Scores below are RMSE on the full test split unless a line says otherwise.

## The first comparison

It started with nine vision-language models at four stages: as shipped (`o`), with an optimised prompt (`d`), after LoRA
training (`f`), and an optimised prompt on a trained adapter (`b`). The prompts were optimised with DSPy GEPA on 50 + 50
training galaxies (`search/prompt_gepa.py`).

```mermaid
flowchart LR
  BASE["model as shipped"] -->|"plain prompt"| SO["o"]
  BASE -->|"prompt optimised"| SD["d"]
  BASE -->|"20 configs, 20 minutes each"| CAND["20 trained candidates"]
  CAND -->|"best on validation"| SF20["f20"]
  SF20 -->|"same config, 2 hours from the start"| SF["f"]
  CAND -->|"best text adapter, prompt optimised on it"| SB["b"]
  BASE -->|"program search, later"| SP["p"]
  BASE -->|"text-route search, later"| ST["t"]
```

The config search (`search/config_search.py`) proposes 20 training configs per model, trains each for 20 minutes on one
L4 and scores it on the first 300 galaxies of the validation pool. A config may use the text route or the regression
head. The winner always used the head, so stage `b` sits on the best text-route adapter of the search instead of on the
final. The one text run of Qwen3.5 9B ran out of GPU memory in training, which left that model without a stage `b`.

Two image encoders without a language half went through the same config search with the same head: SigLIP 2 base and
DINOv3 ViT-B/16, KerasHub weights, Keras 3 on JAX. The head is layer norm, dense 512, GELU, dense 30 and a softmax per
question. Each also has a run with the encoder frozen, stored as `linear_probe`.

The other two searches write whole training files. A candidate is one Python file run by `cnn/harness.py`, which starts
a 20-minute clock before importing it, scores it with the frozen scorer and counts which images it opened.

* `cnn-search` may use any network. It started from the 2018 convnet and DenseNet (`cnn/rungs/`) and settled on
  ImageNet-pretrained ConvNeXt, the Tiny size with 27.8M parameters.
* `tf-search` is held to a plain transformer from random weights: no pretrained weights, at most one convolution and
  only as the patch projection, no pooling over image grids. `transformer/rules.py` checks both the file and the trained
  model. What a candidate may change is how a galaxy becomes a sequence and how the 30 shares are asked for. The two
  starting files use 16 px patches, one with 30 sigmoids and one with a softmax per question. The winner resamples the
  galaxy onto a log-polar grid, where turning the galaxy is a shift along one axis.

The baseline is the 2018 DenseNet on current Keras (`baseline/`), with the 2018 penalty on layer outputs switched off.
With it on, the network did not learn. It trained for 24,000 seconds. Its batch-norm statistics lag behind the weights,
and computing them again from training images took the score from 0.2031 to 0.1980. The README uses the second number.

## Later runs: keep the best reading, add more data

The 2-hour finals of the two file searches came out worse than their own 20-minute runs. I saw that on validation and on
test data before planning anything in this section, so none of it is a test of the first finals. The rules are in
[`protocol_phase3.md`](../results/protocol_phase3.md), written before these runs were scored on test data.

A 2-hour run is run again with its weights copied every 5 minutes (`cnn/readings.py`). After the clock stops, every copy
is scored on the 2,000 validation galaxies. The copy with the lowest error is `kept`, the final one is `last`, and test
data is scored for those two only.

| stage | trains on | seeds |
|---|---|---|
| `f_bestval` | Galaxy Zoo 2, the winning file with its own input code | 0 |
| `shared_f_bestval` | Galaxy Zoo 2, through the [shared loader](data.md#the-shared-loader) | 0, 1 |
| `shared_f_moredata_desi` | the same and Galaxy Zoo DESI | 0 |
| `shared_f_moredata_all` | the same and DESI, Hubble and CANDELS | 0, 1 |

`f_bestval` was run for the two file searches and DINOv3. The protocol compares `shared_f_moredata_all` with
`shared_f_bestval` of the same seed, kept weights, full test split. More data helped both networks with both seeds:

| network | seed | Galaxy Zoo 2 alone | with three more campaigns | difference [95% interval] |
|---|---|---:|---:|---|
| CNN | 0 | 0.1744 | 0.1719 | -0.0025 [-0.0027, -0.0022] |
| CNN | 1 | 0.1746 | 0.1719 | -0.0027 [-0.0029, -0.0025] |
| transformer | 0 | 0.1783 | 0.1777 | -0.0007 [-0.0009, -0.0004] |
| transformer | 1 | 0.1782 | 0.1766 | -0.0016 [-0.0018, -0.0013] |

The intervals cover which galaxies are in the test split and nothing else. At the last reading the gap is far wider
(0.192 against 0.172 for the CNN, seed 0) because the runs on Galaxy Zoo 2 alone had been overfitting for an hour and a
half.

The shared loader itself changed little. The CNN's kept weights score 0.1742 on its own input code and 0.1744 on the
loader.

Tables: `later_runs.csv`, `readings.csv`, `later_runs_bootstrap.csv`, `more_data_verdict.csv`,
`later_curves_equal_gz2.csv` (the same curves compared at equal numbers of Galaxy Zoo 2 images).

## The file searches repeated (variant C)

The same search run again finds other files, so both file searches were run twice more: 20 candidates of 20 minutes,
same harness, same starting file, winner picked on the first 300 galaxies of the validation pool, then a 2-hour run of
the winner with the best reading kept.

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

The first 15 candidates of the original CNN search were proposed with a file-read tool that the repeats did not have.
The final of `tf-search-dspy` was trained twice, because in the first run every 5-minute reading had scored the final
weights instead of the copy from that minute. That run is kept as `bestval_failed_flat`, marked failed, with no test
score.

Rules: [`protocol_dspy_autoresearch.md`](../results/protocol_dspy_autoresearch.md). Tables: `proposer_search.csv`,
`proposer_search_comparisons.csv`.

## Searching for a prompt program (variant A, stage `p`)

A candidate is a file with a `dspy.Module` and its optimiser settings, run against the model as shipped
(`search/program_search.py`, `search/program_run.py`). It may change how the model is asked and read: one call per
question, following the question tree, examples from training galaxies, answer-token probabilities, several samples, its
own parser. It may not touch weights or fit numbers of its own, and `search/program_check.py` rejects files that try.
There were 20 candidates per model, 20 minutes each, in generations of four, with every earlier score in view.

The winner's file was read by hand before any test pass (`winner_check.json`), then scored once on each split. Long
passes were cut into id ranges, one per machine, and joined with a check that every id is there once.

On the full test the searched program beat the optimised prompt for seven of the nine models, lost for one and could not
be told apart for one. All nine stayed behind the training average.

For Qwen3.5 2B the winner is byte for byte the program the search was given. As a candidate it scored 0.2956, against
0.2984 for the program as given on the same 300 galaxies. That difference is the noise between two scoring passes.

## Searching the text route (variant B, stage `t`)

Here a candidate is a training config without a regression head, together with the program that asks the questions
(`search/text_search.py`). All nine winners read the probabilities of the first answer letter or digit; none parses a
written reply. The winner trains for 2 hours. Its readings are scored on the second 300 of the pool and the best is
kept. GEPA then runs once on the kept adapter, and a rule fixed in advance picks the program from before or after it.
The final was read by hand (`final_check.json`) before it was scored on the pool, the test subset and the full test.

Eight of the nine models ended between 0.191 and 0.227. SmolVLM2 2.2B collapsed at 0.277. The regression head beat the
text route for every model, by 0.012 for Qwen3.5 2B and by 0.017 to 0.033 for the other seven that did not collapse. For
Qwen3.5 0.8B that counts the second start of the head; the first one collapsed at 0.277, behind its text route at 0.205.

`final_cost.json` has the measured seconds of each step. For a pass that was split over several GPUs that is the wall
time of the longest part; the parts are in `final/final_test/split_parts.json`.

Tables for both variants: `program_search.csv` (every candidate, with the reason where it failed),
`program_search_winners.csv`, `text_search_final.csv`, `prompt_rows_full_test.csv`, `program_search_comparisons.csv`.

## Steps after training

Four things were tried on runs that already existed ([`protocol_posttraining.md`](../results/protocol_posttraining.md)).
Nothing was trained for them.

| step | what it does | what came of it |
|---|---|---|
| ensembles | the plain mean of several runs' predictions; six member lists picked by rules on validation scores | the three first finals with the lowest validation error together score 0.1743; alone, LFM2.5-VL 1.6B (the best of them on validation) scores 0.1765 and SigLIP 2 0.1758. The list with the lowest validation error, two more-data runs and DINOv3, was 0.0004 worse than its best member |
| question-tree consistency | moves each question's shares to the nearest set that is non-negative and sums to 1 | at most 0.0092 better, never worse |
| recalibration | one line per answer, fitted on validation predictions | helps the searched programs (stage `p`, up to 0.051) and the overfitted last weights of the file searches (up to 0.030). Text-route finals gain up to 0.003, kept weights move by less than 0.001, and the heads get slightly worse, by about 0.001 at most. Stages `o`, `d` and `b` have no stored validation predictions, so it could not be fitted for them |
| test-time augmentation | averages the 8 flips and quarter-turns of the image | DINOv3 0.1749 to 0.1738; nothing for the transformer |

Test-time augmentation was not run for the CNN, whose predict function already averages those 8 views. For SigLIP 2,
SmolVLM 256M and LFM2.5-VL 1.6B the table says "weights not kept", but `weights/` has all three now, so for those it
could still be done. All four steps were decided after test scores had been seen. `posttraining_choices.csv` is written
first, from validation data only, and `posttraining.csv` after it. A step that could not be computed has a row that says
why.
