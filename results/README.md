# What the runs produced

[Back to the README](../README.md) · [what the stage letters mean](../docs/reference/glossary.md)

| folder | |
|---|---|
| `jobs/<job>/` | one job's numbers and checks (`job.json`), every search run with its score (`candidates.jsonl`, `configs/`, `files/`), the winner and its 2-hour run (`final/`), prompts, and which image ids each run opened |
| `predictions/` | 30 predicted shares per galaxy, 106.5 MB in 559 files |
| `lfm3/` | records and predictions of [the LFM3-VL-2B ladder](../docs/reference/experiments.md#lfm3-vl-2b) |
| `tables/` | 75 CSV files, all rebuilt by `pixi run --frozen reproduce` |
| `protocol_*.md` | the rules, written before the numbers they govern |

## Predictions

`predictions/<job>/<stage>.<split>.npz` follows the galaxy ids in `ids/<split>.npz`. It holds the 2-hour finals, stages
`o`, `d` and `b`, the program and text-route finals `p` and `t`, the 20-minute winners `f20` (test subset), the
baseline's variants and the later runs with kept and last weights. `search_candidates/` holds the passes of the
program-search candidates over the 300 selection galaxies and has a manifest of its own. `MANIFEST.csv` lists the rest
with checksums, and `NOT_KEPT.csv` says what was looked for and does not exist. Of the other 20-minute runs only the two
frozen-encoder probes (`linear_probe`) were kept.

Read them with `search/predictions.py`:

```python
from search import predictions
predictions.load("enc-siglip2", "f", "test")
```

Arrays are stored as the runs wrote them: float32, or integers of 1/10,000 where a run wrote text with 4 decimals. The
bytes are regrouped before compression, which saves about an eighth and loses nothing. A test-subset array that is
exactly a set of rows of the full-test array is stored as those row numbers. No file may be larger than 20 MB, and
`tests/test_predictions.py` checks that.

## Tables

The column `source` or `protocol` in most tables says where a row comes from. Where a table has
`decided_after_test_scores_seen`, `yes` means the run or the analysis was planned after test scores were known.

**`pixi run tables`**, from the job records:

| table | |
|---|---|
| `stages.csv` | every score, one row per job, stage and split |
| `candidates.csv` | every search run and what happened to it |
| `later_runs.csv` | the later 2-hour runs: seed, data, steps, images seen, kept and last scores |
| `readings.csv` | their validation score every 5 minutes |
| `ids_read.csv` | which images each run opened, counted against the validation pool and the test split |
| `models.csv` | job, model, framework, parameters |
| `figure_size.csv` | parameters and score per job and stage |
| `figure_search.csv` | score per search run and the best so far |

**`pixi run analysis`**, rankings and breakdowns:

| table | |
|---|---|
| `bootstrap_adjacent.csv` | first finals ranked, each compared with the next by paired resampling |
| `later_runs_bootstrap.csv` | more data against control, per network and seed |
| `more_data_verdict.csv` | what those comparisons add up to |
| `later_curves_equal_gz2.csv` | the same runs compared at equal numbers of Galaxy Zoo 2 images |
| `final_breakdown.csv` | every final per question, Brier score and agreement on the top answer |
| `search_runs_config.csv` | the config of every search run beside its score |
| `loss_curves.csv` | training loss by step |
| `vlm_models.csv` | the language models side by side: image tokens, layers trained, batch size |
| `accepted_definition.csv` | what `accepted` in `candidates.csv` means when a generation runs in parallel |
| `analysis_checks.csv` | recorded RMSE against the one computed from the prediction file |
| `analysis_missing.csv` | what could not be computed, and why |

**`pixi run approaches`**, **`prompt-compare`**, **`program-tables`**, **`proposer-tables`**, **`posttraining`**,
**`cost-plan`**:

| table | |
|---|---|
| `approaches.csv` | every approach, model and variant ([columns](../docs/reference/analyses.md#every-approach-in-one-table)) |
| `approach_summary.csv` | best, median and worst per approach; the best is the best of many on test |
| `prompt_rows_full_test.csv` | stages that answer in text, on the full test |
| `program_search_comparisons.csv` | their paired comparisons, with verdicts |
| `program_search.csv` | every candidate of the program and text-route searches |
| `program_search_winners.csv` | the winner of each |
| `text_search_final.csv` | what happened to each text-route winner afterwards |
| `proposer_search.csv` | every candidate of the six file searches |
| `proposer_search_comparisons.csv` | plain against optimised proposer |
| `posttraining_choices.csv` | ensemble members and recalibration lines, chosen on validation data |
| `posttraining.csv` | what those steps changed on the test split |
| `cost_plan.csv` | GPU-hours planned per step, each figure marked measured, derived or guessed |
| `cost_plan_summary.csv` | the same, added up |

**`pixi run analyses`**, described in [the analyses page](../docs/reference/analyses.md#error-analyses-a1-to-a8):

| table | |
|---|---|
| `noise_floor.csv`, `noise_floor_by_model.csv`, `noise_floor_by_votes.csv` | how low the error could go with this many volunteers |
| `rank_bootstrap.csv` | how stable the order of the first finals is |
| `overdispersion.csv` | whether votes scatter more than a binomial |
| `error_decomposition.csv` | offset, scale and the rest |
| `own_constant_test.csv` | each set against its own average answer |
| `prompt_signal.csv` | how much the prompted answers follow the galaxy |
| `parsing.csv` | replies that could not be read |
| `calibration.csv` | predicted against voted shares, in bins |
| `residual_correlation.csv` | correlation of the errors of every pair of models |
| `ensemble_algebra.csv` | error of each ensemble, the mean error of its members and how much they differ |
| `winners_curse.csv` | search winners on the 300 galaxies that chose them and on the rest of the pool |
| `scoring_repeatability.csv` | two passes of one program |
| `winner_reselection.csv` | how often the same program would win again. `analyses` does not write this one; run `pixi run --frozen python -m search.reselection` after it |
| `leakage_check.csv` | other campaigns' training rows near held-out galaxies (none) |
| `normalised_errors.csv`, `count_likelihood.csv`, `confident_accuracy.csv` | errors next to the counting noise |
| `cumulative_scoring.csv` | the score with answers multiplied down the question tree |
| `population_check.csv` | bar and spiral-arm fractions over the test split |

**`pixi run ladder`**, the approaches in [six groups](../docs/reference/analyses.md#the-six-groups):

| table | |
|---|---|
| `ladder_members.csv`, `ladder_summary.csv` | who is in each group and who represents it |
| `ladder_vs_2018.csv` | each run against the 2018 network, overall and per question |
| `ladder_cost.csv`, `ladder_cost_summary.csv` | score against GPU-hours, per run and per group |
| `ladder_disagreement.csv` | where the representatives disagree |
| `ladder_by_galaxy_kind.csv`, `ladder_kind_by_votes.csv`, `ladder_question_by_kind.csv` | error by votes and by kind of galaxy |
| `ladder_examples.csv`, `ladder_examples_questions.csv` | most improved and most degraded galaxies, with the volunteers' votes |
| `ladder_pairs.csv` | all 55 pairs of representatives |
| `ladder_decomposition.csv` | noise floor and error split per representative |
| `ladder_throughput.csv` | parameters, images per second, passes over the data |

**`pixi run lfm3-tables`** writes `lfm3_ladder.csv`, `lfm3_pairs.csv`, `lfm3_seeds.csv`, `lfm3_combined.csv`,
`lfm3_draft.csv`, `lfm3_text_search.csv`, `lfm3_gpu_hours.csv` and `lfm3_checks.csv`, described on [its
page](../docs/reference/experiments.md#lfm3-vl-2b-tables).

## Protocols

Each says what will be computed and what counts as a result. They are records: a later change is appended as a revision
and nothing above it is touched.

| file | governs | sha256 as it stands |
|---|---|---|
| [`protocol_phase3.md`](protocol_phase3.md) | the later runs: best reading, more data | `aa2828dd5edc66fc774dc123d2a9a414a922957c9db3f68ebd96c30ba14e7783` |
| [`protocol_posttraining.md`](protocol_posttraining.md) | ensembles, consistency, recalibration, test-time augmentation | `1598e3cb628737ed20a1bb2ddee9e9b226230adf218df8125ab5d9316342cb68` |
| [`protocol_dspy_autoresearch.md`](protocol_dspy_autoresearch.md) | variants A, B and C, full-test scores of the prompt stages | `52626243b1122a79d7b1faf90be6f33879cc55add384aebf5e479af41576eb4a` |
| [`protocol_analyses.md`](protocol_analyses.md) | A1 to A8 (its title still says three analyses) | `7f9b71c61ac52d094e4242a53d699810a1ac62802ba7af952a97178ae53e62c7` |
| [`protocol_ladder.md`](protocol_ladder.md) | the six groups | `ce3e676e999a5e2ae54e80aedfb8d9650446134a85501d54eacadbf0d6081de5` |
| [`protocol_lfm3.md`](protocol_lfm3.md) | the LFM3-VL-2B ladder | `792a01ffe855c15f8fbbb129490e5856362410cc6b3cf63404ae5c40a8b612a9` |

The checksums let you see that the files have not changed since this list was made. The protocols say that theirs were
noted before the results existed; those notes are kept outside the repository. `protocol_ladder.md` mentions three
working notes under `../notes/` that are not here either; the definitions taken from them are in the protocol.
`protocol_analyses.md` says that no vote is stored in the repository, which is no longer so, see
[DATA_LICENCE.md](../DATA_LICENCE.md).
