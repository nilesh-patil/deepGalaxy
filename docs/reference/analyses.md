# Analyses

This page explains what the analysis tables contain and how they were made. It covers the table with every approach, the
error analyses A1 to A8, and the approaches sorted into six groups.

Nothing here trains or runs a model. It is all computed from the predictions and records under `results/` and the
labels, and all of it was decided after the test scores had been seen. The definitions were written down first, in
[`protocol_analyses.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/protocol_analyses.md) and
[`protocol_ladder.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/protocol_ladder.md). The error is
the root mean square error of the vote shares (RMSE). Lower is better.

## Every approach in one table

`approaches.csv` (`pixi run --frozen approaches`) has one row per approach, model and variant, eleven approaches in all.
The [glossary](glossary.md#names-of-one-approach-in-different-tables) maps their numbers to the stage letters.
LFM3-VL-2B is in none of the tables on this page; [it has its own](experiments.md#lfm3-vl-2b-tables). Some columns need
a word:

| column | meaning |
|---|---|
| `val_rmse` | on the set named in `validation_set`. For the first runs, the 20-minute winners and stage `p` that is the 300 galaxies the searches selected on. For the other later runs it is the pool of 2,000. Don't compare across the two |
| `test_subset_rmse`, `test_rmse` | the first exists for every approach, though not for the 20-minute winners of the file searches, the second wherever the full split was scored. All nine models have full-test scores for `p` and `t` |
| `top_answer_accuracy_*` | compares the answer with the largest predicted share with the one most volunteers chose, over galaxies where the question got at least 10 votes, then averaged over the 10 questions, unweighted |
| `top_answer_macro_f1_*` | F1 per answer, averaged over the answers that occur, then over the 10 questions, unweighted. For a row without test predictions it is empty |
| `collapsed_to_constant` | true within 0.002 of `constant_answer_rmse`. A prompt whose replies could not be parsed at all is one of these, since the scorer then fills in 1/k everywhere |
| `gpu_hours` | the wall clock of the row's own stage. It is empty where the records can't tell, which is so for the first runs, the prompt programs and the text route |
| `job_vm_hours` | how long all machines created under the job's name were up. It is the same number on every row of a job that has it, so don't sum it |
| `decided_after_test_scores_seen` | yes for every later run and for everything under approaches 3, 5 and 11 |

`approach_summary.csv` has the best, median and worst test-subset score per approach, and the best on the full test. Its
"best" is the best of many on test data, which is why the README quotes `ladder_summary.csv` instead.

## Error analyses A1 to A8

The command `pixi run --frozen analyses` runs `search/analyses.py`. Don't confuse it with `pixi run --frozen analysis`,
which writes the ranking, the per-question breakdown of every final, the search configs and the loss curves. The
numbering A1 to A8 is the protocol's. A1 to A5 were fixed before their tables were computed; A6 to A8 and some additions
to the earlier parts came after, and their rows say so.

### A1. Noise floor

The target is a share of a few dozen people at best, so it is noisy. A cell is one galaxy and one answer; it is scored
when the question got at least one vote. The floor is given as two values. `F_lo` is the binomial variance on cells with
two or more votes and counts cells with a single vote as zero, so it is too low. `F_hi`
adds, for the single-vote cells, the lowest error any set reaches there. A set is one stored prediction file, one of the
ensembles or the training average. For each set the tables give the error by number of votes, the excess over the floor
and the share of the gap to the training average that was closed. [The
score](../guide/score.md#error-by-number-of-votes) has a chart drawn from this.

Among the first finals, SigLIP 2 ranks first in every resample of the galaxies. On cells with ten or more votes that
place goes to the first searched CNN. With a training-seed term added, of the size measured for the CNN and the
transformer, first place is open again among the top three, which lie within 0.0009. That term was not measured for the
other models.

`noise_floor.csv`, `noise_floor_by_model.csv`, `noise_floor_by_votes.csv`, `rank_bootstrap.csv`, `overdispersion.csv`

### A2. Error split, signal and parsing

The error of each answer is split into an offset, an error in scale and the rest, which contains the floor. The tables
also compare each set with its own average answer and give its mean correlation with the votes, the values that could
not be parsed in the text routes, and the calibration.

`error_decomposition.csv`, `own_constant_test.csv`, `prompt_signal.csv`, `parsing.csv`, `calibration.csv`

### A3. Errors shared between models

The first table gives the correlation of the residuals for every pair of full-test sets, both raw and with the shared
label noise taken out. Two seeds of one recipe serve as the reference. The second table sets out the algebra behind the
ensembles.

`residual_correlation.csv`, `ensemble_algebra.csv`

### A4. Search winners on other validation galaxies

For all nine winners of the program search, the error on the 300 galaxies that chose them can't be told apart from the
error on the other 1,700; seven of the nine even score better on the 1,700. The first table has scores only where a run
left validation galaxies that no decision about it had read. The other two tables measure how far two scoring passes of
one program differ, and how often the same program would win if the 300 galaxies were drawn again. The last table is
written by `pixi run --frozen python -m search.reselection`, from `results/predictions/search_candidates/`, and not by
`analyses`.

`winners_curse.csv`, `scoring_repeatability.csv`, `winner_reselection.csv`

### A5. Leakage check

No training row of the other campaigns is within 60 arcsec of a Galaxy Zoo 2 test or validation galaxy (checked at 3 and
at 60). The table also counts how many extra rows are second pictures of training galaxies. Rebuilding this table needs
`GZ_EXTRA_DIR`; see [the missing table](../getting-started/rebuild.md#the-missing-table).

`leakage_check.csv`

### A6. Errors in units of the counting noise

These three tables give the squared residuals in units of the noise per question, the likelihood of the vote counts
beside that of the training average, and the accuracy on well-voted galaxies where the volunteers largely agreed.

`normalised_errors.csv`, `count_likelihood.csv`, `confident_accuracy.csv`

### A7. Answers weighted down the question tree

The Galaxy Zoo challenge multiplied each answer by the share of volunteers who reached its question. Under that rule the
same predictions come out near 0.05 where this repository's score is 0.17, so never compare the two. They can't be
compared with published challenge scores either, which used other answers, other vote fractions and another sample.

`cumulative_scoring.csv`

### A8. Bar and spiral-arm fractions

This table compares the predicted bar fraction and spiral-arm fraction against the voted ones over the test split. The
bar fraction counts galaxies where the question had at least ten votes, the spiral-arm fraction both those and every
galaxy asked. Neither is binned, because the dataset has no column for redshift, size or brightness.

`population_check.csv`

### Intervals

Intervals of A1 to A8 come from 2,000 resamples of the galaxies (`default_rng(20180406)`). Quantities over answers are
weighted by each answer's number of cells and checked against the metric to 1e-9. New prediction files are picked up on
the next rebuild.

## The six groups

`pixi run --frozen ladder` sorts the approaches into six groups, which its tables call rungs: `network_2018`,
`agent_networks` (the two file searches), `vlm_plain_prompt`, `vlm_optimised_prompt`, `vlm_prompt_program` and
`fine_tuned`. The last one is split by a `kind` column into image encoders, heads, prompts on adapters and the text
route. Steps after training are left out.

Each group has a representative: the row with the lowest validation error among rows read on the same validation set. A
group with rows on both sets, the 300 and the pool of 2,000, has one for each, so `agent_networks` and `fine_tuned`
appear more than once in `ladder_summary.csv`. No representative is chosen on a test score. Every prediction file is
scored again and compared with its record before use, and intervals come from 10,000 paired resamples
(`default_rng(0)`).

| module in `search/` | what it answers | tables |
|---|---|---|
| `ladder_summary.py` | who is in each group, who represents it, score and cost | `ladder_members.csv`, `ladder_summary.csv` |
| `ladder_vs_2018.py` | is each run better than the 2018 network, overall and per question? | `ladder_vs_2018.csv` |
| `ladder_cost.py` | what did each run cost in GPU-hours, and what did it score? | `ladder_cost.csv`, `ladder_cost_summary.csv` |
| `ladder_disagreement.py` | where do the representatives disagree, by votes and by kind of galaxy, with the 12 most improved and 12 most degraded galaxies each | `ladder_disagreement.csv`, `ladder_by_galaxy_kind.csv`, `ladder_examples.csv` |
| `ladder_detail.py` | what is behind those summaries: all 55 pairs of the 11 representatives, noise floor, error split, throughput | `ladder_kind_by_votes.csv`, `ladder_pairs.csv`, `ladder_decomposition.csv`, `ladder_question_by_kind.csv`, `ladder_examples_questions.csv`, `ladder_throughput.csv` |

Which rows belong where, how representatives are picked and how files are checked is in `search/ladder_common.py`. In
the cost tables, hours recorded by the runs and hours of machines being up are different measures and sit in different
columns; [cost](cost.md#two-readings-of-cost) has more on that.

The two `ladder_examples` tables quote the volunteers' votes for 162 test galaxies, which come under
[the data's licence](licence.md#the-data).

Next to this page: [the experiments](experiments.md) behind the predictions, and [every table](tables.md) in one list.
