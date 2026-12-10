# Protocol for the post-training steps: ensembles, question-tree consistency, recalibration, test-time augmentation

Written before any test prediction was read for these steps. The sha256 of this file was noted outside the
repository at that point; a later change is appended at the end as a numbered revision and never rewrites what
stands above it.

## What these steps are, and what that does to their meaning

Four things done to runs that already exist, without training anything:

1. averaging the stored predictions of several runs (ensembles);
2. moving a prediction onto the constraints the labels keep (question-tree consistency);
3. a linear map per answer fitted on validation data (recalibration);
4. averaging a model's output over the 8 flips and quarter-turns of the image (test-time augmentation).

All four were decided after test scores of the runs involved had been seen: the first finals on the test
subset and the full test split, and the later runs as they were scored. So nothing below is a pre-planned
test. Every table row of these steps says so (`decided_after_test_scores_seen = yes`).

What is fixed here, before any test read for these steps: every variant, every member list rule, every
fitting rule. Every variant named below is reported, whatever it scores. No variant is added after a test
score of these steps has been seen. A variant that cannot be computed (a file is missing, weights no longer
exist, the budget rule drops it) is reported as not computed, with the reason.

Choices use validation data only:

- the first finals have 300 validation galaxies (`val`, the first 300 ids of `vlm/splits/val_ids.txt`). The
  searches that produced those finals were selected on the same 300 galaxies, so anything chosen or fitted on
  them is flattered;
- the later runs (the best-validation and more-data runs of `results/protocol_phase3.md`) have the validation
  pool of 2,000 galaxies (`val_pool`, all ids of that file; the 300 are its first 300). Their kept weights were
  chosen on that pool, so a fit on it is flattered for the kept weights in the same way.

Each row of the result table says which validation set was used.

## Inputs

Prediction arrays under `results/predictions/` as listed in its `MANIFEST.csv`, and the labels of Galaxy Zoo 2
at the pinned revision. Nothing else: no weights (except for step 4, on a GPU machine that still holds them),
no file outside `results/` and the dataset.

Runs are the entries of that manifest: one per job and stage, named as in `results/tables/stages.csv`. For
the rules below they fall into three groups:

- **first finals**: stage `f` of every job, the second start of `qwen35-08b` (`f_second_start`), and the
  stored variants of the retrained 2018 network (`baseline`: `as_trained_best`, `as_trained_final`,
  `recomputed_bn_best`, `recomputed_bn_final`). Validation set: the 300.
- **later runs**: every run of `results/tables/later_runs.csv` (own input code and shared loader, both seeds,
  control and more-data), with its kept weights and its last weights as two separate entries. Validation set:
  the pool of 2,000. Runs of that table that are scored after this file is written are covered by the same
  rules when their predictions exist.
- **other stored stages**: the prompt stages (`o`, `d`, `b`) and the 20-minute winners (`f20`) of the jobs
  that have them, and the linear probes of the two encoder jobs. They take part in step 2 only, except that
  an entry with a validation file also takes part in step 3 (fitted on the 300).

An entry takes part in a step on a split only if the manifest has the files that step needs; otherwise the
row says which file is missing.

## Rules common to all steps

- Before any step a stored prediction is treated as the frozen scorer treats it (`vlm/score.py`): a value
  that is not finite becomes 1/k (k = number of answers of its question), then values are clipped to [0, 1].
- Scores are the frozen scorer's pooled RMSE. A step's output is scored by the same scorer, unchanged.
- Each variant is compared with its reference (named per step) by the paired bootstrap of
  `search/analysis.py` (`paired_bootstrap`: 10,000 resamples of the galaxies, generator seed 0, 2.5 and 97.5
  percentiles), on the test subset (2,000) and on the full test split (18,797) wherever both predictions exist
  on that split.
- Order of work: everything that is chosen or fitted is computed from validation predictions and written to
  `results/tables/posttraining_choices.csv` first; test predictions are read after that file exists.
- Ties in a ranking by validation RMSE are broken by job name, then stage name, in alphabetical order.

## 1. Ensembles

An ensemble is the plain mean of its members' stored prediction arrays on a split (after the common rule
above), member by member on the same galaxy ids. No weights are fitted. Six ensembles:

Candidates for E1 to E3 are the first finals, one entry per job: its stage `f`, except `qwen35-08b`, which
is represented by whichever of its two starts has the lower recorded validation RMSE. The retrained 2018
network is not a candidate. The ranking uses the validation RMSE recorded for each entry on the 300
(`results/tables/stages.csv`, split `val`).

- **E1, top three**: the three candidates with the lowest validation RMSE.
- **E2, ahead of 2018**: every candidate whose validation RMSE is below the lowest validation RMSE recorded
  for any variant of the retrained 2018 network.
- **E3, one per family**: families are fine-tuned vision-language model + head (the nine vision-language
  jobs), image encoder + head (`enc-dinov3`, `enc-siglip2`), CNN search (`cnn-search`) and transformer search
  (`tf-search`). From every family that has a member in E2, the candidate with the lowest validation RMSE.
- **E4, seeds of the CNN search control**: the kept weights of the shared-loader `f_bestval` runs of
  `cnn-search`, both seeds.
- **E5, seeds of the transformer search control**: the same for `tf-search`.
- **E6, best later run per network**: for each of `cnn-search`, `tf-search` and `enc-dinov3`, the later run
  (any input code, any seed, control or more-data) whose kept weights have the lowest RMSE on the validation
  pool; the three kept-weights predictions are averaged.

Validation RMSE of an ensemble: the mean of its members' validation predictions, scored on the 300 for E1 to
E3 and on the pool for E4 to E6. Reference of an ensemble: its member with the lowest validation RMSE on that
set ("best single member"). If a member has no prediction file on a split, the ensemble is not computed on
that split and the row says which file is missing.

## 2. Question-tree consistency

What the labels keep, established on the training labels only (the 170,377 rows of the training split, the
validation pool excluded; no validation or test label was read for this):

- every vote fraction lies in [0, 1] (minimum 0, maximum 1, none outside);
- for every question that was asked, its answers' fractions sum to 1 (largest distance from 1 over all rows
  and questions: 5.2e-08, the rounding of 32-bit values);
- a question that was not asked has zero votes and all of its fractions missing; no row has some but not all
  fractions of a question missing. `smooth-or-featured` and `something-odd` were asked for every row;
- the vote total of a follow-up question is NOT tied exactly to the votes for the answer that leads to it
  (equal within half a vote in 95.2 % to 99.6 % of rows depending on the question, differing by up to 9
  votes), and predictions carry no vote totals. So there is no exact parent-child constraint on the 30 values.

The constraint set for a prediction is therefore: within each of the 10 questions, the values are
non-negative and sum to 1. The step is the Euclidean projection of each question's block of values onto that
simplex (the nearest point in squared distance; computed by sorting, no iteration, no fitted parameter),
applied to all 10 blocks of every galaxy, whether or not the question was asked for it.

Applied to every entry of the manifest, on every split for which it has a file. Reference: the same run,
unmodified. The validation RMSE before and after is reported where a validation prediction exists; it plays
no part in the step.

## 3. Recalibration on validation

Per answer (30 separate fits): the least-squares line target = a x prediction + b over the validation cells
of that answer that the scorer counts (its question has at least one vote), using the run's own validation
predictions after the common rule. If an answer has fewer than 3 such cells, or its validation predictions
are all equal, a = 1 and b = 0. The map is applied to the run's predictions on the other splits and the
result is clipped to [0, 1]. One method; nothing is tuned; no question-wise renormalisation follows.

Applied to every entry that has a validation prediction file and at least one test prediction file: first
finals and the other stored stages that have one (fitted on the 300), later runs kept and last (fitted on
the pool). Reference: the same run,
unmodified. "Validation RMSE after" is the fit's own error on the data it was fitted on and is flattered by
construction; the row says so.

## 4. Test-time augmentation

The 8 symmetries of the square (4 quarter-turns, each with and without a left-right mirror) are applied to
the 424 px image; each of the 8 images goes through the model's own evaluation path unchanged (its own view,
its own output rule, the weights as stored); the 8 outputs are averaged with equal weight. Nothing is fitted.

Models, fixed before any test read of this step:

| model | weights | this step |
|---|---|---|
| `tf-search` | kept weights of the shared-loader control, first seed | run |
| `enc-dinov3` | kept weights of its best-validation run | run |
| `cnn-search` | kept weights of the shared-loader control (first seed) and of the own-input-code control | not run |
| `enc-siglip2`, `smolvlm-256m`, `lfm25-vl-16b` | first finals | not run |

Why `cnn-search` is not run: its predict function already averages the 8 flips and quarter-turns of its
evaluation view, so this step would return its stored predictions. This was decided when this file was
written, before any test read of this step; its two entries are reported as rows marked not run with that
reason.

`tf-search` also averages views in its predict function, but different ones: 8 views of its log-polar image
(shifts of 0, 40, 72 and 104 of 128 angle bins, each with and without a mirror). Those are not quarter-turns,
so for it this step adds the flips and quarter-turns of the image on top of what its stored predictions
already average; its row says so.

The three first finals are not run because their weights were not kept (they went with the machines they
were trained on); they are rows marked not run, weights not kept.

The step runs after every later run is scored. `enc-dinov3` is dropped if the project's counted GPU-hours
would otherwise pass 296, and is then a row marked not run with that reason; so is a model whose weights
turn out not to load.

Per model: the validation predictions are computed and scored first (the pool for the later runs, the 300
for a first final); then the test subset and the full test split are predicted once. Reference: the same
weights' stored predictions without this step.

## 5. One combined pipeline

The ensemble among E1 to E6 with the lowest RMSE on the 300 validation galaxies (the only validation
galaxies all six have; for this one choice E4 to E6 are scored on those 300, picked by id from their pool
predictions), followed by the projection of step 2. Reference: that ensemble's best single member, unmodified;
the difference to the ensemble without the projection is reported as well.

## What is written

`results/tables/posttraining_choices.csv`: per ensemble its members, each member's validation RMSE and the
ensemble's; the ensemble chosen for step 5; per recalibrated run the 30 pairs (a, b) and the number of
validation cells behind each.

`results/tables/posttraining.csv`: one row per variant x run: step, what was done, members, validation set,
validation RMSE before and after, test-subset and full-test RMSE before and after, paired difference and its
interval on both test sets, GPU-hours (zero for steps 1, 2, 3 and 5), the flattery notes, sources.

The rows also appear in `results/tables/approaches.csv` as the ninth approach.

## Revisions

**Revision 1** (appended after the hash of the text above was noted, after the test predictions of steps 1, 2
and 3 had been read for the entries then stored, and before any validation or test prediction of step 4
existed). The project's stop was raised from 300 to 500 counted GPU-hours, and with it the rule in step 4
that drops `enc-dinov3` if the counted GPU-hours would pass 296 no longer applies. Nothing else changes: the
list of models of step 4 stays as in its table (`tf-search` and `enc-dinov3` run; the others are rows marked
not run, with the reasons given there), a model whose weights turn out not to load is still a row marked not
run, and no variant, member rule or fitting rule of any step is added or altered.

**Revision 2** (appended after the test predictions of every step had been read; decided after test scores were
seen: yes). Two findings about the output of the paired bootstrap, and what changes. No variant, member rule,
fitting rule, resample, percentile, RMSE or difference of any step changes.

Found. (a) `share_below_zero` in `results/tables/posttraining.csv` is the share of resamples in which the
variant's RMSE is below its reference's (`search/analysis.py`, `paired_bootstrap`); the text above does not name
it. On rows whose two prediction sets agree to rounding it counts the signs of differences at rounding size:
there some or all of the resampled differences are smaller than 1e-12 in size, and the sign of such a difference
comes from the order of floating-point summation, not from the predictions. (b) The resampled RMSEs of all pairs
of a test split were computed in one matrix product over every stacked row, and the last digits of a row's
result in that product depend on how many rows are stacked and where the row sits. So each interval depended, in
its last digits only, on which other prediction sets existed.

Changes. (1) `resampled_rmse` computes each row by its own matrix-vector product on the same draws (10,000
resamples of the galaxies, generator seed 0). A row's resampled RMSEs are then the same to the last digit
whether it is bootstrapped alone or together with other rows; this holds for every interval that function
computes, in this table and in the others built on it. (2) `posttraining.csv` gains, per test split, the share
of resampled differences smaller than 1e-12 in size, and a note on every row where that share is above zero,
saying that `share_below_zero` counts rounding signs there and is not evidence of a direction; for the
consistency rows the note says why (the projection changes a galaxy's errors by at most rounding where its
answers already sum to one). (3) The definition of `share_below_zero` is unchanged; no threshold is put into it.
Both readings stay in the table.
