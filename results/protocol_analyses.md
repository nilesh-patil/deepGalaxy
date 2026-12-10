# Protocol for three analyses of the stored predictions: label-noise floor, error decomposition and calibration, shared errors

Written before any prediction file was read for these analyses. The sha256 of this file was noted outside the
repository at that point; a later change is appended at the end as a numbered revision and never rewrites what
stands above it.

## What these analyses are, and what they are not

Three descriptions of predictions that already exist. Nothing is trained and no model is run: the inputs are the
prediction arrays under `results/predictions/` (as listed in its `MANIFEST.csv`) and the labels of Galaxy Zoo 2
at the pinned revision (`vlm/data.py`). The analyses were decided after the test scores of every run involved had
been seen, so every row of their tables carries `decided_after_test_scores_seen = yes`. They select nothing: no
run, weight, member or setting is chosen from them, and no score reported elsewhere changes because of them.

## The labels and the cells (what the frozen scorer uses)

- The label of galaxy i, answer a of question q is the column `<q>-gz2_<a>_fraction`; the number of volunteers
  who answered q is `<q>-gz2_total-votes` (n); the count of those who chose a is `<q>-gz2_<a>` (k). In the pinned
  data the counts are integers, the counts of a question's answers add up to n, and the fraction equals k/n up to
  float32 rounding: the labels are raw vote fractions, not weighted or debiased ones.
- A question not shown to volunteers for a galaxy has n = 0 and its fractions are missing (NaN). The frozen scorer
  (`vlm/score.py`) scores a cell only when n >= 1 and the label is finite; every scored cell has the same weight,
  so the RMSE is the square root of the sum of squared errors over all scored (galaxy, answer) cells divided by
  their number. Cells with n = 1 are scored.
- A prediction is taken as the scorer takes it: a value that is not finite becomes 1/(number of answers of the
  question), then everything is clipped to [0, 1]. A set with such values has them counted (`n_missing`) and its
  rows are marked.
- These are the cells and this is the weighting of every analysis below, unless a variant says otherwise.
- The labels are read from the dataset cache (`GZ2_DIR`, `pixi run fetch-data`); no vote count or fraction is
  copied into this repository (`DATA_LICENCE.md`).

## The sets

- Every row of `results/tables/approaches.csv` that has a stored prediction file for the split, under its job and
  stage (last weights stored as "same as" the kept ones are one set under both names, marked).
- The six ensembles E1-E6 of `results/tables/posttraining.csv`, rebuilt exactly as there: the plain mean of the
  members' stored predictions, each taken as the scorer takes it.
- The mean predictor: every galaxy gets the per-answer mean vote fraction of the training split
  (`vlm/splits/train_answer_means.txt`).
- Main tables: every set with a full-test file (`test`, 18,797 galaxies). The same on the test subset
  (`test_subset`, 2,000 galaxies) for every set that has only that. Every row names the set (job and stage), the
  split and the number of galaxies and cells.
- A post-training variant with no stored prediction file (recalibration, question-tree consistency) is not a set.
- The code finds the sets from the files, so sets added later enter on the next rebuild without a change.

## A1. Label-noise floor

The label y = k/n of a cell is taken as a draw around an unknown true fraction p with variance p(1-p)/n. A model
that predicted p exactly would still have expected squared error p(1-p)/n on that cell; y(1-y)/(n-1) is an
unbiased estimate of it for n >= 2. The floor is `floor_rmse = sqrt(mean over cells of that estimate)`, per
question and over all 30 answers, on the full test split and on the test subset.

Cells with n = 1 are in the metric but have no estimate. Three variants, all reported:

- (i) cells with n = 1 contribute 0 and stay in the denominator: the metric's own cells exactly, but the floor
  there is understated (the expected error of a perfect prediction at n = 1 is p(1-p), not 0);
- (ii) cells with n < 2 are left out of numerator and denominator: unbiased, on fewer cells than the metric;
- (iii) only cells with n >= 10: the cells of the scorer's `rmse_votes10`.

Variant (i) is the one on the metric's cells; it is the floor a reader compares with the reported RMSE, with the
understatement said beside it. Nothing is chosen between the variants.

Per split and per question: the number of cells, the median and the 10th / 90th percentile of n, the share of the
question's cells (n = 0 included in this count only) with n = 0, with n = 1 and with n < 10.

Per set with a full-test file (and per test-subset-only set on the subset), on the cells of each variant: `rmse`,
`floor_rmse`, `excess = sqrt(max(rmse^2 - floor_rmse^2, 0))`, and
`share_of_gap_closed = (mse_mean_predictor - mse_set) / (mse_mean_predictor - floor_mse)`, with the mean predictor
as defined above. The same share is also given with the per-answer mean label of the split in place of the mean
predictor (the best constant in hindsight); the table says which is which.

Check of the binomial model without a model fit: per question and over all answers, the floor in bins of n
(2-4, 5-9, 10-19, 20-39, 40+) next to the MSE in the same bins of the set with the lowest full-test RMSE among the
sets (a description, chosen on test). A bin where that MSE is below the floor is reported as a bin where the
floor does not hold.

Tables: `results/tables/noise_floor.csv` (split x question|all x variant), `noise_floor_by_model.csv`,
`noise_floor_by_votes.csv`.

## A2. Error decomposition and calibration

Per set, split and answer, over the scored cells of that answer, with predictions f and labels y (population
standard deviations, Pearson r):

    MSE = (mean f - mean y)^2 + (sd f - sd y)^2 + 2 sd f sd y (1 - r)

reported as `bias2`, `spread2`, `pattern`, with sd f, sd y, r and `r2 = 1 - MSE / var y`. When sd f = 0 the third
term is 0 and r is missing. The three terms must add up to the answer's MSE to 1e-9; the code stops if they do not.

Summed over the 30 answers. "The mean of the per-answer terms, so that the three terms add up to the set's overall
MSE" holds only when every answer has the same number of scored cells, which is not so here (n = 0 cells differ by
question). Both readings are reported:

- (a) the plain mean over the 30 answers: the terms add up to the mean of the per-answer MSEs, which is not the
  set's squared RMSE;
- (b) the mean weighted by each answer's number of scored cells: the terms add up to the pooled MSE, the set's
  squared RMSE.

Each must add up to its own MSE to 1e-9 (the code stops otherwise), and (b) must equal the frozen scorer's RMSE
squared to 1e-9. Per question the same, over the question's answers, both readings.

Per set and split also: `mse_best_constant`, the constant vector equal to the per-answer mean of the set's own
predictions over all galaxies of the split, as `rmse_constant` of `vlm/checks.py` defines it; and
`mse_label_mean`, the per-answer mean of the split's labels over the scored cells.

Calibration: all scored cells of all 30 answers pooled; predictions (taken as the scorer takes them, so already in
[0, 1]; the number of stored values outside [0, 1] before that clipping is reported) into 20 equal-width bins on
[0, 1] (the last bin includes 1); per bin the number of cells, the mean prediction and the mean label;
`ece = sum over bins of (count / N) |mean prediction - mean label|`. Also per question.

Tables: `results/tables/error_decomposition.csv` (set x split x answer|question|all, with the reading),
`results/tables/calibration.csv` (set x split x scope x bin).

## A3. Shared errors

Residual of set m: e_m = f_m - y over the scored cells of the full test split (all sets share these cells).

- Every pair of sets with full-test files: the correlation of e_m and e_m' over all cells three ways: Pearson
  (deviations from each residual's overall mean), Pearson after subtracting each set's per-answer mean residual (a
  shared bias does not count as agreement), and uncentred (mean(e_m e_m') / sqrt(mse_m mse_m')). Per question too.
- Reference: the pairs of the two seeds of the same config, the kept weights (and the last weights) of the
  shared-loader control runs of cnn-search and of tf-search, seeds 0 and 1. These show how alike two trainings of
  the same thing are.
- Per ensemble E1-E6 (where every member has the split): the members' MSEs, the mean pairwise correlation (each of
  the three kinds) and covariance mean(e_m e_m'), and `mse_avg = (1/M^2) sum over m, m' of mean(e_m e_m')`. That
  must equal the MSE of the ensemble (the mean of the members, scored) to 1e-9, and agree with the ensemble's
  test RMSE in `posttraining.csv` to 1e-9 in MSE; the code stops otherwise. Also
  `mean member MSE * (1/M + (1 - 1/M) rho_bar_uncentred)` and `mean member MSE / M` (uncorrelated errors).
  On the full test split, and on the test subset.
- Label noise in shared error: if both sets predicted the true fraction exactly, their residuals would be the same
  label noise and correlate fully. Per pair, `mean(e_m e_m') - floor_mse` with the floor of A1 variant (i) on the
  same cells (variant (ii) on its cells beside it): the shared error that is not label noise, in the units of MSE.

Tables: `results/tables/residual_correlation.csv` (pair x all|question), `results/tables/ensemble_algebra.csv`.

## Running

`pixi run analyses` (`search/analyses.py`), also part of `pixi run reproduce`. Reads `results/predictions/` and
the labels; writes the seven tables above.

## Revision 1: the definitions that govern every table

Appended after the text above had been hashed. Everything above this heading stays as it was hashed; where it
differs from what follows, what follows governs. Every table of these analyses is computed under this revision
alone, and every row carries `decided_after_test_scores_seen = yes`.

### What was computed under the first definitions

After the definitions above had been hashed, A1 was computed under them in full, before the decision to revise
them reached the person running the computation:
- three tables (`noise_floor.csv`, `noise_floor_by_model.csv`, `noise_floor_by_votes.csv`), on the full test split
  for every set with a stored full-test file, and on the test subset for the sets stored only there;
- three times into scratch folders, and once into `results/tables/`;
- in addition, a check of two bins of n for one set, printed and not saved.

The revised definitions below came from a statistical review of the first definitions, made apart from the
computation. The text of that review was complete before the three tables were placed in `results/tables/`, and
no number was passed from the computation to the review. Those who ran the computation had seen the numbers before
this section was appended. None of the numbers is used or published:
- the three files were moved out of `results/` into a record that is not exported;
- the rebuild step that made them was switched off until the code of this revision was ready.

A2 and A3 were not computed, and no code for them had been written. Variant (i) of the first floor (every scored
cell, with cells with n = 1 adding 0) is, by definition, equal in value to F_lo below.

### Common definitions

- **C**, the cells: those the experiment's RMSE averages over. The frozen scorer (`vlm/score.py`) counts a
  (galaxy, answer) cell when its question received at least one vote and its label is finite, and gives every such
  cell the same weight. Unasked questions (n = 0) have no label and are outside C. Counted from the labels and
  checked against the scorer's `n_cells`, C has 457,013 cells on the full test split (18,797 galaxies, 24.31 per
  galaxy) and 48,739 on the test subset (2,000 galaxies). Every quantity is computed on C, or on a named subset of
  C with every quantity of that row on the same subset.
- **n**, the volunteers: n of a cell is `<question>-gz2_total-votes`, the number of volunteers who answered that
  question for that galaxy. Because the questions form a decision tree, only volunteers whose earlier answers led
  to the question are counted. The label is `<question>-gz2_<answer>_fraction`. The dataset card describes the
  columns as "a key counting the volunteer votes for each answer (e.g. smooth-or-featured-gz2_smooth)" and says that
  "each galaxy and each question can have very different total numbers of votes". In the pinned files the counts are
  integers, the answers of a question add up to n, and the fraction is the count over n up to float32 rounding.
  The labels are therefore raw vote fractions, not weighted or debiased ones.
- **Weights**: N_a is the number of cells of answer a in C, and N is the sum of the N_a. A quantity "over all
  answers" (or over a question's answers) is `sum_a (N_a / N) * quantity_a`, never a plain mean. Where such a sum
  must reproduce the metric's MSE, it is checked in float64 to 1e-9 relative, and the code stops if it does not.
- **Strata of n**: C1 = {n = 1}, C2-9, C10+, and the finer bins 2-4, 5-9, 10-19, 20-39, 40+.
- **Intervals**: bootstrap over galaxies (all cells of a galaxy move together). There are 2,000 resamples,
  percentile 2.5 / 97.5, and seed 20180406 with numpy's `default_rng`. One set of draws per split is shared by
  every set and pair, so differences are paired.
- **Precision**: float64 throughout. The labels are stored as float32. The arrays of the file searches, the
  baseline and the later runs are float32. The text-route and encoder arrays are integers of 1/10,000. A prediction
  is taken as the scorer takes it: a value that is not finite becomes 1/k, then everything is clipped to [0, 1].
- **Sets**: as above. Every (job, stage) of `approaches.csv` with a stored file for the split. The ensembles
  E1-E6 rebuilt as the plain mean of their members. The mean predictor: per-answer training-split means,
  `vlm/splits/train_answer_means.txt`. Full-test sets go in the main rows; subset-only sets go on the test subset.

### A1. Counting-noise floor (binomial lower bound)

That is its name everywhere. It is a lower bound on the error no model can remove. Volunteers who are not
independent, or not a random sample, can only raise the true floor.

- `F_lo(S) = (1/|S|) * sum over cells of S with n >= 2 of y(1-y)/(n-1)`. Cells with n = 1 contribute 0, so F_lo
  is too low by construction.
- `F_hi(S) = F_lo(S) + (|S ∩ C1| / |S|) * min over sets m of MSE_m(S ∩ C1)`. The set that gives the minimum is
  named in the row.
- Both are computed for S = C, per question, and per stratum of n, on the full test split and on the test subset.
  The minimum is taken per S.
- Per set: MSE and RMSE on C, C1, C2-9 and C10+, and its share of squared error from each stratum.
  `excess_lo..hi = sqrt(max(MSE - F_hi, 0)) .. sqrt(max(MSE - F_lo, 0))`.
  `share_of_gap_closed = (MSE_mean_predictor - MSE) / (MSE_mean_predictor - F)` is given at F_hi and at F_lo.
  All of these carry galaxy-bootstrap intervals.
- F_hi in the bootstrap has two readings, and both are computed, each as its own interval columns:
  - (a) the minimum over sets is taken again in every resample;
  - (b) the set is fixed to the one that gives the minimum on the full sample.
  Both readings are carried by F_hi itself, by `excess_lo` (which uses F_hi), by `share_of_gap_closed` at F_hi,
  and by rho* at F_hi in A3. The point estimate is the same under both readings.
- One sensitivity row per set: the RMSE with each cell of C weighted by its n.
- Ranking of the first-comparison finals. These are the finals as `search/analysis.py` defines them: every stage
  with a full-test RMSE in its job's record, i.e. the two-hour run of each job, the second start of qwen35-08b and
  the three scored weights of the baseline.
  - (a) Ranked on C.
  - (b) Ranked on C10+ only, labelled "post hoc".
  - Each is re-ranked in every galaxy resample, and each model gets its 2.5 / 97.5 percentile rank. Rank 1 is the
    lowest MSE; ties take the average rank.
- Is the binomial model too optimistic? The best set is the stored set with the lowest RMSE on C of the full test
  split, a description chosen on test. Per answer, its cells with n >= 2 are split into 10 strata of equal count by
  the best set's prediction (ordered by prediction, then by galaxy id). In each stratum, its cell squared error is
  regressed on 1/n by ordinary least squares with an intercept. Under the binomial model the slope estimates the
  stratum's mean p(1-p), so it is compared with the stratum mean of y(1-y)n/(n-1).
  - Per question and over all answers: `ratio = sum w * slope / sum w * expected`, with w the stratum's number of
    cells, and a galaxy-bootstrap interval. Above 1 means the votes are more variable than binomial.
  - The per-(answer, stratum) values are in the table too.
  - Note: n follows the decision tree, so n can go with the galaxy's appearance. Within a stratum of the
    prediction that link is weakened, not removed.
- Per bin of n, per question and over all answers: the floor and the best set's MSE with intervals. There is an
  n = 1 row with MSE only.

Tables: `noise_floor.csv`, `noise_floor_by_model.csv`, `noise_floor_by_votes.csv`, `rank_bootstrap.csv`,
`overdispersion.csv`.

### A2. Error decomposition, own constant, signal, parsing, calibration

Per answer a, population moments over the cells of a in C:

    MSE_a = (mean f - mean y)^2 + (sd f - r sd y)^2 + sd(y)^2 (1 - r^2)

The three terms are reported as `bias2`, `scale2` and `unexplained`. When sd f = 0, r is missing, the middle term
is 0 and the last is sd(y)^2. The last term is also given as `F_a` (lo and hi, as A1 on the cells of a) plus
`rest_a = unexplained - F_a`. The overall and per-question figures are N_a/N-weighted sums. Each must reproduce the
set's MSE on the same cells to 1e-9 relative, and over all answers the frozen scorer's RMSE squared, or the code
stops.

- **Own constant.** `MSE - MSE_own_constant = sd f (sd f - 2 r sd y)` holds exactly when the constant is the mean
  of f over the same cells. Two readings, both reported:
  - (a) Per answer, the mean of f over the cells of a in C. The identity is exact and checked to 1e-9.
  - (b) The constant `vlm/checks.py` uses (`rmse_constant`, the reading the program search uses): the mean of f
    over every galaxy of the split, asked or not. The identity is then not exact; the difference is reported
    directly.
  - For each reading: r, sd f, sd y, the threshold sd f / (2 sd y), the difference with a paired galaxy-bootstrap
    interval, and the verdict "beats its own constant", "worse than its own constant" or "undecided" (interval
    crosses 0). These are given per answer and overall.
- **"Collapsed"** is replaced by three states computed separately:
  - one answer vector for every galaxy (every row identical after rounding to 4 decimals, as `vlm/checks.py`
    counts identical rows);
  - within the margin of its own constant (RMSE within 0.002 of the RMSE of its own constant, reading (b), the
    margin of `at_constant_answer`);
  - unreadable (more than 50 % of its stored values not numbers).
- **Signal.** Per set, the N_a/N-weighted mean of the per-answer r, with an interval. Also the RMSE after a
  per-answer straight line fitted by least squares on the set's own validation predictions and applied to test,
  clipped to [0, 1]. This is the rule of `search/posttraining.py`'s recalibration, on predictions taken as the
  scorer takes them. The fit uses the validation pool (2,000) where its file exists. Where only the 300 validation
  galaxies exist, it is computed on those and labelled with that number; both are given where both exist. Without
  validation predictions there is no fit, and the row says so. This is reported for every prompt-side set
  (stages o, d, b, p, t and p_superseded) and also for every other set that has validation predictions.
- **Parsing**, for every text-route set (the same stages): the share of stored values that are not numbers; the
  RMSE on C restricted to parsed cells; the RMSE as scored (unparsed = 1/k); and the RMSE with unparsed cells
  filled with the training mean instead. The parsing rule and the fill-in rule are quoted from the code in the
  table's note.
- **Calibration.** Bins centred on k/20: [(k - 0.5)/20, (k + 0.5)/20), k = 0..20. The first bin starts below 0, the
  last ends above 1, and a value on an edge goes to the upper bin. For each answer and bin: count, mean prediction,
  mean label. Pooled over answers with N_ab/N weights, and per question. `REL = sum_a sum_b (N_ab / N) (mean f_ab -
  mean y_ab)^2` in MSE units, with an interval; the absolute ECE with the same weights is a secondary column.

Tables: `error_decomposition.csv`, `own_constant_test.csv`, `prompt_signal.csv`, `parsing.csv`, `calibration.csv`.

### A3. Shared mistakes, with the shared label noise taken out

Residuals `e_m = f_m - y` on C, and `S_mm' = mean over C of e_m e_m'` (so S_mm = MSE_m).

- **Pairs.** For every pair of full-test sets:
  - the raw correlation `S_mm' / sqrt(S_mm S_m'm')`;
  - the corrected `rho* = (S_mm' - F) / sqrt((S_mm - F)(S_m'm' - F))` at F = F_lo and at F = F_hi of A1, on the
    same cells;
  - galaxy-bootstrap intervals for all three;
  - the same on C10+, where F_lo = F_hi.
  rho* is missing where S_mm - F <= 0 for either set.
- **Same-recipe pairs** are marked "same recipe, different seed": a reference, not a ceiling. They are the kept
  weights, and the last weights, of the two seeds of the CNN control, of the transformer control, and of each
  more-data run with two seeds.
- **Ensembles** E1-E6, in float64 from the members on the full test split and the test subset:
  - `MSE_avg = F + (1/M^2) sum_{m,m'} (S_mm' - F)`, checked to 1e-9 relative against the ensemble's MSE computed
    from the mean of its members, and against the test RMSE of `posttraining.csv` squared. The code stops if
    either check fails.
  - The ambiguity decomposition `MSE_avg = mean_m MSE_m - mean_m mean((f_m - f_bar)^2)`, with its diversity term.
  - The idealised `F + mean_m (S_mm - F) / M` ("if the members' errors against the true fraction were
    unrelated"), at F_lo and F_hi.
  - Averaging guarantees only `MSE_avg <= mean member MSE`, which is why an ensemble can lose to its best member.

Tables: `residual_correlation.csv`, `ensemble_algebra.csv`.

### A4. Winner's curse on the 300 selection galaxies, without the test split

The rows cover every search winner with stored predictions on the 2,000-galaxy validation pool:
- the winners of the searches over programs;
- the winners of the config-and-program searches;
- the training searches where their winners were scored on the pool.

For each: the RMSE on the 300 galaxies that drove the choice, the RMSE on the other 1,700 pool galaxies, and the
difference with a paired galaxy bootstrap. The same is given for the given starting program where it has pool
predictions. For each kind of run, the table states which galaxies its decisions read, taken from its records.
Where the 1,700 were also read by a decision (kept checkpoints chosen on the whole pool, or the trial runs of the
proposer's optimisation), it says so and the row has no difference. Also, wherever the records hold two scoring
passes of the same program on the same galaxies, their difference is reported: that is the scoring noise a
validation gain must beat.

Tables: `winners_curse.csv`, `scoring_repeatability.csv`.

### A5. Leakage check for the more-data runs

Counts from the split manifest (`extra/splits/`) and the cross-match (`extra/crossmatch.py`):
- (a) the training rows of the other campaigns within 3 arcsec, and within 60 arcsec, of any Galaxy Zoo 2 test
  galaxy and of any Galaxy Zoo 2 validation-pool galaxy (expected 0; the numbers are printed);
- (b) where the sky twins of the Galaxy Zoo 2 test galaxies are: in each campaign's published test split, in its
  training rows, or dropped;
- (c) the "dropped" counts of the manifest reconciled with the two radii.
If any count in (a) is not 0, the analyses stop there.

Table: `leakage_check.csv`.

### Order

A1, then A5, A2, A3, A4.

## Revision 2: gaps in Revision 1 closed, and three further views (A6, A7, A8)

Appended after Revision 1 had been hashed. Everything above stays as it was hashed. Where this section differs
from Revision 1, this section governs the tables it names. All other tables stay as Revision 1 defines them.

### What existed when this was appended

All five analyses of Revision 1 had been computed under Revision 1 and reported to the person directing the
experiment, in this order: A1, A5, A2, A3, A4. Their tables were in `results/tables/`, and the README section
describing them had been written. The numbers of those tables were therefore known when this revision was
written. Its additions (the five gaps below, and A6, A7 and A8) are views chosen after those numbers had been
seen. Every table they write says so, in addition to `decided_after_test_scores_seen = yes`.

### Gap 1. A4: only pool galaxies that no decision of that kind of run read

The pool ids are positions 1 to 2,000 in `vlm/splits/val_ids.txt`. "The 300" are ids 1-300.

Which pool ids each kind of run's decisions read, established from the code and the records:

- **Search over programs (variant A; stages `p`, `p_superseded`).** The winner is the scored candidate with the
  lowest RMSE on ids 1-300 (`search/program_search.py`, `winner_of`, on `val_n = 300`). No other decision reads
  the pool. Unused: ids 301-2,000.
- **Config-and-program search (variant B; stage `t`).**
  - The winner is chosen on ids 1-300.
  - The kept reading of its 2-hour run, and the choice of the program before or after GEPA, are both made on
    ids 301-600 (the second 300; `search/program_run.py` split `val_second`; `search/text_search.py`).
  - Unused: ids 601-2,000. This is the rule of this revision (Revision 1's tables already used it). Variant B
    rows compare ids 1-300 with ids 601-2,000. Ids 301-600 are shown separately, beside the unused ids.
- **Later 2-hour runs (stages `*_kept`, `*_kept_tta`, `*_last` of the CNN, transformer and image-encoder jobs).**
  - The search chose the config on ids 1-300.
  - The run's readings are scored on all 2,000, and its kept reading is the lowest of them.
  - The run's decisions therefore read every pool id, and nothing is unused: no row for `*_kept`, `*_kept_tta`
    or `*_last`.
  - A second reading, also computed: the last weights involve no choice of their own, so for `*_last` alone ids
    301-2,000 are treated as unused, and the row is labelled "per weights, not per run".
- **Runs of the search with the optimised proposer (jobs `*-dspy`).**
  - The proposer's optimisation scored its metric calls on ids 301-2,000 (`search/proposer_gepa.py`: "RMSE on
    the 1,700 galaxies of the validation pool that are not the first 300").
  - The search chose on ids 1-300, and the kept reading on all 2,000.
  - Nothing is unused: no row, in either reading.
- **Given programs.** No predictions on the pool are stored: no row of numbers.

Rows report the RMSE on the selection ids, the RMSE on the unused ids, and their difference with a paired galaxy
bootstrap (stratified, each group of ids resampled within itself, one set of draws shared by every row).

**Re-selection bootstrap for the program searches (variants A and B).**
- The candidates' per-galaxy predictions on the 300 are not stored in `results/`. They are stored, for every
  scored candidate, in the searches' working records on the machine that ran them (one file of 300 rows per
  scored candidate, outside `results/`). The re-selection is computed from those files. The table says so, and a
  rebuild from `results/` alone cannot remake it.
- In each of 2,000 resamples of the 300 (same seed), the winner is picked again among that search's scored
  candidates: the lowest RMSE on the resample, a tie going to the earlier round.
- Reported:
  - the share of resamples in which the actual winner is picked again;
  - the number of distinct candidates picked.
- Optimism, in two readings, both computed:
  - (i) over the resamples in which the actual winner is picked again: its RMSE on the resample minus its RMSE on
    the unused ids (the only program with predictions outside the 300), with the number of such resamples;
  - (ii) for every resample: the picked candidate's RMSE on the resample minus its RMSE on the galaxies of the 300
    that the resample did not draw (out-of-resample, available for every candidate).

### Gap 2. A1: rank bootstrap with a training-seed term

The ranking of the first-comparison finals (on C, and post hoc on C10+) is reported twice:

- (a) galaxy resampling only, as in Revision 1;
- (b) the same resamples, with an independent normal shift added to each model's RMSE in each resample, with
  standard deviation s_seed.

s_seed is the pooled single-run standard deviation of the full-test RMSE over the same-recipe seed pairs:
`s_seed^2 = mean over pairs of d^2 / 2`, with d the difference of the two seeds' RMSE, and degrees of freedom = the
number of pairs. The pairs are the seed pairs of A3: the CNN control, the CNN more-data run on all campaigns, the
transformer control and the transformer more-data run on all campaigns, each as kept weights and as last weights.
Two readings, both computed:

- (b1) the four kept-weight pairs (4 degrees of freedom);
- (b2) all eight pairs. They are not independent, since kept and last come from one run; the table gives 8 as the
  count of pairs, not as independent degrees of freedom.

(b) is labelled "assumes the other models vary between seeds as these two recipes do; not measured for them".
The pairs, the pooled value and its degrees of freedom are in the table. The shift is drawn with
`default_rng(20180406 + 1)`.

### Gap 3. A5: second images of Galaxy Zoo 2 training galaxies

Also counted: training rows of the other campaigns (those the more-data runs read) within 3 arcsec of a Galaxy Zoo
2 training galaxy, per campaign. This is not leakage. It measures how much of the extra data is new images of
galaxies already in training. Galaxies are counted too, both ways: distinct Galaxy Zoo 2 training galaxies with
such a row, and distinct extra rows.

### Gap 4. A2: argmax accuracy in the parsing table

Added for every text-route set, beside the same for the mean predictor, per question and as a plain mean over
questions. It is the share of galaxies, among those where the question has n >= 10, whose answer with the highest
predicted fraction (after the scorer's fill and clip) is the answer with the most votes. Ties go to the answer
listed first, on both sides: the rule of `top_answer_metrics` in `search/approaches.py`. A second reading, also
computed, leaves out the galaxies whose top vote is tied. Each column says how many galaxies it covers.

### A6. Errors in units of the counting noise, and a likelihood on the vote counts

For every set with full-test predictions (full test split; subset-only sets on the test subset). The cells are
those of C with n >= 2, and separately those with n >= 10. Results are per question and over all answers
(weighted by cells).

- **Normalised residual.** `z = (y - f) / sqrt(f_c (1 - f_c) / n)`, with `f_c = clip(f, 0.01, 0.99)` and f as
  the scorer takes it. Reported:
  - the mean of z^2, with a galaxy-bootstrap interval. About 1 means the set is at the counting limit under the
    binomial model.
  - the number of cells whose f was clipped.
  Clipping bounds the weight of confident wrong answers.
- **Multinomial log-likelihood of the vote counts.** Per question, the predicted fractions are clipped to
  [0.001, 1] and divided by their sum within the question. The negative log-likelihood is `-sum k_a log p_a`,
  with the counts `k_a = round(y_a n)`; the code stops if any `y_a n` is more than 1e-3 from an integer.
  - Reported: summed over galaxies, divided by the sum of n, i.e. the mean negative log-likelihood per vote, with
    a galaxy-bootstrap interval.
  - Beside it: the same for the mean predictor, and for the label itself (`p = y`, the entropy of the observed
    fractions, `0 log 0 = 0`: the lower limit).
  - Cells: galaxies whose question has n >= 2 (and separately n >= 10).
  - This is a multinomial reading, not the Dirichlet-multinomial used elsewhere in the literature. No model here
    was trained on it.
- **Accuracy on confident subsamples.**
  - Population: per question, the galaxies with n >= 20 on that question whose leading answer has a vote share
    of at least 0.8 (no ties are possible).
  - Reported: the share whose predicted leading answer (ties to the first-listed answer) is that answer, with
    the number of galaxies.

Tables: `normalised_errors.csv`, `count_likelihood.csv`, `confident_accuracy.csv`.

### A7. Predictions and labels multiplied down the question tree

**The tree.** It is taken from the repository's tree (`FOLLOW_UP` in `search/program_api.py`, the Galaxy Zoo 2
decision tree). The dataset documentation says only that "the questions asked depend on the previous answers". The
path of every question, i.e. which answers lead to it:

- smooth-or-featured: the first question (reached by all).
- how-rounded: smooth-or-featured = smooth.
- disk-edge-on: smooth-or-featured = featured-or-disk.
- bulge-shape: disk-edge-on = yes.
- bar: disk-edge-on = no.
- has-spiral-arms: bar = yes or no.
- spiral-winding: has-spiral-arms = yes.
- spiral-arm-count: spiral-winding = any answer.
- bulge-size: has-spiral-arms = no, or spiral-arm-count = any answer.
- something-odd: bulge-size = any answer, or how-rounded = any answer, or bulge-shape = any answer.

So every galaxy that is not an artifact reaches something-odd. In the test labels, the mean share of the first
question's volunteers who reached something-odd is 0.965; the mean share who did not answer artifact is 0.965.

**Labels.** `y_cum(a) = k_a / n_root`, with n_root the votes on smooth-or-featured: the observed share of all of
the galaxy's volunteers who chose a.

**Predictions.** `f_cum(a) = f(a) * reach(q)` for a's question q, with `reach(first) = 1` and
`reach(q) = sum over the answers (p, b) that lead to q of reach(p) * f(b)`. Where one answer leads to q this is the
product along the path; where several do, it is the sum over them. Two readings, both computed:

- (i) f as the scorer takes it (fill, clip);
- (ii) f divided by its sum within each question first (a question summing to 0 keeps 1/k).

**What is scored.** All 30 answers of every galaxy are in the score, with unreached questions at y_cum = 0. Reported
for every set with full-test predictions, and for the mean predictor scored the same way:

- the RMSE on the full test split;
- the ranking of the first-comparison finals under it, beside their ranking under the experiment's metric.

The table's note says: 30 answers not 37, raw not user-weighted fractions, the published test split of this
dataset and not the challenge's sample. These numbers are NOT comparable with published challenge scores. They
show only how much of the difference between about 0.17 here and about 0.07 there is the scoring rule.

Table: `cumulative_scoring.csv`.

### A8. One population check

**Metadata.** The dataset has no redshift, size or brightness column. Besides the vote columns it holds `id_str`,
`ra`, `dec`, `dataset_name` (always "gz2") and `summary`.
- `summary` is a morphology class derived from the votes ("smooth_round", "unbarred_spiral", "barred_spiral",
  "smooth_cigar", "edge_on_disk", "featured_without_bar_or_spiral", or empty).
- Binning by it would bin by the labels themselves, so it is not used.

**The check, unbinned, on the full test split** (every set with full-test predictions, and the mean predictor):

- Bar: among galaxies whose bar question has n >= 10, the volunteers' bar fraction (mean of the "bar: yes"
  share) and each set's predicted fraction (mean of its "bar: yes" value), and their difference with a
  galaxy-bootstrap interval.
- Spiral arms: the same for "has spiral arms: yes". Two readings for which galaxies count, both computed:
  - (i) n >= 10, as for the bar;
  - (ii) every galaxy asked (n >= 1).

The note says that raw volunteer labels carry a known classification bias with distance. Agreement with the
volunteers is agreement with what volunteers said, not with the galaxies' true morphology.

Table: `population_check.csv`.

### Order

A2 and A3 again (Revision 1, plus the argmax columns of gap 4), then A4 as revised (gap 1), then A1's rank
bootstrap with the seed term (gap 2) and A5's second images (gap 3), then A6, A7, A8.

## Revision 2, addendum: a third reading of A7's root count

Added after `cumulative_scoring.csv` had been computed under readings (i) and (ii) of A7, and after its numbers had
been seen. The reason is in the labels. In 193 galaxies of the test split, a later question has 1 or 2 more votes
than the first question (smooth-or-featured). As a result, 15 values of `y_cum = k_a / n_root` lie above 1. Where a
definition does not fit the labels, every reading is computed, so A7 gets a third one:

- (iii) `n_root` = the largest vote count over the galaxy's ten questions, in place of the votes on the first
  question. Labels: `y_cum(a) = k_a / n_root`. Predictions: as in (i), the shares as the scorer takes them,
  multiplied down the tree.

Readings (i) and (ii) stay as they are. The table adds:
- the RMSE under (iii), with its interval;
- the ranking of the first-comparison finals under (iii);
- how many label values differ between (i) and (iii).

## A2 addendum: a resample in which an answer's prediction is constant

Added after `prompt_signal.csv` and `error_decomposition.csv` had been computed and their numbers seen; every row
still carries `decided_after_test_scores_seen = yes`. It corrects a defect in the code. Nothing above is changed.

### The defect

Some sets predict one value for an answer on every galaxy but one to six. A bootstrap resample that does not draw
those galaxies sees a constant prediction for that answer, so its correlation r in that resample is 0/0. The
resampled sums are centred on the full-sample mean, so rounding left a covariance of about 1e-21 while the
variance was clipped to 0, and r came out as plus or minus infinity instead of undefined. The interval of
`mean_r_missing_as_0` turned that infinity into the largest float, and 11 of its bounds came out near 1e306 or
1e307. Two other bounds looked like ordinary numbers and were also wrong: the lower bound of `qwen35-9b/p`
(-0.0007 where the corrected value is near 0.137) and the upper bound of `lfm25-vl-16b/o` (0.0031 where it is
near 0.0012). The interval of `mean_r` handled the same resamples inconsistently: those with an infinite r were
left out, and those with an exact 0/0 were counted with r = 0 and their weight kept.

Ten sets are affected, all on the full test split; no set of the test subset has such a resample:
`gemma4-e2b/b`, `lfm25-vl-16b/o`, `lfm25-vl-450m/p`, `qwen35-08b/f`, `qwen35-4b/d`, `qwen35-9b/d`, `qwen35-9b/p`,
`smolvlm-256m/p`, `smolvlm2-22b/b`, `smolvlm2-22b/p`.

### What the definition does not say, and the readings

The definition of the signal (A2 above) does not say what a resample counts for an answer whose prediction is
constant over the galaxies drawn in that resample, though not over all galaxies. Such a resample is detected
exactly, with no tolerance: no drawn galaxy that was asked the question has a prediction other than the answer's
most frequent value (or, where that test cannot decide, the drawn values are compared directly). Both quantities
get every reading:

- `mean_r_missing_as_0`:
  - its own definition applied in each resample: that answer counts with r = 0 (columns `mean_r_missing_as_0_lo`,
    `mean_r_missing_as_0_hi`);
  - those resamples left out of the percentiles (columns `mean_r_missing_as_0_lo_resamples_left_out`,
    `mean_r_missing_as_0_hi_resamples_left_out`).
- `mean_r`:
  - its own rule applied in each resample, as the point estimate does: that answer is left out of that resample
    and the weights of the others are renormalised (columns `mean_r_lo`, `mean_r_hi`);
  - that answer counted with r = 0 and its weight kept (columns `mean_r_lo_counted_as_0`,
    `mean_r_hi_counted_as_0`).
- `n_resamples_answer_constant`: in how many of the 2,000 resamples at least one answer is constant over the drawn
  galaxies while it is not constant over all of them (0 for the other sets).

A correlation is never passed through a replacement of infinities or missing values; any value that is not finite
and not explained by such a resample stops the code.

`error_decomposition.csv` keeps its values. For a single answer, the scale and unexplained parts of a resample in
which r is undefined cannot be computed, so that resample can only be left out, as it already was. The note of
each affected row says how many resamples were left out; a question or "all" row that loses resamples because of
one of its answers says so too, and keeps its values.

### Bounds superseded by the defect

The former bounds of the ten rows, superseded:

- `gemma4-e2b/b`: mean_r [0.23614718107816587, 0.2474245289451868]; mean_r_missing_as_0 [-7.133689847730892e+306, 7.134020484086738e+306]
- `lfm25-vl-16b/o`: mean_r [-0.01652324820015203, 0.0016721556167242342]; mean_r_missing_as_0 [-4.3442830665169565e+306, 0.0031259608546674077]
- `lfm25-vl-450m/p`: mean_r [-0.0014781679342744844, 0.006559417269916466]; mean_r_missing_as_0 [-0.0010305639149023554, 0.004580544105245183]
- `qwen35-08b/f`: mean_r [-0.004787833907162867, 0.009846583322331801]; mean_r_missing_as_0 [-7.401124004478392e+306, 7.408459948769776e+306]
- `qwen35-4b/d`: mean_r [0.12633510975607298, 0.13465716265419259]; mean_r_missing_as_0 [-7.092288887542591e+306, 7.401709242876073e+306]
- `qwen35-9b/d`: mean_r [0.13088885359752458, 0.14082098239764615]; mean_r_missing_as_0 [0.12455791613678797, 0.13413336304683085]
- `qwen35-9b/p`: mean_r [0.14421254400838004, 0.16082046124204613]; mean_r_missing_as_0 [-0.0006649814319547065, 0.1539572463100119]
- `smolvlm-256m/p`: mean_r [-0.001995592430353228, 0.003470684693903245]; mean_r_missing_as_0 [-3.569572472572625e+306, 2.461228833646447e+307]
- `smolvlm2-22b/b`: mean_r [0.0038861225122161953, 0.010056293101714587]; mean_r_missing_as_0 [-7.405865312994652e+306, 7.404579628508722e+306]
- `smolvlm2-22b/p`: mean_r [0.0025234854914301303, 0.00880179024683379]; mean_r_missing_as_0 [0.0023819973221216066, 0.008457388069290089]

Every other set keeps its bounds to the last digit.

## Revision 2, addendum: the search candidates' predictions are stored in `results/`

Added after `winner_reselection.csv` had been computed and its numbers seen; every row carries
`decided_after_test_scores_seen = yes`. It corrects the first item of "Re-selection bootstrap for the program
searches (variants A and B)" under Revision 2, gap 1, which says that the candidates' per-galaxy predictions on the
300 are not stored in `results/` and that a rebuild from `results/` alone cannot remake the table. They are stored:
every scored candidate's predictions on the 300, as the search's own scoring pass wrote them, are in
`results/predictions/search_candidates/<job>/<variant>/round_<NN>.val.npz`, listed with their source and sha256 in
`results/predictions/search_candidates/MANIFEST.csv`, in the encoding of every other prediction file (integers in
units of 1e-4). They were added so that the re-selection is rebuilt from `results/` like every other table;
`winner_reselection.csv` is computed from these stored files. The stored values of all 270 files equal their scoring
files' values bit for bit (the export checks this for each file, and a separate comparison found no difference), so
each of the 40,000 picks (2,000 resamples for each of the 20 searches) is the one the scoring files give. The
selection rule, the resamples and the readings are unchanged.

## A1 addendum: two readings of "the first-comparison finals"

Added after `rank_bootstrap.csv` and `cumulative_scoring.csv` had been computed and their numbers seen, and before
the second reading below was computed; every row carries `decided_after_test_scores_seen = yes`. Nothing above is
changed.

A1 ranks "the finals as `search/analysis.py` defines them: every stage with a full-test RMSE in its job's record,
i.e. the two-hour run of each job, the second start of qwen35-08b and the three scored weights of the baseline".
When this was written, the rule and the list after "i.e." named the same sets. They no longer do. The prompt-side
and program stages (o, d, b, p, t) have since been scored on the full test split and recorded, so the rule now
names 59 sets, while the list names 17: the stage `f` of the thirteen jobs (`cnn-search`, `tf-search`,
`enc-dinov3`, `enc-siglip2` and the nine vision-language jobs), `qwen35-08b/f_second_start`, and the three scored
weights of the baseline. The text does not say which of the two governs, so both are computed:

- the rule's reading: every stage with a full-test RMSE in its job's record, without the later runs. These are
  the rows as they stood (59 sets when this was appended; the count grows as stages are scored);
- the list's reading: the 17 sets named after "i.e.".

Every reading of A1's ranking (a, b1, b2; on C, and post hoc on C10+) and every ranking of A7 (the experiment's
metric and readings (i), (ii) and (iii)) is given under both. The galaxy resamples and the seeds are the same. The
seed-term draws of b1 and b2 come from the same seed but are drawn for the sets ranked in each reading, so a set's
seed term is not the same number in the two readings. In `rank_bootstrap.csv` each row names its reading and the
number of sets ranked. In `cumulative_scoring.csv` the ranks under the list's reading are added as columns, empty
for a set outside the 17. No rank is carried from one reading to the other.
