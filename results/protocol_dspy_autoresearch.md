# Protocol for the DSPy + search variants and for the full-test scores of the prompt rows

Written before any test prediction was read for any step named here. The sha256 of this file was noted
outside the repository at that point. The file is written in parts: a part is appended, and the new sha256
noted, before the work of that part starts and before any test prediction of that part exists. A later
change to a part that already stands is appended at the end as a numbered revision and never rewrites what
stands above it.

Parts in this file so far: common rules; variant A (the search over programs, no training); the full-test
scores of the prompt rows. Still to be appended, each before its work starts: variant B (text route trained,
config and program searched together) and variant C (the two file searches with an optimised proposer).

## What these steps are, and what that does to their meaning

Everything here was decided after test scores had been seen: the test-subset scores of every prompt stage
and of every final, and the full-test scores of the finals. So nothing below is a pre-planned test. Every
table row of these steps says so (`decided_after_test_scores_seen = yes`).

What is fixed here before any test read of a part: what a candidate may and may not be, how the winner is
chosen, what it is compared with, and what counts as better. Every variant and every comparison named below
is reported, whatever it scores. A step that cannot be run (no machine, the proposer no longer available,
weights not kept, the budget) is reported as a row marked not run, with the reason.

## Common rules

- Models: the nine vision-language jobs of `results/jobs/` (`gemma4-e2b`, `lfm25-vl-16b`, `lfm25-vl-450m`,
  `qwen35-08b`, `qwen35-2b`, `qwen35-4b`, `qwen35-9b`, `smolvlm-256m`, `smolvlm2-22b`), each at the model
  revision its job record pins; `qwen35-9b` in 4-bit as before. PyTorch and PEFT, as in every earlier step
  of these jobs.
- Data: Galaxy Zoo 2 at the pinned revision; the splits of `vlm/splits/` unchanged. "The 300" are the first
  300 ids of `vlm/splits/val_ids.txt`, "the validation pool" all 2,000 ids of that file, "the test subset"
  the 2,000 ids of `vlm/splits/test_subset_ids.txt`, "the full test split" all 18,797 test galaxies.
- Scores: the frozen scorer (`vlm/score.py`), unchanged: pooled RMSE over the cells whose question has at
  least one vote; a value that is missing becomes 1/k (k = number of answers of its question); values are
  clipped to [0, 1]; nothing is renormalised by the scorer.
- A prediction is an array of 30 values per galaxy. Where the model's reply gives no value for an answer the
  prediction holds "no value" there, and the scorer's 1/k rule applies. No step may put a number of its own
  in such a place.
- For every scored prediction the records also hold: the number of values without a parsed answer, and the
  constant-answer score (the RMSE of the same prediction with each answer replaced by its mean over the
  galaxies), as for the earlier prompt stages. A prediction whose RMSE is within 0.002 of its constant-answer
  score is called collapsed to a constant, as in `results/tables/approaches.csv`.
- Comparisons are paired: `paired_bootstrap` of `search/analysis.py`, 10,000 resamples of the galaxies,
  generator seed 0, 2.5 and 97.5 percentiles of the difference in RMSE (first named minus second named).
  **Better** means the whole interval lies below zero; **worse** means it lies above zero; otherwise the
  two are **not told apart**. Nothing else is called better or worse. There is one such comparison per
  model and no correction for there being nine of them; the tables give all nine and the count of each
  verdict, and no pooled test over models is made.
- "Predicting the mean": for every galaxy the same 30 values, the mean of each answer over the training
  labels (the training split without the validation pool, cells whose question has at least one vote),
  scored like any prediction.
- The proposer is the same external setting as in the earlier searches and is not named here; its setting is
  recorded beside every candidate. No test galaxy, test label or test score is ever in anything the proposer
  or an optimiser is shown.

## Variant A: the search over programs (no training)

### What is searched

For each model, 20 candidates in 5 generations of four. A candidate is one Python file that holds a DSPy
program (a `dspy.Module`) and, if it wants one, an optimisation step for that program with its settings.
For each generation the proposer is shown every earlier candidate of that model with its idea, its file,
its validation score, its counts and its failure, if any, and writes the generation's four files in one
reply, so siblings do not see each other's results. The four may run one after another on one machine or
side by side on several; the records say which.

The first candidate of every model is given, not proposed: the single-call program of the earlier DSPy
prompt stage with that model's stored optimised prompt (`results/jobs/<job>/prompts/d.txt`), no
optimisation step. It measures the earlier stage inside this harness. The other three places of the first
generation and all later generations are proposals. The given candidate counts among the 20.

### What a candidate may do

It may change how the model is asked and how its replies are read: one call per question instead of 30
numbers at once; walking the question tree; examples (galaxy image with its vote fractions written out)
placed in the request, chosen by a DSPy optimiser; instructions written or rewritten by a DSPy optimiser
(GEPA, MIPROv2, bootstrapped few-shot); reading the probabilities of answer tokens instead of written
percentages; several sampled replies averaged; a different parser.

Its optimisation step may use only the program pool: 2,000 galaxies of the training split (validation pool
excluded), drawn once with a fixed seed and written to `vlm/splits/program_pool_ids.txt` before the first
candidate runs. Images and labels of those galaxies are handed to the candidate by the harness; a candidate
has no other access to the dataset.

Arithmetic on the model's outputs is limited to: turning percentages into fractions; the expected value
over the probabilities of answer tokens; the plain mean of repeated replies or calls; dividing a question's
values by their sum; clipping to [0, 1]; and combining the answers of a parent question and its follow-up
questions only where that is needed to state what was asked (no reweighting).

### What a candidate may not do

- Change weights: no training, no adapter, no gradient step. The model is the one shipped, served by the
  harness.
- Fit or carry numeric parameters of its own: no fitted linear readout, no calibration layer, no table of
  typical values, no constant blended into an answer, no fallback number for an unparsed answer. The only
  things learned are instruction text and the choice of examples.
- Read the validation pool, the test split, the split files or the dataset by any route other than the
  program pool handed to it.

A source check runs before a candidate gets its budget and rejects a file that: imports a numerical fitting
or training library or calls one of their fitting functions (least squares, curve fitting, minimisers,
regression or classification estimators, optimisers of weights, backward passes, adapter libraries); holds
a literal list or array of more than five numbers; opens files or the dataset itself; or names the
validation or test splits. A rejected file goes back to the proposer with the reason, at most twice; every
version and every reason is kept; a file still rejected is a failed candidate and counts among the 20.

The source check cannot prove the arithmetic rule. So before the winner of a model is scored on anything
but the 300, its file is read against the rules above and the reading is written to
`results/jobs/<job>/program_search/winner_check.json`. A winner that breaks a rule is disqualified, the
record says why, and the candidate with the next-lowest validation RMSE takes its place and is read the
same way.

### Budget of a candidate

- 20 minutes of wall clock on one L4 for the candidate's optimisation step, from its start; the model's
  loading time is not counted. During the step the candidate hands the harness its current best program
  whenever it likes. At 20 minutes the step is stopped and the last program handed over is the candidate;
  if none was handed over, the program as written in the file. A candidate without an optimisation step
  uses none of this time.
- Then the harness scores that program on the 300, in at most 20 minutes. A program that needs longer is a
  failed candidate ("too slow to score") with no validation score.
- A candidate that fails a short trial (20 program-pool galaxies) goes back to the proposer with the
  error, at most twice; a crash during the real run is a used candidate, logged as failed.
- The model's replies come from the harness's own endpoint: greedy decoding by default; sampled replies
  only with seeds the harness sets and records; at most 512 new tokens per call.

### Selection and what is saved

The winner of a model is the candidate with the lowest RMSE on the 300 among those that were scored; a tie
goes to the earlier candidate. The 300 were also the selection set of every earlier search, and the winner
is the best of up to 20, so its score on the 300 is flattered; no conclusion is drawn from it.

The winner is saved under `results/jobs/<job>/program_search/` as it was scored: its file, and the
instructions and examples its optimisation step produced (the example galaxies by id), so that scoring it
again needs the model and no proposer. Every candidate is recorded as the earlier searches record theirs
(generation, place, what the proposer had seen, its one-line idea, the file and its difference from the
file it was based on, ids read, seconds of each phase, failures, the proposer's setting), with its number
of unparsed values and its constant-answer score.

### What is scored, once

After the search of a model is over and its winner has passed the reading: the winner's predictions on the
validation pool (2,000), on the test subset and on the full test split, each computed once. No candidate
other than the winner (or its replacement after a disqualification) is ever run on test galaxies.

### Comparisons

Per model, on the test subset (the one split every prompt row has):

- **primary**: the winning program against the earlier DSPy prompt (stage `d`);
- secondary: the winning program against predicting the mean;
- secondary: the winning program against the DSPy prompt on a trained adapter (stage `b`), for the models
  that have a stage `b` prediction on the test subset.

The same three on the full test split wherever both predictions exist there. A model whose winner is the
given first candidate is reported as "the search found nothing better on the 300", and its comparison with
stage `d` is still computed (it then measures how far the same prompt scores apart in the two harnesses).
A winner that is collapsed to a constant is reported as collapsed beside its verdict.

Also reported per model, without a verdict: the best validation RMSE after each candidate (the search
curve), the number of failed candidates by reason, and the given first candidate's score on the 300 beside
the earlier stage's recorded score on the 300.

## Full-test scores of the prompt rows

For each of the nine models, predictions on the full test split (18,797) for:

- stage `o`, the plain prompt, and stage `d`, the earlier DSPy prompt: the model as shipped with the stored
  prompt text (`results/jobs/<job>/prompts/`), unchanged;
- stage `b`, the DSPy prompt on a trained adapter: only where the adapter of that stage still exists;
  otherwise a row marked not run, adapter not kept. No adapter is trained again for this;
- the winning program of variant A, and the final of variant B (their own parts say when).

Rules: the stored prompt, the parser and the decoding settings of the stage's own record are used
unchanged (greedy decoding, the recorded limit of new tokens); nothing is tuned; each prediction is
computed once. Order: winning programs and stage `d`, then stage `o`, then stage `b`. What is run is what
the budget table of these steps allows; a row that is left out for the budget is marked not run with that
reason, and which rows those are is not decided by any score.

The test-subset numbers already in the tables stay as they are. Because replies can depend on how requests
are batched, the full-test pass is also scored on the 2,000 galaxies of the test subset it contains, and
that number is shown beside the stored test-subset number of the same stage, with the count of galaxies
whose 30 values are identical in both. A difference is reported, not repaired.

With these predictions the comparisons of variant A are repeated on the full test split, and stage `d`
against stage `o` and stage `d` against predicting the mean are reported per model, on the test subset and
on the full test split.

## What is written

- `results/tables/program_search.csv`: every candidate of variant A (and later of variant B) with what the
  records hold for it.
- `results/tables/program_search_comparisons.csv`: every comparison named above, per model and split, with
  both RMSEs, the difference, its interval and the verdict; and per comparison the count of each verdict
  over the models.
- New rows in `results/tables/approaches.csv` for the winning programs and for the full-test scores.
- Predictions under `results/predictions/` like the rest, so that every number above is rebuilt without a
  GPU.

## Variant C: the two file searches with an optimised proposer

Appended before any work of this variant started: no search of this variant had been run, no trial run made
and no instruction optimised.

### The three searches of each network

For each of `cnn-search` and `tf-search`:

- **original**: the search already stored in `results/jobs/<job>/` (its 20 candidates, its long runs and
  their scores). Nothing of it is run again.
- **repeat, plain proposer** (`<job>-repeat`): the same search run once more, unchanged: the same harness
  (`cnn/harness.py`), the same given first files, the same request text to the proposer, the same proposer
  setting, 20 candidates of 20 minutes in generations of up to four, the same source check, trial run and
  repairs, selection on the 300.
- **optimised proposer** (`<job>-dspy`): the same search, except that the request to the proposer is made
  by a DSPy program whose instructions were optimised beforehand as described below. Everything else as in
  the repeat.

Each of the two new searches is followed by one 2-hour run of its winning file from scratch with the
file's own input code, readings on the validation pool every 5 minutes and the reading with the lowest pool
RMSE kept: the same procedure as the own-input best-validation run of the original search (`f_bestval`,
`results/protocol_phase3.md`), which is the original's entry in the comparison. Kept and last weights of the
two new runs are scored once on the test subset and on the full test split.

### The proposer as a program

A DSPy module with one predictor. Inputs: the fixed background text of the search (what a file must obey,
the harness interface), the table of every earlier candidate (idea, family, RMSE on the 300, failure), the
files the plain search shows the proposer, the number of files wanted and the number of candidates left.
Output: the reply in the plain search's format (for each file its one-line idea and the complete file).
Its starting instructions are the plain search's own request text, so before optimisation the program asks
what the plain search asks. Only the instruction text is optimised; no examples are added; the language
model behind the program is the proposer setting of the plain search.

### How the instructions are optimised, and the metric

`dspy.GEPA`, with the same proposer setting as its reflection model; one optimisation per network.

- **States**: one per generation of the original search of that network: the history the proposer was
  shown before that generation, as stored in the candidate records. The states are GEPA's training set and
  its validation set. The test-score columns of the original search are in no state.
- **One metric call**: the program is asked for one file at one state. The file gets the plain search's
  source check; a file that passes is trained by the harness for 300 seconds of training clock on one L4
  and scored on the validation pool. The value of the call is
  - 0 if the reply holds no complete file, the source check refuses it, or the run fails or gives no
    score (there is no repair round inside a metric call);
  - otherwise (c - r) / (c - 0.17), clipped to [0, 1], where r is the run's RMSE on the 1,700 galaxies of
    the validation pool that are not among the 300, and c is the RMSE of predicting the mean (common
    rules) on the same galaxies. 0.17 is a fixed scale, not a target.

  What the reflection model is shown for a call: the value, r, the failure message if there is one, and the
  number of images the run saw in its 300 seconds.
- **Why the 1,700**: the searches select on the 300 and their curves are compared on the 300, so the 300
  stay out of the proposer's optimisation. The 1,700 are part of the pool on which the 2-hour runs keep
  their best reading; the pool numbers of the optimised search's final are marked with that. No test
  galaxy, test label or test score is used anywhere in the optimisation.
- **Budget per network**: at most 60 metric calls that reach a training run, and at most 10 GPU-hours
  summed over those runs (each counted from the start of its harness process to its end, compilation and
  scoring included), whichever comes first. GEPA is stopped there and the best instructions so far are
  taken. Setting up machines is outside the 10 hours and inside the project's GPU-hour count.
- **Which instructions are used**: the candidate with the highest mean value over the states, as GEPA
  tracks it; a tie goes to the earlier one. If none is above the starting instructions, the starting
  instructions are used, the tables say so, and the search is still run and reported.
- The instruction text used, and every metric call (state, file, value), are stored under
  `results/jobs/<job>-dspy/proposer/`.

### What this can and cannot show

- A metric call is one 5-minute run: it is noisy, and it favours files that learn fast in five minutes,
  which is not the same as being best after 20.
- The optimised proposer has seen more than the plain one: the history of the original search (through the
  states and the reflection on them) and up to 10 GPU-hours of trial runs. A gain can come from better
  instructions or simply from that knowledge. The stored instruction text shows what concrete advice it
  carries.
- A search is one draw. Per network there are two plain draws (original, repeat) and one draw with the
  optimised proposer: two draws against one.

### Comparisons

- Search curves, without a verdict: for the three searches of each network the best RMSE on the 300 after
  each candidate, the best of the 20, and the number of failed candidates by reason.
- Finals, kept weights, full test split, paired as in the common rules:
  - **primary**: optimised minus repeat;
  - secondary: optimised minus original; repeat minus original. The last is the only measure of the spread
    between two plain draws that exists here, and its interval covers the sampling of test galaxies only.

  The same three on the test subset, and for the last weights, as secondary rows.
- Wording: the search with the optimised proposer is called **better than the plain draws** only if its
  final is better (common rules) than both plain finals, **worse than the plain draws** if it is worse than
  both, and otherwise **not told apart from a plain draw**. Two networks; no pooling.

Written: `results/tables/proposer_search.csv` (every candidate of the six searches with the search it
belongs to; the original's from its stored records), `results/tables/proposer_search_comparisons.csv`, and
rows in `results/tables/approaches.csv` as variants of the two search approaches.

## Variant B: the text route trained, config and program searched together

Appended before any work of this variant started.

### What is searched

For each model, 20 candidates in 5 generations of four; the proposer is shown every earlier candidate of
that model. A candidate is

1. a fine-tuning config for the text route: an adapter trained so that the model answers in text. The
   fields and ranges are those of the earlier config search with the route fixed to text. There is no
   regression head anywhere in this variant: every predicted value comes from the model's generated text
   or from the probabilities of its answer tokens;
2. a program from variant A's space: one file, the same interface, the same rules, the same source check.
   In addition the file states, for a galaxy with known vote fractions, the reply it expects to each
   request it makes (the target replies), so that the adapter is trained to answer the way the program
   asks. A target reply must be a fixed function of that galaxy's vote fractions and of the request, and
   of nothing else.

A candidate gets 20 minutes of training clock on one L4 on the training split (validation pool excluded)
with its config, its requests and its target replies. Then the program is scored with the trained adapter
on the 300, in at most 20 minutes; a program that needs longer is a failed candidate ("too slow to
score"). Trial run and repairs as in variant A. The program has no optimisation step during the search:
its instructions and examples are as written in the file.

Forbidden: everything forbidden to a program in variant A (fitted or carried numbers, fallback numbers,
reading validation or test data), and any output path other than generated text or token probabilities.

The first candidate of a model is given: the model's winning program of variant A, as saved, if that
search is over and its winner has passed its reading when variant B starts for the model; otherwise the
single-call program of the earlier DSPy prompt stage. Its target replies are added by hand before the
search starts, nothing else in the file is changed, and the file as used is stored. Its config is the
config of the text-route round the model's stage `b` adapter came from; for `qwen35-9b`, which has none,
the default text-route config. The record says which program and which config were given.

The winner is the candidate with the lowest RMSE on the 300 among those scored; a tie goes to the earlier.

### The 2-hour run

The winner is trained once from scratch for 2 hours of training clock, with readings: the adapter is
copied at evenly spaced times, the last at the end of the clock, and every copy is scored after training.

- Readings are scored on the **second 300**: ids 301 to 600 of `vlm/splits/val_ids.txt`. The first 300
  chose the winner, so they do not also choose the reading. A text model takes between 0.1 and several
  seconds per galaxy, which is why a reading is 300 galaxies and not the pool of 2,000.
- Number of readings R of a model: the largest of 2 to 8 for which R x 300 x (seconds per galaxy measured
  when the winner was scored on the 300) stays within one GPU-hour; if even 2 do not, 2. R is fixed from
  that measured number before the 2-hour run starts and is recorded.
- Kept: the reading with the lowest RMSE on the second 300; a tie goes to the earlier reading. The other
  copies are deleted after scoring.

### One more prompt optimisation, and the final

On the kept adapter GEPA runs once on the program's instructions, as the earlier stage `b` did: at most
600 metric calls, 100 program-pool galaxies as its training set and 100 others as its validation set, the
proposer setting as reflection model. The program before and after is scored on the second 300. **The
final of variant B** is the kept adapter with the program after GEPA if its RMSE on the second 300 is not
higher than before GEPA, and with the program before GEPA otherwise; the tables say which.

The final is scored once on the validation pool, the test subset and the full test split. The kept adapter
with the other of the two programs is scored on the validation pool only and shown beside it.

### Comparisons

Per model:

- **primary**: the final of variant B minus the same model's regression-head final (stage `f`; for
  `qwen35-08b` the start with the lower recorded validation RMSE, as in `results/protocol_posttraining.md`)
  on the full test split;
- secondary: minus stage `b` (on the full test split where stage `b` has predictions there, otherwise on
  the test subset; `qwen35-9b` has no stage `b`); minus the winning program of variant A; minus predicting
  the mean.

Verdicts as in the common rules, one per model, with the count of each over the nine. One more label for
the primary comparison, because "not told apart" is not "matches": the text route is said to be **within
0.002 of the head** if the whole interval of the difference lies below +0.002.

A model that cannot run the text route within these budgets (out of GPU memory at batch size 1, or none of
its 20 candidates scored) is reported as rows marked not run, with the reason. `qwen35-9b` in 4-bit.

Written: the candidates in `results/tables/program_search.csv` with a column for the variant, the
comparisons in `results/tables/program_search_comparisons.csv`, rows in `results/tables/approaches.csv`.

## Revisions

**Revision 1** (appended together with the parts for variants C and B; at that point no candidate of any
variant had run, and no full-test prediction of a prompt row had been read, though the first full-test
passes of stages `o`, `d` and `b` had been started).

1. Budget. The project's stop was raised, so every row named in "Full-test scores of the prompt rows" is
   run; the sentence there about rows left out for the budget no longer applies. One guard is added:
   before the full-test pass of a winning program (variant A) or of a final (variant B), its expected
   GPU-hours are written down from the seconds per galaxy measured on the test subset; a pass expected to
   take more than 25 GPU-hours waits for a decision, and if it is not run it is a row marked not run with
   that reason. Which passes are run is not decided by any score.
2. Order. The full-test passes run side by side on separate machines instead of in the order given; the
   order plays no part in any choice.
3. Environment. Each full-test pass of a stage runs in the Python environment that job's earlier stages
   ran in.
4. Machines for variant A and B candidates. The searches of the nine models may run side by side, and a
   candidate may run on a machine that the cloud can take back at any time. A candidate interrupted that
   way is run again from its start on another machine; the interruption is recorded and is not a failed
   candidate. The 2-hour runs are not put on such machines.

**Revision 2** (appended when the two repeat searches of variant C were being started; no candidate of
either had been scored, and no instruction had been optimised).

The original `cnn-search` was not run under one proposer setting: its candidates 1 to 15 were proposed
under the setting recorded as "with file-read tool" and its candidates 16 to 20 under "no tools", the
setting every later request for a file has used; `tf-search` ran under "no tools" throughout. The repeat
and the optimised search of both networks run under "no tools" for all 20 candidates. So for `cnn-search`
the sentence "the same proposer setting" holds between the repeat and the optimised search (the primary
comparison) but not between the repeat and the first 15 candidates of the original: "repeat minus
original" for `cnn-search` differs in that setting as well as in the draw, and its rows say so. The
request text is the same in all three (the stored requests of the original are reproduced byte for byte by
the code that writes the repeat's).

**Revision 3** (appended while variant B's code existed and had run on synthetic stand-ins only; no
candidate of variant B had been trained or scored, and no VM had been started for it).

Details of variant B that the text above leaves open, fixed here before its first run:

- The config of a candidate has the fields of the earlier config search for the text route except those
  that the program now decides: it carries no prompt, no answer format, no reply length and no head
  fields.
- Before training, the candidate's program is run over training galaxies with stand-in answers in place
  of the model, only to record the requests it makes and, from its own rule, the target reply to each.
  No model is called and nothing is learned in this step. During the search it covers at most 20,000
  training galaxies and at most 300 seconds, the same for every candidate, and its time is outside the
  20 minutes of training clock; the number of galaxies recorded is written into the candidate's record.
  For the 2-hour run the recording covers the whole training split (validation pool excluded) with a
  limit of 30 minutes, also outside the clock, and the number recorded is written into the run's record.
- A target reply is computed from the request text and the galaxy's vote fractions; for a question that
  no volunteer was asked for that galaxy the rule is handed no fraction and must say what it writes then.
- Where the config asks for image augmentation it is applied to the galaxy image only, never to an
  example image that the program puts into a request.
- The trial run of a candidate (20 galaxies, as in variant A) uses the model without an adapter.
- The proposer is not called while a candidate trains or is scored; it is called to write candidates and
  repairs, and later once for the GEPA step on the kept adapter.

**Revision 4** (appended after the variant-A search of `gemma4-e2b` and the variant-B search of `qwen35-4b`
had ended, and before any of the runs described here was started).

A defect of the harness, what it lost, and how the two searches it cut short are completed.

- The defect. A generation's request asks for each file under a heading line and a "Based on:" line, "and
  nothing else". The harness's reader of the reply took a file only where its code block followed those
  lines directly. A reply in which a paragraph of explanation stood between a heading and its file was read
  as holding no file at all. A generation's request is made at most twice; where both replies were of that
  kind, the generation's four places were logged as failed, "no file from the proposer", although each
  reply held four complete files. No file of such a generation was checked, tried or run.
- What it lost. Variant A, `gemma4-e2b`: rounds 13 to 16 (generation 4). Variant B, `qwen35-4b`: rounds 13
  to 16 (generation 4) and rounds 17 to 20 (generation 5). In eight other generations the first reply was
  dropped in the same way and the second was read (variant A: `lfm25-vl-16b` generation 4, `qwen35-4b`
  generation 5, `smolvlm2-22b` generation 2; variant B: `gemma4-e2b` generation 3, `qwen35-4b` generation 3,
  `qwen35-9b` generation 1, `smolvlm-256m` generation 2, `smolvlm2-22b` generation 1); no place was lost
  there and nothing about those generations is changed. The searches of variant C lost nothing.
- These twelve rows are not "a crash during the real run": no run took place. They do not count as used
  candidates. The rows as logged are kept in a file beside the search's candidates and are shown in the
  tables as lost to the reader.
- Which files run. For a lost generation that is run, the four files are those of the FIRST reply saved for
  that generation, in the order written, byte for byte, under the same source check, trial, repairs, limits
  and scoring on the 300 as every candidate. The replies are (sha256 of the saved reply; ids of its files):
  - `gemma4-e2b`, variant A, generation 4: 5eae316f2c4975f3cc8035e75ab34becde751b7bbb6d161568ac18fde86520d4;
    files 21c1cf2a40c9, 929dc328f710, 48a1c2d8055b, de453c2e3863.
  - `qwen35-4b`, variant B, generation 4: 4b9fb6eb165ba77ff73ec8bff66a6c8af549c9a586b2a7f8d9f62655f3bc23ca;
    files b18a7002c4f4, 5850629ad2c1, 41045d19acc4, 7e74b0e92f31.
- `gemma4-e2b`, variant A. The four files run as rounds 13 to 16 of the search and can win. Generation 5
  (rounds 17 to 20) stays as it ran; it was proposed without the results of rounds 13 to 16, and its rows
  say so. The winner is taken by the same rule over the twenty. If the winner changes, the new winner is
  scored as specified (validation pool, test subset, full test split) after its reading; the earlier winner
  keeps its rows in the tables, marked as superseded by the reopened search. If it does not change, nothing
  else changes.
- `qwen35-4b`, variant B. The 2-hour run of the earlier winner had begun; it is stopped before its first
  reading on the second 300 and its record is kept, marked as stopped because the search was reopened.
  Generation 4's four files run as rounds 13 to 16. Generation 5 is then proposed afresh by the usual
  request, which now shows the results of generation 4, and its files run as rounds 17 to 20. The two
  replies saved for generation 5 earlier were written against a history in which generation 4 had failed;
  they are kept on file, marked as not run. The winner is taken by the same rule over the twenty; its
  2-hour run, the GEPA step and the scoring follow as specified.
- What was known when this was fixed. For `gemma4-e2b`: the results on the 300 of the sixteen files that
  had run, and the earlier winner's scores on the validation pool and on the test subset; its pass over
  the full test split was running. For `qwen35-4b`: the results on the 300 of the twelve files that had
  run; nothing of its 2-hour run. For both models the full-test scores of the prompt rows `o`, `d` and `b`
  were known. Every row that comes out of the reopened searches therefore carries
  `decided_after_test_scores_seen` = yes, and the rounds that ran late are marked as such in the tables.
- From here on, in the searches of variants A and B that still have generations to come: the two requests
  and the reader stay as they are, and where they fill every place nothing changes. Only where places are
  still empty after the second reply are they filled from the files the saved replies do hold, the first
  reply's first, in the order written, leaving out a file that has already been a candidate. A row filled in
  that way says so.

**Revision 5** (appended after the first two-hour run of the final of `tf-search-dspy` had failed at its
scoring step, and before the run described here was started).

A defect of the harness in the two-hour run of one winner, and how that final is completed.

- The defect. During a two-hour run the harness copies the weights at each of the 24 readings to a file;
  after the clock it scores a reading by loading its file into the model's variables and calling the
  training file's own `predict`. The winner of `tf-search-dspy` (round 15, file sha256
  `39fdff2625cec59a26e1c6937c7bedb78f15c1a2a2ca379c5ac8709a866612ed`) trains arrays of its own, and its
  `predict` works from those arrays as they stand at the end of training, not from the model's variables.
  Loading a reading's file therefore changed nothing: all 24 readings were scored with the final weights
  and show one and the same value. The harness's check that stored weights reproduce the earlier
  validation predictions then failed, so no weights of that run were scored on test data.
- What it lost. A run keeps the weight files of the kept reading and of the last one and removes the rest.
  With 24 equal readings the first was "kept" by the tie, and 22 files were removed. The rule of this
  protocol, the best of 24 readings on the 2,000-galaxy validation pool, cannot be applied to that run.
- What is done. The two-hour run of this final is trained once more: the same winner file, byte for byte,
  with its seed as written in the file; the same training clock, readings and stopping rule; a fresh
  machine. The harness is corrected first: for a file that keeps its weights in arrays of its own, the
  stored weights are also put into the arrays its `predict` works from, and the run proves on the 300
  that this took effect (another reading's weights change the predictions; the run's own weights put back
  reproduce its first predictions exactly). A run now stops before any reading file is removed if all
  readings give identical predictions from weight files that differ. All 24 reading files of the new run
  are kept. Then, as specified: the reading that is best on the validation pool is kept, and the kept and
  the last weights are scored on the test subset and on the full test split.
- Nothing is chosen anew. The winner of the search was fixed on the 300 before the first run; the file,
  the seed, the clock, the stopping rule and the comparisons are those written above. This is a rerun of a
  failed step, not of a finished one. The training clock is a time limit, so the number of steps of the
  new run need not equal that of the first.
- The first run stays on record under a name of its own, marked failed, with its flat curve of readings.
  None of its weights is scored on test data.
- The other two-hour runs of variant C show 24 different readings each and passed the check that stored
  weights reproduce the earlier predictions; they are not touched.
- What was known when this was decided: test scores of other rows had been seen, among them the final of
  `cnn-search-dspy`; no test score of the final of `tf-search-dspy` existed. `decided_after_test_scores_seen`
  = yes.

**Revision 6** (appended after the prompt optimisation of five finals of variant B had ended, and before
any scoring pass was left out under it).

One scoring pass of a final of variant B is not run twice on the same program.

- What the protocol says. The final is the kept adapter with one of two programs, the one before or the
  one after GEPA; "the kept adapter with the other of the two programs is scored on the validation pool
  only and shown beside it".
- What was seen. In four of the first five finals GEPA kept no new instruction: the program after GEPA has
  the instructions of the program before, so the two programs are one and the same, and the pass of "the
  other program" on the validation pool would score that one program a second time (2,000 galaxies, at up
  to four seconds each).
- The rule. Where the record of the GEPA step says that no instruction was changed and the training file
  and the saved program before and after GEPA are byte for byte identical, the pass of the other program on
  the validation pool is not run. Its row is written with the state "same program as the final" and points
  to the final's validation-pool row; it carries no number of its own. In every other case (any instruction
  changed, or any byte different) the pass runs as written above.
- What does not change: the choice between the two programs on the second 300, the final's own passes on
  the validation pool, the test subset and the full test split, and every comparison.
- The finals whose scoring had started before this revision run their passes as started, the second pass
  on the same program included; their tables then show two validation-pool numbers for one program, which
  differ only by what the served model varies from run to run.
- What was known when this was decided: test scores of other rows had been seen; no test score of a final
  of variant B existed. `decided_after_test_scores_seen` = yes.

**Revision 7** (appended after the pass on the full test split of the variant-A winner of `qwen35-08b` had
failed with one of its four parts scored, and before the rerun described here was started).

A failed step of the scoring of one winner, and how that pass is completed.

- What happened. The winner's pass on the full test split was split into four parts by consecutive id
  ranges, one machine each. On two machines the set-up of the run did not report back to the driver; a third
  part ended with a connection error. Only part 3 (ids 9,398 to 14,098 of the sorted test split, 4,700
  galaxies) was scored. The driver waited for the surviving part before it stopped, and its keep-alive kept
  the three machines without work from stopping themselves, so they stayed up for the length of the pass and
  scored nothing. No score on the full test split existed for this winner when this was written; its scores
  on the validation pool and on the test subset existed and are unchanged.
- The rerun. The three missing parts (ids 0 to 4,699, 4,699 to 9,398 and 14,098 to 18,797) are scored on
  three fresh machines with the same winner file, the same saved program and the same settings; part 3 is
  kept as scored and is not run again; the four parts are then joined and checked as the pass always is
  (18,797 galaxies, each id once). Nothing is chosen anew and no result of part 3 decides anything.
- The 25 GPU-hour guard. The surviving part ran at 6.22 seconds per galaxy against 4.455 on the test
  subset, which puts the whole pass at about 32.5 GPU-hours, above the 25 GPU-hours at which a single pass
  waits for a decision (revision 1). The decision was taken: this one pass is completed although it is over
  25 GPU-hours. The guard itself is unchanged for every other pass.
- The driver before the rerun: a part that fails deletes its machine at once and is reported while the other
  parts go on; the keep-alive stops for a machine whose part has ended; only as many machines are taken as
  there are parts still to run; a set-up that does not report back keeps its error text and is checked once
  more. These change how a pass is run, not what is scored.
- What the tables say: the row of this winner on the full test split carries the note that the pass was
  completed in two starts after a failed first start, and the GPU-hours of the first start are counted in its
  cost, the hours of the three machines that scored nothing included.
- What was known when this was decided: test scores of other rows had been seen; this winner's scores on
  the validation pool and the test subset were known; no full-test score of it existed, but the record of
  part 3 holds the RMSE on its own 4,700 test galaxies (0.2842), and that number had been seen. It plays no
  part in the rerun and is not reported as a score. `decided_after_test_scores_seen` = yes.

**Revision 8** (appended after the final of variant B for `qwen35-4b` had been refused when it was planned, and
before any pass of that final was started).

One full-test pass over the 25 GPU-hour guard: the final of variant B for `qwen35-4b`.

- What happened. This is the one final of variant B whose prompt optimisation changed the program: two of its
  ten instructions were rewritten (about 6,600 characters each where the file writes 1,400), and by the rule
  above the final is the program after the optimisation (0.21104 against 0.21118 on the second 300, the same
  galaxies). The longer requests make it slower: 5.34 seconds per galaxy on the second 300 against 3.986
  before. At that speed the pass on the full test split is planned at 27.985 GPU-hours, above the 25
  GPU-hours at which a single pass waits for a decision (revision 1), and the final was refused when it was
  planned. No pass of this final had run when this was written.
- The decision. This one pass is run although it is over 25 GPU-hours, up to 32 GPU-hours. If the speed
  measured on this final's own test-subset pass puts the full-test pass above 32 GPU-hours, the final stops
  before it and waits for a decision again. The guard is unchanged for every other pass and every other job.
- How it is applied. The acceptance is one line naming this job and the figure of 32, in a file of the run
  directory that the driver reads; the planning check and the check on the measured speed accept a figure over
  the guard only for the job named and only up to its figure. The plan record of the final carries the
  acceptance and its figure.
- The pass itself is unchanged: the final program, the kept adapter and the settings are those the rule
  gives; the full test split is scored in parts by consecutive id ranges, one machine each, joined and
  checked as always (18,797 galaxies, each id once); a part that fails deletes its machine at once and is
  reported while the other parts go on. The program before the optimisation is scored on the validation pool
  only, as the rule says for a changed program; it cannot take the final's place.
- What the tables say: the rows of this final's passes carry the note that its full-test pass was accepted
  over the guard of 25 GPU-hours, with the planned and the measured figure.
- What was known when this was decided: test scores of other rows had been seen; of this final only the two
  scores on the second 300 named above existed, no score on the validation pool, the test subset or the full
  test split. `decided_after_test_scores_seen` = yes.

**Revision 9** (appended after the final of variant B for `qwen35-2b` had stopped before its full-test pass, with
its passes on the validation pool and on the test subset done, and before the full-test pass was started).

One more full-test pass accepted over the 25 GPU-hour guard: the final of variant B for `qwen35-2b`.

- What happened. The final was planned from 2.1237 seconds per galaxy on the second 300, which gives 11.172
  GPU-hours for the pass on the full test split. Its own passes ran slower: the test-subset pass took 4.2959
  seconds per galaxy over the whole pass, which the check on the measured speed reads as 22.514 GPU-hours for
  the full test, under the guard. That figure is expected to be too low. Read from the call logs of this
  final's two passes, each pass starts at about 14 calls a second and falls to about 4.5 calls a second once the
  sixteen request threads of the client no longer send in step (after about 50 minutes in the validation-pool
  pass, after about 25 in the test-subset pass), and stays there: about 6.6 seconds per galaxy. A part of the
  full test is 2.35 times as long as the test-subset pass and spends more of its time at the slow speed. The
  estimate for the pass on four machines is about 30 GPU-hours, between 22 and 36: an estimate, not a
  measurement. The final was therefore held by hand before its full-test pass (the hold file named the job)
  until the pass was decided.
- The decision. This one pass is run although it is expected to go over 25 GPU-hours, up to 40 GPU-hours,
  counted as the time the machines of the pass are up, each from its creation to its deletion, summed. If the
  pass would go past 40, it is stopped and waits for a decision again. The guard is unchanged for every other
  pass and every other job.
- How it is applied. The job is taken out of the hold file, and the acceptance is one line naming this job and
  the figure of 40 in the file of the run directory that the driver reads. The check in the driver is not
  changed and lets the pass start on its own figure of 22.514. Because that check cannot see the cost as it
  grows, the ceiling is watched from outside the driver: the summed time of the machines is written down every
  ten minutes; the progress of each part is read after the first two hours of scoring and the cost of the whole
  pass projected from it; the pass is stopped and its machines deleted if the projection is over 40, and in
  any case before the summed time reaches 40. Parts finished before a stop are kept.
- The pass itself is unchanged, and so is the scoring code: the final program (the program before the prompt
  optimisation, which proposed no change that was kept; the two programs are the same and the second pass on
  the validation pool is not run), the kept adapter and the settings are those the rule gives; the full test
  split is scored in four parts by consecutive id ranges, one machine each, joined and checked as always
  (18,797 galaxies, each id once); a part that fails deletes its machine at once and is reported while the
  other parts go on.
- What the tables say: the rows of this final's passes carry the note that its full-test pass was accepted
  over the guard of 25 GPU-hours up to 40, with the planned figure, the figure of the check and the measured
  cost.
- What was known when this was decided: test scores of other rows had been seen, and of this final the scores
  on the validation pool and on the test subset existed and had been seen (they are the best of variant B on
  both); no score of it on the full test split existed. `decided_after_test_scores_seen` = yes.
