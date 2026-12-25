# Protocol for the LFM3-VL-2B ladder

## What this is, and what "decided after test scores were seen" means

One more vision-language model, LiquidAI/LFM3-VL-2B (1,918,181,888 parameters; hub revision
`f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e`), is taken through every step the nine earlier models went through,
and then through five decoding experiments and one combined final. The aim is one ladder for one model: what each
method adds on the same galaxies.

The model, the steps and the experiments below were all chosen after every full-test score of the earlier models
had been computed and seen. Every table row that comes from this protocol carries
`decided_after_test_scores_seen = yes` and `protocol = results/protocol_lfm3.md`. For a reader that means:

- The rungs repeat a process whose outcome on nine other models was known. They are a description of one more
  model, not a pre-planned test.
- The decoding experiments and the combined final are new. Their definitions are written here before any
  prediction of this model on a test galaxy was read; the file's hash is recorded in the run notes at that moment.
  A later change is appended at the end as a revision, never written over.
- Nominal 95% intervals measure the sampling of test galaxies for fixed predictions (10,000 paired resamples,
  seed 0, as in the analysis tables). They are not adjusted for the number of comparisons.

Nothing finished is rerun, and no existing score changes.

## Environment

LFM3-VL-2B ships its model code in its hub repository; it is run at the pinned revision. Under the `vlm`
environment's transformers 5.26.0 that code decodes wrongly with a cache (on two validation galaxies it repeated
one token for 200 tokens, while decoding without a cache gave the expected reply) and its training step fails in
a hub kernel. Under transformers 5.21.0, the release the model card names, cached decoding equalled decoding
without a cache on the first 12 tokens and a training step ran. Its jobs therefore run in the `lfm3` environment
of `pixi.toml`: the `vlm` environment with that one pin changed. The text scorer checks, at the start of every
pass with this model, that the first 12 greedy tokens with and without a cache are equal on two galaxies, and
stops if they are not.

The model reasons before it answers unless told not to. In every row here reasoning is off, as for the earlier
models that have the switch, except the one row named "reasoning on" below.

## The rungs (the earlier protocol, unchanged)

Data revision, splits, the selection set (the validation 300), the starting prompt, greedy decoding with at most
256 new tokens, the scorer, the clocks and the search budgets are those of the earlier model jobs.

| rung | what | chosen on | scored on |
|---|---|---|---|
| 1 | plain prompt | nothing | validation 300, test subset, full test |
| 2 | optimised prompt (GEPA on the instructions, 600 metric calls) | validation 300 | validation 300, test subset, full test |
| 3 | program found by the search (20 rounds) | validation 300 | validation 300, test subset, full test |
| 4 | optimised prompt on a 20-minute adapter | validation 300 | validation 300, test subset, full test |
| 5 | text route: adapter and program searched together, 2-hour final | as in the earlier text route | validation pool, test subset, full test |
| 6 | head on the hidden state, best of 20 runs of 20 minutes | validation 300 | validation 300, test subset |
| 7 | 2-hour final on the settings of rung 6's winner | nothing | validation 300, test subset, full test |

Each row reports RMSE, the RMSE of its own constant answer, unparsed values, the collapse flag, and paired
differences against the mean predictor, against its own constant and against the retrained 2018 network.

Seeds. The 2-hour final of rung 7 is run three times (the job's own seed and two more, the same settings); the
table gives each seed and the spread beside the resampling interval. The 2-hour text final of rung 5 is run once;
two more seeds are run only if the GPU-hour ceiling of the whole experiment allows it after everything else, and
the table says which was the case.

## Decoding experiments

All use states that the rungs produce. None selects anything; each is a reading of a state that exists.

### D1. Constrained output format

The reply is forced to be the task's own grid: the ten lines of the named format (`question: answer=N ...`, the
format of `vlm.prompts.format_target`), with every character outside the 30 numbers fixed and each number one of
the 101 tokens for the whole numbers 0 to 100. Each of those numbers is one token for this model at these
positions; the script checks this and that the fixed tokens do not depend on the numbers, and stops if either
fails. At each number position the most probable allowed token is taken, and the next position is read with that
token in place. The value is N/100, not rescaled. For an adapter trained on the compact format the grid is the
compact one (ten lines of numbers separated by spaces) under the same rule.

Applied to: rung 1, rung 2, rung 4, and rung 5 if its program asks one request per galaxy whose reply is one of
the two grids; if it does not, the row says "not applicable" and why. Reported beside the free-text row of the
same state: unparsed values (0 by construction), RMSE on the validation 300, the test subset and the full test,
and the paired difference to the free-text row.

### D2. Expected value from token probabilities

In the same pass as D1, at each number position the probabilities of the 101 allowed tokens are renormalised to
sum to 1 and the value is the mean, sum over n of n times p(n), divided by 100. The context at later positions
holds D1's numbers, so D1 and D2 come from one pass. Two readings, both reported, the first being the main one:

- D2: the expected values as they are.
- D2n: the expected values of each question divided by their sum, so each question's shares sum to 1.

Reported as D1 is, with paired differences to the free-text row and to D1.

### D3. Draft model (speed only)

The published drafters for this model (LiquidAI/LFM3-VL-2B-DSpark and LiquidAI/LFM3-VL-2B-DFlash2, GGUF files at
pinned revisions) under llama.cpp built at a pinned tag, on the same kind of GPU as every other run. Target: the
F16 file of the model as shipped, plain prompt, reasoning off, temperature 0, at most 256 new tokens. On the
test subset, each of plain decoding and decoding with a drafter is run twice, alternating. Reported: seconds per
galaxy and generated tokens per second for each, accepted draft tokens per target pass where the engine prints
it, whether every reply with a drafter equals the reply without one, and whether plain decoding repeats itself
exactly. The RMSE of this engine's replies is reported for information; it is not a rung, because the engine and
the weights' number format differ from the rung's. If no drafter runs on this GPU, D3 is reported as not run, with
the reason.

### D4. The decision model as shipped

LiquidAI/d1-2B (hub revision `8d1a2371d74692795ed438fef5c425f2978c80f0`), the decision model built on
LFM3-VL-2B, with no training. For each galaxy the ten questions are asked as `choice` questions over the image
alone, in one call, with the model's default settings. The option probabilities it returns are the 30 shares.
Question texts (after the Galaxy Zoo 2 decision tree) and option names:

| question | text | options |
|---|---|---|
| smooth-or-featured | Is the galaxy simply smooth and rounded, with no sign of a disk? | smooth; featured or disk; artifact |
| disk-edge-on | Could this be a disk viewed edge-on? | yes; no |
| has-spiral-arms | Is there any sign of a spiral arm pattern? | yes; no |
| bar | Is there a sign of a bar feature through the centre of the galaxy? | yes; no |
| bulge-size | How prominent is the central bulge, compared with the rest of the galaxy? | dominant; obvious; just noticeable; no |
| something-odd | Is there anything odd? | yes; no |
| how-rounded | How rounded is it? | round; in between; cigar |
| bulge-shape | Does the galaxy have a bulge at its centre? If so, what shape? | round; boxy; no bulge |
| spiral-winding | How tightly wound do the spiral arms appear? | tight; medium; loose |
| spiral-arm-count | How many spiral arms are there? | 1; 2; 3; 4; more than 4; cant tell |

The option names are the answer names of `vlm.data.QUESTIONS`; each option's description, shown above, is its
name with hyphens replaced by spaces. Scored on the validation 300, the test
subset and the full test. It is a different checkpoint from LFM3-VL-2B and is reported beside it, not as a rung of
it.

### D5. The decision model adapted to this task

d1-2B trained on the training split against the vote shares. Loss: for each question with at least one vote, the
cross-entropy between the galaxy's vote shares and the model's option probabilities at that question's slot, in
the prompt of D4; the mean over the questions present. Adapters: as the trainer of the earlier jobs builds them
at its starting config (rank 16, layers "all"), with the same optimiser and augmentation. Six candidates of
20 minutes: learning rate 5e-5, 1e-4 or 2e-4, each with and without adapters on the vision encoder; batch size 8;
seed 0. The candidate with the lowest RMSE on the validation 300 is trained for 2 hours from the start, three
seeds. Scored as D4. If the model's code gives no differentiable path to the slot probabilities, D5 is reported
as not possible, with the reason.

### Reasoning on (one extra row)

Rung 1's plain prompt with the model's reasoning left on and at most 1,024 new tokens, greedy; the reply after
the reasoning block is parsed as usual. Validation 300 and test subset only. It is outside the comparison: the
token limit differs.

## Combined final

One recipe, fixed here by rule; it uses validation results and the earlier records only.

1. Route. Of the 2-hour head final (rung 7, the job's own seed) and the 2-hour text final (rung 5), the one with
   the lower RMSE on the 1,400 galaxies of the validation pool that neither route selected on (positions 601 to
   2,000 of the pool; the validation 300 are positions 1 to 300, the second 300 positions 301 to 600).
2. Members. Three seeds of that route's 2-hour run, and the plain mean of their predictions. (Earlier record:
   ensembles lowered the full-test RMSE in 5 of 6 cases.)
3. More training data. Each member is trained on Galaxy Zoo 2 together with the other campaigns' sets under the
   leakage rule of the earlier more-data runs, one head per campaign, the loss being the Galaxy Zoo 2 loss plus the
   mean of the same loss over the other heads present in the batch. This applies to a head route only. If the
   training code of the vision-language models cannot be given the shared loader, this component is left out and
   the row says so; the members are then the three seeds of step 2 as they are.
4. Kept reading. Where a run scores itself on validation galaxies at several points, the reading kept is the best
   on those galaxies, by the run's own rule.
5. Reading at test time. Head route: each image in its 8 symmetries, outputs averaged. Text route: the D2 reading
   in place of the greedy reply where D1 applies to the state, the greedy reply otherwise.
6. Each question's values moved to the nearest point with non-negative values that sum to 1 (never worse in the
   95 earlier rows). No recalibration (it raised the full-test RMSE of the earlier head finals).

Reported: every step's RMSE on the validation pool, the test subset and the full test, cumulatively, with paired
differences to rung 7, to rung 5 and to the retrained 2018 network.

## Checks on every row

- A full-test record holds 18,797 galaxies, each exactly once.
- Each scoring pass is repeated on the first 300 galaxies of its split; the two sets of predictions must be equal,
  or the difference is reported.
- A score that looks too good is checked for leakage before it is reported: target type, ids, split overlap.
- A step that fails or is not run is a row that says so and why.

## Revision 1 (appended before the candidates of D5 were trained and before D4 or D5 read a test galaxy)

What a check run of 40 training steps on validation galaxies showed about the decision model, and what follows.

- Readings. The model's own call divides each question's option scores by a temperature shipped with it
  (1.337398) before the softmax. D4's row is that output, as the model returns it; the softmax without the
  temperature is reported beside it. D5 is trained on the softmax without the temperature, so D5's row is the
  reading without it, and the reading through the shipped temperature is reported beside it. The candidate of D5
  is picked on the reading without the temperature.
- Trainer of D5. AdamW without weight decay, 20 warm-up steps, then a cosine over the clock, as the earlier
  trainer; in addition the gradient norm is clipped at 1.0, which the earlier trainer does not do. The adapter
  layers are those the earlier trainer's rule picks for this network (5,308,416 trainable parameters without the
  vision encoder).
- Speed of the full-test pass of D5: the model's own call is left out of the adapted model's passes (on 64
  validation galaxies it equalled the reading through the temperature computed here, largest difference 0), so a
  pass costs one forward per batch.

## Revision 2 (appended before D1 or D2 read a test galaxy)

- Precision of the grid pass. In the mixed precision of the free-text passes (bfloat16) the probability of a
  number differed by up to 0.06 between two ways of computing the same thing (with the cache, and by one pass over
  the whole reply) on 16 validation galaxies, and the chosen number changed at near-ties. D1 and D2 are therefore
  computed with the weights and the pass in single precision (float32), where the same comparison differed by
  1.3e-05 and a repeat pass returned identical values. The free-text rows stay as the earlier models' rows are, in
  mixed precision; the paired differences between a free-text row and its D1 and D2 rows include that change of
  precision, and the rows say so.
- Checks of every grid pass, recorded with it: the first batch with the cache against one pass without it
  (tolerance 0.002 on a probability); one galaxy's first number from the hidden state against the model's own
  output through its full vocabulary projection (same tolerance); the first 300 galaxies read twice.

## Revision 3 (appended after D4's first full-test pass had been read, before D5 read a test galaxy)

- What had been read. D4's passes in mixed precision (bfloat16): validation pool 0.31823808356924377, test subset
  0.31790293277564885, full test 0.31796981002264824. In each, the repeat of the first 300 galaxies did not equal
  the first pass: single shares differed by up to 0.023 (the repeat's last batch holds other galaxies, and in mixed
  precision a galaxy's values depend slightly on the batch it is in).
- What follows, for the same reason as Revision 2. The rows of D4 and D5 are computed with the weights and the pass
  in single precision (float32). The mixed-precision passes are kept and reported beside them (D4: all three
  sets; D5: validation pool and test subset), with the paired difference between the two. The mixed-precision
  figures above are not replaced or dropped. Training of D5 stays in mixed precision, as every earlier training.
- The repeat of the first 300 now also records the RMSE of those galaxies from both passes.

## Revision 4 (appended before the reasoning-on row produced a reply or a score)

- What happened. The first start of the reasoning-on pass stopped at its decoding check on both sets, before any
  reply was generated or scored. Of the first 12 greedy tokens of the reasoning text, with and without a cache,
  some differed on the two galaxies checked (for example "look at the image and estimate" against "look at the
  image of a galaxy"). The error text holds those 12 tokens for two validation galaxies and two test-subset
  galaxies; no answer, prediction or score existed.
- Reading. In mixed precision the passes with and without a cache differ slightly (Revision 2), and free reasoning
  text has near-ties between continuations that the fixed reply format does not have.
- What changes, for this row only. The check walks the cached tokens: each must be the first choice of a pass
  without a cache over the same tokens before it or, in the reasoning-on pass, have a probability in that pass
  within 0.1 of the first choice's (the two ways differed by up to 0.06 in Revision 2). A larger gap stops the
  pass. With the margin at 0, as in every other pass, the check accepts exactly what it accepted before. The
  largest gap is written to the pass's log.
- The reasoning-on row also reads the first 300 galaxies of the test subset a second time, and the difference
  between the two readings is reported: a greedy reply that depends on near-ties need not repeat.

## Revision 5 (appended after the free-text passes of rungs 1, 2 and 4 had been scored; before any pass named here)

- What was found. Revision 4's reading was wrong. The second start of the reasoning-on pass stopped at the check
  with a probability gap of 0.69 and 0.59, which is no near-tie, and a diagnostic on four validation galaxies and
  48 tokens showed the same kind of difference in single precision and, from about the 36th token, for the plain
  prompt without reasoning. The cause is not the cache and not the precision: the generation settings shipped with
  LFM3-VL-2B hold a repetition penalty of 1.1, the generation call of this repository turns sampling off and
  leaves every other shipped setting in force, and the check compared that generation with unpenalised scores. A
  second diagnostic confirms it: in single precision, generation with the penalty set to 1.0 equals the first
  choices without a cache on 192 of 192 tokens, and generation with the shipped settings equals the first choices
  of the scores after a penalty of 1.1 on 192 of 192. In mixed precision 1 token of 192 differs, with a gap of
  0.05 or less.
- What this means for the rows above. "Greedy decoding" in this protocol was not what ran: every generated reply
  of this model so far (the free-text passes of rungs 1, 2 and 4 on all sets, the text rounds of the search, the
  prompt optimisation, and the replies of candidates of the program search that read text) was produced without
  sampling but with the shipped repetition penalty of 1.1. Rows read from scores are not touched: the head route,
  the grid and expected-value readings (D1, D2), the decision models (D4, D5), and probabilities read by a program
  through the served model, which come from the unpenalised scores.
- What is done about it. Nothing finished is rerun or replaced, and the choices already made in the search stand
  as made. Both readings are computed and reported side by side for the free-text rows:
  - "shipped penalty": as it ran, sampling off, repetition penalty 1.1;
  - "greedy": the same passes with the repetition penalty set to 1.0, on the validation 300, the test subset and
    the full test, with the first 300 of the test read twice, for rungs 1, 2 and 4.
  The reasoning-on row is scored in both readings as well (validation 300, test subset, first 300 of the test
  subset twice). Which reading stands in the ladder is not chosen here; the tables carry both, labelled.
- The check. The check of cached decoding sets the penalty to 1.0 on the generating side, so it tests the cache
  and nothing else. It keeps a margin of 0 except in the reasoning-on passes, where Revision 4's margin of 0.1
  stays (the measured mixed-precision gap is 0.05).
- Every free-text record written from here on carries the repetition penalty in force.

## Revision 6 (appended while the text route's search was at round 12 of 20; no test score of the text route exists)

- What was found. In the first attempt of the text route's search, 4 of the first 12 candidates (rounds 1, 6, 8
  and 9, the first of them the given starting file) were recorded as failed with the failure "endpoint". Each had
  trained for its 20 minutes; the failure came when its trained state was served for scoring, at the check of
  cached decoding that runs when a model with hub-shipped code is served. That was the check as it stood before
  Revision 5: generation under the shipped repetition penalty against unpenalised first choices. On the base model
  the two agree over the first 12 tokens; on a state trained to answer in another format and asked the plain
  prompt, they do not. The four failures are failures of the check, not of the candidates.
- What is done. The first attempt is stopped and kept as it is, with its 12 rounds, under the name "attempt 1";
  nothing of it enters the ladder. The search is started again from the same given files, the same settings and
  the same budget of 20 rounds, with the check of Revision 5 (no penalty on the generating side). Where a trained
  state is served, the check allows a probability gap of 0.1, as in the reasoning-on passes: the served model runs
  in mixed precision, and a trained state answering the plain prompt has near-ties. A larger gap still stops the
  endpoint.
- What does not change. The generation settings of the served model (sampling off unless a program asks for a
  sample, the shipped repetition penalty in force for generated text, probabilities read from unpenalised scores),
  the limits, the proposer, the selection on the validation 300, and everything after the search (the 2-hour run
  of the winner, the prompt optimisation on the kept adapter, the final read by hand before it is scored).
- The cost of the first attempt is counted in the GPU-hours of this model and reported beside the second's; the
  second attempt's cost per candidate counts only its own VM time.
