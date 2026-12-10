# Protocol for the later runs: best-validation checkpoints and more data

Written before any checkpoint of these runs was scored on test data. The sha256 of this file was noted
outside the repository at that point; a later change to the protocol is appended at the end as a numbered
revision and never rewrites what stands above it.

## Why these runs exist, and what that does to their meaning

The two-hour finals of the two file searches (`cnn-search`, `tf-search`) scored worse than their own
20-minute search runs. That was seen on validation data AND on the test subset and the full test split
before the runs below were planned. So:

- these runs were chosen after the first finals' test scores were seen;
- the two arms were chosen because their finals got worse.

Every table row of these runs says so. Nothing below can be read as a pre-planned test of the first finals.

## The runs

Per arm (the winning file of `cnn-search`, the winning file of `tf-search`), the same file, a two-hour
training budget on one NVIDIA L4:

| run | training data | seeds |
|---|---|---|
| `f_bestval` (control) | Galaxy Zoo 2 training split | first, second |
| `f_moredata_desi` | Galaxy Zoo 2 training split + the `train` rows of gz_desi in `extra/splits/manifest.json` | first |
| `f_moredata_all` | the same + the `train` rows of gz_hubble and gz_candels | first, second |

`enc-dinov3`: one `f_bestval` run, first seed. Its first final does not look like the two above (its
training loss stayed above that of its 20-minute run); the curve of validation readings during the run is
the point of this rerun. It takes part in no comparison below.

Seeds. The first seed is the one the recorded final used: 0. The second seed is 1. A run with the second
seed is the same file with its seed literals replaced and nothing else (`results/jobs/<job>/final/seeds.json`
lists the literals, what they govern, and what no seed governs; `search/rerun.py --seed`). In the
`cnn-search` file the augmentation draws are seeded from the operating system in every run, so two of its
runs with the same seed already differ.

## Which weights are scored

During a run the harness copies the weights every 5 minutes of the training clock; the model the file returns
is the last reading. After the clock has stopped every reading is scored on the whole validation pool (2,000
galaxies of the Galaxy Zoo 2 train split that no run trains on) and, for the record only, on the validation
subset (the pool's first 300).

- Kept checkpoint: the reading with the lowest RMSE on the 2,000; the earliest one if two are equal.
- The last weights are kept and scored as well.
- Stopping rules are named in every table row: "last weights", "best of N readings on 300",
  "best of N readings on 2,000".

The first-seed `f_bestval` runs were started with a harness that also marked the reading that was best on
the 300. That reading selects nothing and its weights are not scored on test data.

## Primary comparison

Per arm and per seed:

    delta = full-test RMSE of f_moredata_all - full-test RMSE of f_bestval

both at their kept checkpoint, on the 18,797 galaxies of the Galaxy Zoo 2 test split, RMSE as the frozen
scorer defines it (`vlm/score.py`). Interval: paired bootstrap over test galaxies (the same resampled
galaxies for both runs), 10,000 resamples, `numpy.random.default_rng(0)`, the 2.5th and 97.5th percentiles.

"More data helped this arm" = the interval lies entirely below zero for BOTH seeds. Anything else is "not
shown". The two arms are reported separately and are not pooled.

## Secondary, reported but deciding nothing

- the same delta for `f_moredata_desi` (first seed only);
- the validation curves of treatment and control compared at equal numbers of Galaxy Zoo 2 images seen;
- the same deltas at the last weights.

## What is not evidence

- The 2,000-galaxy test subset is part of the full test split. It is reported for continuity with the
  earlier tables and confirms nothing.
- Validation numbers (300 or 2,000) select checkpoints. They are never quoted as results.
- The validation rows and test rows of the other campaigns defined in the manifest are not read by any model
  or statistic in this experiment.

## What the treatment is

A treatment run differs from its control in the training data AND in the model's outputs: one output head
per campaign is added, and the extra heads have their own loss terms. The two cannot be separated in this
design. A treatment that does better shows "more data with extra heads" doing better, not more data alone.

Fixed before any treatment run, not tuned afterwards:

- every training batch is half Galaxy Zoo 2 training rows and half extra rows, the extra rows drawn in
  proportion to the treatment's extra training rows;
- the Galaxy Zoo 2 head keeps the winning file's own loss on the 30 vote fractions;
- every extra head uses the same form of loss, masked to its campaign and to the questions that got votes:
  the head's loss is the sum over valid cells divided by the number of valid cells;
- total loss = Galaxy Zoo 2 loss + the mean of the losses of the extra heads present in the batch;
- the adaptation of each winning file to several heads is written once per arm, with at most two repairs
  and a short trial before the clock starts.

How the extra images reach the model (decoded per use by the winning file's own input code, or read from a
cache made beforehand) changes how many images a run sees in two hours. That is settled, and written here as
a revision, before the first treatment run starts.

## Failures

A run that ends without a scored record is reported as failed with its reason. If it is started again, both
are listed. No run is repeated because of its score.

## Revision 1: one shared loader, and controls run again on it

Written before any run on the shared loader was started. It settles the point left open above ("How the
extra images reach the model") and changes which controls the primary comparison uses. Where it differs from
the text above, this revision holds.

Every treatment run, and a control per arm and seed, takes its training batches from the same loader
(`extra/loader.py`): images decoded once into a uint8 cache at the model's input size with a named, pinned
resize filter; a fixed batch size with the remainder dropped; one dense target array with a mask; every
random draw (which rows, which augmentation) seeded from (seed, step). The settings of the loader for an arm
(what the cache holds, which augmentations) are fixed before that arm's first run on it, are the same for
its control and its treatments, and are not changed after any validation number of such a run has been seen.

Runs on the shared loader, per arm:

| run | training data | seeds |
|---|---|---|
| `f_bestval` (control) | Galaxy Zoo 2 training split | first, second |
| `f_moredata_desi` | + the `train` rows of gz_desi | first |
| `f_moredata_all` | + the `train` rows of gz_hubble and gz_candels | first, second |

Ten runs in all. A control batch is all Galaxy Zoo 2 rows and the model has the Galaxy Zoo 2 head only; a
treatment batch is half Galaxy Zoo 2 rows and half extra rows, as fixed above.

The controls that were already training on the winning files' own input code (first seed: `cnn-search`,
`tf-search`, and the `enc-dinov3` run) are kept and reported as "own input code" rows. They take part in no
comparison with a treatment. Next to the shared-loader control of the same seed they show what the change of
loader alone does; that is one run against one run and is described, not tested. No second-seed control is
run on the own input code.

Primary comparison, restated: per arm and per seed,

    delta = full-test RMSE of f_moredata_all - full-test RMSE of f_bestval

both ON THE SHARED LOADER, same seed, at their kept checkpoint; interval and the meaning of "helped" as
above. The secondary deltas (`f_moredata_desi`, last weights, curves at equal numbers of Galaxy Zoo 2 images)
also use the shared-loader control.

Recorded for every run: images per second. For `cnn-search` the augmentation on the shared loader is not the
one its search selected (the winning file crops, rotates and rescales the full-resolution image at every use;
the shared loader augments the cached image at the input size); every table row of a shared-loader run of
that arm says so. The remark above that the `cnn-search` file seeds its augmentation from the operating
system applies to the own-input-code rows only: on the shared loader the same seed gives the same draws.
