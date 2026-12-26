# Getting the numbers again

[Back to the README](../README.md)

The tables can be rebuilt from the stored predictions on any machine and should come out the same. A training run can be
repeated on a GPU and will give a slightly different score, in a few recorded cases a very different one.

## The tables, without a GPU

```
curl -fsSL https://pixi.sh/install.sh | sh
pixi install --frozen                  # numpy, pandas, pyarrow; no GPU package
pixi run --frozen fetch-data           # mwalmsley/gz2 at the pinned revision, about 2.5 GB; only the labels are read here
pixi run --frozen reproduce            # rebuild in a scratch folder, compare with results/tables
```

`reproduce` runs every module that writes tables (`MODULES` in `search/reproduce.py`) into a scratch folder and compares
each CSV with the one in `results/tables/`. First byte for byte, then cell by cell: text has to be equal and numbers
within 1e-9 relative, which leaves room for another processor adding up in another order. It prints how many were
identical and exits with status 1 and a list if anything differs. `--keep <folder>` leaves the rebuilt tables there.

On a fresh machine that recipe ends with status 1. `leakage_check.csv` needs the coordinates of the other campaigns and
is reported as "in the repository, not rebuilt"; the other 74 should match. To get all 75, run `pixi run fetch-extra`
(26 GB) and point `GZ_EXTRA_DIR` at a folder with one sub-folder per set (`gz_desi/data/*.parquet`, `gz_hubble/...`,
`gz_candels/...`).

It took 39 and 57 minutes on 8 cores while the machine was busy with other work, with about 2 GB of memory. Leave the
number of threads alone. With two threads the last digits of the resampled sums change and `posttraining.csv` falls
outside the tolerance. On linux-64 every file came out byte for byte. Nobody has tried osx-arm64, which the lock also
covers.

What it reads:

* `results/jobs/<job>/`, the records of every job.
* `results/predictions/<job>/<stage>.<split>.npz`, 30 answers per galaxy, for the finals, the prompt stages, the
  20-minute winners, the baseline and the later runs. [results/README.md](../results/README.md) has the details.
* `results/lfm3/`, the same for LFM3-VL-2B.
* the labels, from the dataset itself.

Before a prediction file is used it is scored and compared with the recorded number (`analysis_checks.csv`).
`tests/test_results_only.py` fails if a module that writes tables opens anything under `runs/`, the raw output that is
not in the repository.

## Training a recorded run again

You need one NVIDIA GPU. The recorded prompt, config or model file is scored or trained again, and the new number is
printed beside the old one. No proposer is involved.

```
pixi install --frozen -e vlm           # vision-language models
pixi install --frozen -e jax           # file searches, image encoders, the baseline on JAX
pixi run --frozen fetch-data
pixi run --frozen check                # must print "ok": true
```

Then pick a job from the [list](glossary.md#jobs). For `lfm3-vl-2b` use `-e lfm3` where `-e vlm` stands. Stages `p` and
`t` run their program in the `search` environment as well, so install that one too.

```
# a vision-language model
pixi run -e vlm rerun <job> o --test                     # as shipped
pixi run -e vlm rerun <job> d --test                     # with the optimised prompt
pixi run -e vlm rerun <job> candidate --round 7          # one 20-minute search run (default: the best one)
pixi run -e vlm rerun <job> final --test --full-test     # the winning config, 2 hours
pixi run -e vlm rerun <job> b --test                     # the optimised prompt on a trained adapter
pixi run -e vlm rerun <job> p --test                     # the searched program
pixi run -e vlm rerun <job> t --test                     # the text route, trained again

# the file searches (cnn-search, tf-search and their repeats)
pixi run -e jax rerun-ladder cnn-search candidate --round 3
pixi run -e jax rerun-ladder cnn-search final --test --full-test
pixi run -e jax rerun-ladder cnn-search bestval --test --full-test        # f_bestval, the file's own input code

# an image encoder (enc-siglip2, enc-dinov3)
pixi run -e jax rerun-ladder enc-siglip2 probe --test
pixi run -e jax rerun-ladder enc-siglip2 final --test --full-test

# the baseline
pixi run -e jax baseline --out runs/baseline --train-seconds 24000 --test
```

Each rerun writes to `runs/rerun/<job>/<what>/` and ends with the recorded RMSE, the new one and the difference (also in
`rerun.json`).

Stage `b` needs the adapter its record names (`b_on` and `b_text_round` in `job.json`): round 1 in every job, round 4 in
`lfm3-vl-2b`. If it is missing, the command asks you to run `candidate` with that `--round` first. Stage `t` records its
training pairs again, trains the adapter for as long as the kept reading had, and scores the final program on the second
300. Qwen3.5 9B has no stage `b`.

On one machine a whole model job is stage `o`, stage `d`, 20 candidates, the final and stage `b`, in that order: 20
times 20 minutes plus 2 hours of training, plus loading and scoring. The scripts in `cloud/` only spread this over
machines. Five search runs across the model jobs are recorded as failed (`state` in `candidates.csv`) and have no score
to compare with.

### The shared-loader runs

```
pixi run fetch-extra                                                           # 26 GB
pixi run --frozen check-manifest                                               # are the sky splits the recorded ones?
pixi run -e jax build-cache --candidate results/jobs/cnn-search/shared_loader/candidate.py --data gz2 --out build/cache/cnn-search
pixi run -e jax rerun-ladder cnn-search bestval --shared                       # shared_f_bestval (--seed 1 for the second seed)
pixi run -e jax rerun-ladder cnn-search moredata --data all                    # shared_f_moredata_all; build its cache with --data all
pixi run -e jax rerun-ladder cnn-search bestval --shared --stored <run folder> --test --full-test
pixi run -e jax rerun-ladder cnn-search bestval --shared --steps 2500          # by step count instead of by the clock
```

`--stored` loads the weights of an earlier run, predicts the validation pool again and refuses if the predictions differ
from the run's. With `--steps N` a run sees exactly the batches the recorded one saw in its first N steps. The
arithmetic on the GPU still does not repeat bit for bit.

## How far a second run lands from the first

One new machine was set up from nothing with the steps above, and two recorded 2-hour finals were trained again. Each
ran once and nothing was tuned to make them agree.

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
  first 300), the second learned (0.1799). The logs don't say why.
* Stage `b` of `smolvlm-256m` did not come back on a second new machine. The 20-minute text run gave 0.356895 against
  0.359640. The recorded prompt on that new adapter gave 0.344240 against 0.311251, because 1,309 of 9,000 values could
  not be parsed, up from 124. The prompt had been optimised for the old adapter.
* `qwen35-2b`'s program search returned the program it was given, and two scoring passes of that program differ by
  0.0028 on the same 300 galaxies. The next largest gap of this kind is 0.0011 and the median 0.00003
  (`scoring_repeatability.csv`).

The other rerun commands were each tried once from a clean install. Stage `o` of `smolvlm-256m` gave 0.356796 again,
which only shows that the fallback is deterministic, since no reply could be parsed either time. Stage `d` gave 0.339699
against 0.340393. A 5-minute `candidate` and a 5-minute `probe` of `enc-siglip2` ran through. Not tried: `tf-search`,
20-minute candidates of `cnn-search`, a 2-hour encoder final and the training of the baseline. The records of these
reruns are not in the repository.

Things that differ between two runs of one record:

* The augmentation draws. The trainers seed them from the clock or the operating system.
* The number of steps, since the clock decides (5,878 against 5,934 for the model above, 89,544 against 89,592 for the
  CNN). The learning-rate schedule then ends at another point.
* GPU arithmetic.
* Which replies can be parsed, for the stages that read text.

The validation pool was drawn with seed 20180402, the test subset with 20180403, the examples in the prompt with 7.
Configs carry their own seed, 0 in all search runs and first finals except round 20 of `qwen35-4b`. Runs made to measure
the spread between seeds use 1 and 2.

## The baseline on two backends

`baseline/train.py` is backend-neutral Keras 3. The recorded run used PyTorch (`pixi run -e vlm baseline-recorded`), the
default here is JAX (`pixi run -e jax baseline`). It was trained once and its weights were scored on both: 0.202379 on
JAX and 0.202382 on PyTorch with dropout off, 0.2025 and 0.2026 with 50 dropout passes, on the first 300 validation
galaxies. `baseline-rescore` (`-e vlm`) and `baseline-rescore-jax` (`-e jax`) score saved weights, with or without new
batch-norm statistics.

The vision-language models run on PyTorch and the encoders on Keras with JAX, so those two differ in framework as well
as in model (`models.csv` names the framework per job; `lfm3-vl-2b` is PyTorch too).

## Hardware, and what the first round cost

Each run had one NVIDIA L4 (24 GB) to itself, with 8 virtual CPUs, 32 GB of RAM and a 200 GB disk, on Ubuntu 22.04 with
driver 580. A search spread its 20 runs over up to four such machines. The drivers and the proposer ran on a separate
machine without a GPU.

<details>
<summary>GPU-hours of the first round, job by job (240.75 in all)</summary>

| job | GPU-hours of its machines | training time in its records (h) | search runs |
|---|---:|---:|---:|
| baseline | 12.46 | 6.67 | 0 |
| cnn-search | 19.28 | 8.43 | 20 |
| enc-dinov3 | 10.82 | 8.88 | 20 |
| enc-siglip2 | 14.24 | 8.88 | 20 |
| gemma4-e2b | 20.85 | 8.34 | 20 |
| lfm25-vl-16b | 15.43 | 8.67 | 20 |
| lfm25-vl-450m | 14.02 | 8.67 | 20 |
| qwen35-08b | 18.39 | 8.67 | 20 |
| qwen35-2b | 17.17 | 8.67 | 20 |
| qwen35-4b | 20.04 | 8.34 | 20 |
| qwen35-9b | 17.73 | 8.34 | 20 |
| smolvlm-256m | 15.14 | 8.67 | 20 |
| smolvlm2-22b | 20.22 | 8.00 | 20 |
| tf-search | 16.27 | 8.59 | 20 |
| the reruns above | 5.20 | | |
| set-up and smoke runs | 3.48 | | |
| all of the above | 240.75 | 117.81 | |

The first column counts machines from start to stop, so set-up, downloads and idle time are in it. A machine handed from
one job to another counts for the job it was working for. `job_vm_hours` in `approaches.csv` counts it under the job
that created it instead, so single jobs differ and the totals agree (232.06 for the 14 jobs). The second column adds up
the training seconds of the search runs and the final. The two encoders also have their frozen probe in it, the baseline
its single run, and `qwen35-08b` only the first start.

</details>

That table stops before most of the work. The repeated searches, the program and text-route searches and the later runs
are not in it. `ladder_cost_summary.csv` has the hours the runs themselves recorded per group, 874 in all with the first
round included, and `lfm3_gpu_hours.csv` has 190.8 machine-hours for LFM3-VL-2B. These measure different things and
can't be added.
