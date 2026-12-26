# Environments and commands

This page lists every environment and every task of the repository. It also gives the command lines for training a
recorded run again and for starting a new search. [Getting started](../getting-started/index.md) has the common ones
step by step.

Everything runs through [pixi](https://pixi.sh) from `pixi.toml` and `pixi.lock`, with each package pinned to the
version of the recorded runs. Use `--frozen`: the environment is then exactly what the lock holds. `--locked` refuses
this workspace (pixi 0.84 and 0.86), because the `jax` environment leaves out two packages that KerasHub declares for
its text models. Arguments go after the task name.

## Environments

| environment | for | GPU |
|---|---|---|
| default | data, splits, scorer, every table | no; linux-64 and osx-arm64 |
| `test` | the tests | no; linux-64 and osx-arm64 |
| `search` | the driver side: prompt optimisation, the searches, the job drivers | no |
| `cloud` | starting, listing and stopping cloud machines | no |
| `vlm` | the vision-language models (PyTorch, transformers, PEFT) and the baseline as it was recorded | yes |
| `lfm3` | `vlm` with transformers 5.21.0 instead of 5.26.0, for LFM3-VL-2B and the decision model | yes |
| `jax` | Keras 3 on JAX: the file searches, the image encoders, the baseline | yes |
| `docs/pixi.toml` | this website and the examples: Sphinx, matplotlib, pandas | no; linux-64 and osx-arm64 |

Only the default and the `test` environment of the main file also work on osx-arm64; the other five are linux-64 only.
The three GPU environments need a driver new enough for CUDA 13 wheels; the recorded runs had driver 580.

The last row is a workspace of its own with its own lock file, so that the packages of the website can't move those of
the experiments.

## Tasks without a GPU

Default environment, `pixi run --frozen <task>`:

| task | what it does |
|---|---|
| `fetch-data` | downloads Galaxy Zoo 2 at the pinned revision and prints its folder |
| `check` | draws the splits again and compares split and scorer fingerprints |
| `score` | scores a predictions file; arguments `<predictions.jsonl> <split> [n]` |
| `predictions` | lists the stored prediction arrays |
| `reproduce` | rebuilds every table in a scratch folder and compares with `results/tables` |
| `tables`, `analysis`, `approaches`, `prompt-compare`, `program-tables`, `proposer-tables`, `posttraining`, `cost-plan`, `analyses`, `ladder`, `lfm3-tables` | write some of the tables into `results/tables`; [the list of tables](tables.md) says which writes what |
| `readme-figures` | draws the charts in `docs/figures`; `--check` compares only |
| `fetch-extra`, `verify-extra` | download the three other campaigns (26 GB); check the hashes of the files |
| `build-manifest`, `check-manifest` | build the [split by sky position](data-details.md#four-campaigns-one-split); build it again and compare |
| `lfm3-export` | copies the LFM3-VL-2B records and predictions from `runs/` into `results/lfm3` |

The tests have an environment of their own:

```bash
pixi run --frozen -e test test
```

None of the tests needs a GPU, and those that need the labels are skipped when the labels are missing. With the labels
they are slow: one file rebuilds the tables and took 37 minutes on a busy machine.

`pixi task list -e <environment>` prints every task with its description.

## Rebuilding the tables

`reproduce` runs every module that writes tables (`MODULES` in `search/reproduce.py`) into a scratch folder and compares
each CSV with the one in `results/tables/`. It checks each pair byte for byte first, then cell by cell. Text must match
exactly, and numbers must agree within a relative difference of 1e-9, which leaves room for another processor adding up
in another order. It prints how many tables were identical and exits with status 1 and a list if anything differs.
Without the three other campaigns that is always so, because `leakage_check.csv` can't be rebuilt. Passing `--keep
<folder>` leaves the rebuilt tables in that folder.

Leave the number of threads alone. With two threads the last digits of the resampled sums change and `posttraining.csv`
falls outside the tolerance. On linux-64 every file came out byte for byte. Nobody has tried osx-arm64, which the lock
also covers.

What it reads:

* `results/jobs/<job>/`, the records of every job.
* `results/predictions/<job>/<stage>.<split>.npz`, 30 answers per galaxy, for the finals, the prompt stages, the
  20-minute winners, the baseline and the later runs.
* `results/lfm3/`, the same for LFM3-VL-2B.
* the labels, from the dataset itself.

Before a prediction file is used it is scored and compared with the recorded number (`analysis_checks.csv`,
`lfm3_checks.csv`). `tests/test_results_only.py` fails if a module that writes tables opens anything under `runs/`, the
raw output that is not in the repository.

The other table tasks write into `results/tables` directly. `winner_reselection.csv` has no task of its own; run `pixi
run --frozen python -m search.reselection` after `analyses`. Those that need the labels read `GZ2_DIR`, the folder
`fetch-data` prints. Without it several of them leave the old files in place and only say so in the output. `reproduce`
finds the folder by itself. `leakage_check.csv` also needs `GZ_EXTRA_DIR`, a folder with one sub-folder per set
(`gz_desi/data/*.parquet`, `gz_hubble/...`, `gz_candels/...`), and [the rebuild
page](../getting-started/rebuild.md#the-missing-table) says how to make one.

## Tasks on one GPU

Environment `vlm`:

| task | what it does |
|---|---|
| `evaluate` | scores a model as shipped, or a trained run, on a split |
| `train` | trains one config and scores it on the validation subset |
| `rerun` | trains or scores a recorded run of a vision-language model again |
| `baseline-recorded` | trains the 2018 DenseNet as recorded, Keras 3 on PyTorch |
| `baseline-rescore` | scores saved baseline weights, with or without new batch-norm statistics |
| `serve` | serves one model state for the prompt optimiser |
| `train-requests` | trains the text route on a program's recorded questions and target replies |

Environment `lfm3` has `evaluate`, `train`, `rerun`, `serve` and `train-requests` too, and two more:

| task | what it does |
|---|---|
| `constrained` | forces the reply onto the number grid and computes the expected value at each number |
| `decision` | scores or trains the decision model built on LFM3-VL-2B |

Environment `jax`:

| task | what it does |
|---|---|
| `harness`, `harness-transformer` | train one file of a file search under the fixed budget and score it |
| `encoder-train`, `encoder-evaluate` | train an image-encoder config; score a finished run on a split |
| `rerun-ladder` | trains a recorded run of the file searches or the image encoders again |
| `build-cache` | decodes the training images once for the [shared loader](data-details.md#the-shared-loader) |
| `baseline`, `baseline-rescore-jax` | train the 2018 DenseNet on JAX; score saved weights there |

Some complete lines:

```bash
# a model as shipped
pixi run --frozen -e vlm evaluate --model qwen3.5-0.8b --split val --n 300 \
    --out runs/o
pixi run --frozen -e vlm train --set model=qwen3.5-0.8b --set route=head \
    --train-seconds 1200 --val-n 300 --out runs/ft
pixi run --frozen -e jax harness --candidate cnn/rungs/convnet.py \
    --out runs/rung0 --train-seconds 1200
pixi run --frozen -e jax harness-transformer \
    --candidate transformer/rungs/patch_sigmoid.py --out runs/t0
pixi run --frozen -e jax encoder-train --set model=dinov3-base \
    --set encoder=frozen --train-seconds 1200 --out runs/probe
pixi run --frozen -e jax baseline --out runs/baseline \
    --train-seconds 24000 --test
```

## Training a recorded run again

The recorded prompt, config or model file is scored or trained again, and the new number is printed beside the old one.
No proposer is involved. A proposer is the outside command that suggests new candidates during a search. Pick a job from
the [list](glossary.md#jobs). For `lfm3-vl-2b`, use `-e lfm3` in place of `-e vlm`. Stages `p` and `t` run their program
in the `search` environment as well, so install that one too.

A vision-language model:

```bash
# as shipped
pixi run --frozen -e vlm rerun <job> o --test

# with the optimised prompt
pixi run --frozen -e vlm rerun <job> d --test

# one 20-minute search run (default: the best one)
pixi run --frozen -e vlm rerun <job> candidate --round 7

# the winning config, 2 hours
pixi run --frozen -e vlm rerun <job> final --test --full-test

# the optimised prompt on a trained adapter
pixi run --frozen -e vlm rerun <job> b --test

# the searched program
pixi run --frozen -e vlm rerun <job> p --test

# the text route, trained again
pixi run --frozen -e vlm rerun <job> t --test
```

The file searches (`cnn-search`, `tf-search` and their repeats):

```bash
# one 20-minute search run
pixi run --frozen -e jax rerun-ladder cnn-search candidate --round 3

# the winning file, 2 hours
pixi run --frozen -e jax rerun-ladder cnn-search final --test --full-test

# f_bestval, the file's own input code
pixi run --frozen -e jax rerun-ladder cnn-search bestval --test --full-test
```

An image encoder (`enc-siglip2`, `enc-dinov3`), the run with the frozen encoder and the 2-hour final:

```bash
pixi run --frozen -e jax rerun-ladder enc-siglip2 probe --test
pixi run --frozen -e jax rerun-ladder enc-siglip2 final --test --full-test
```

The baseline:

```bash
pixi run --frozen -e jax baseline --out runs/baseline \
    --train-seconds 24000 --test
```

`--test` scores the test subset of 2,000 galaxies, and `--full-test` scores the whole test split. For `baseline`,
`--test` does both, and there is no comparison with the recorded run. Each rerun writes to `runs/rerun/<job>/<what>/`
and prints the recorded RMSE, the new one and the difference. The same numbers are saved in `rerun.json`. RMSE is the
root mean square error of the vote shares, and lower is better.

Stage `b` needs the adapter its record names (`b_on` and `b_text_round` in `job.json`): round 1 in the eight jobs of the
first comparison that have this stage, round 4 in `lfm3-vl-2b`. If it is missing, the command asks you to run
`candidate` with that `--round` first. Qwen3.5 9B has no stage `b`. Stage `t` records its training pairs again, trains
the adapter for as long as the kept reading had, and scores the final program on the second 300 galaxies of the
validation pool.

On one machine a whole model job is stage `o`, stage `d`, 20 candidates, the final and stage `b`, in that order: 20
times 20 minutes plus 2 hours of training, plus loading and scoring. The scripts in `cloud/` only spread this over
machines. Five search runs across the model jobs are recorded as failed (`state` in `candidates.csv`) and have no score
to compare with.

Which of these commands I have tried, and how far the new scores were from the old ones, is under
[second runs](experiments.md#second-runs).

### The shared-loader runs

```bash
# the other campaigns, 26 GB
pixi run --frozen fetch-extra

# are the sky splits the recorded ones?
pixi run --frozen check-manifest

# decode the training images once
pixi run --frozen -e jax build-cache \
    --candidate results/jobs/cnn-search/shared_loader/candidate.py \
    --data gz2 --out build/cache/cnn-search

# shared_f_bestval (--seed 1 for the second seed)
pixi run --frozen -e jax rerun-ladder cnn-search bestval --shared

# shared_f_moredata_all; build its cache with --data all
pixi run --frozen -e jax rerun-ladder cnn-search moredata --data all

# score the weights an earlier run kept
pixi run --frozen -e jax rerun-ladder cnn-search bestval --shared \
    --stored <run folder> --test --full-test

# by step count instead of by the clock
pixi run --frozen -e jax rerun-ladder cnn-search bestval --shared \
    --steps 2500
```

`--stored` loads the weights of an earlier run, predicts the validation pool again and refuses if the predictions differ
from the run's. With `--steps N` a run sees exactly the batches the recorded one saw in its first N steps. The
arithmetic on the GPU still does not repeat bit for bit.

## Searching again

A search needs a proposer: any command that reads a prompt on stdin and prints a reply, named in the environment
variable `PROPOSER_CMD` (`search/reflect.py`). Nothing else needs it. A new search will not propose the same candidates,
so expect other runs and another winner. To check a number, rerun the record instead.

The drivers start their own cloud machines through `cloud/`. `--pool 1` keeps a job to one GPU at a time. With `--pixi`,
`job` runs every step on its machines from the lock file; LFM3-VL-2B was run that way.

```bash
# a model job end to end
pixi run --frozen -e search job --job <job> --model qwen3.5-0.8b

# an image-encoder job: frozen probe, then the search
pixi run --frozen -e search job --job <job> --model siglip2-base

# the open model search: 20 files, then a 2-hour final
pixi run --frozen -e search ladder-job --job cnn-search

# the same for the plain transformer
pixi run --frozen -e search formulation-job --job tf-search

# the baseline on its own machine
pixi run --frozen -e search baseline-job --job baseline

# optimise the proposer's instructions
pixi run --frozen -e search proposer-gepa --job cnn-search-dspy

# a file search with its best-reading final
pixi run --frozen -e search proposer-search-job --job <job>

# variant A, then its winner on a split
pixi run --frozen -e search program-search --job <job>
pixi run --frozen -e search program-score <split> --job <job>

# variant B, step by step
pixi run --frozen -e search text-search --job <job>
pixi run --frozen -e search text-two-hour --job <job>
pixi run --frozen -e search text-gepa --job <job>
pixi run --frozen -e search text-final --job <job>
pixi run --frozen -e search text-final-cost --job <job>

# from runs/ into results/
pixi run --frozen -e search export

# the machines and their GPU-hours
pixi run --frozen -e cloud vm-status

# stop every machine at a GPU-hour limit
pixi run --frozen -e cloud guard 300
```

`proposer-search-job` takes `--arm transformer` for the `tf-search` jobs and `--instructions-file` for the optimised
proposer. On a test split `program-score` also wants `--winner-check <winner_check.json>`, and `text-final` wants
`--final-check <final_check.json>`. These are the notes written after the winner's file was read by hand.

The pieces the drivers call can also be run alone: `prompt-search`, `config-search`, `ladder-search`,
`formulation-search`, `adapt`, `program-run` (all `-e search`), `serve` and `train-requests` (`-e vlm` or `-e lfm3`),
`build-cache` (`-e jax`) and `vm-stop` (`-e cloud`).

## The website and the examples

```bash
# build this site into docs/_build/html; warnings are errors
pixi run --manifest-path docs/pixi.toml --frozen html

# look at it on http://localhost:8000
pixi run --manifest-path docs/pixi.toml --frozen serve

# remove everything a build wrote
pixi run --manifest-path docs/pixi.toml --frozen clean

# run one example
pixi run --manifest-path docs/pixi.toml --frozen python \
    examples/plot_00_approaches.py
```

The last line runs one script of the [example gallery](../gallery/index.rst). With a display a window opens; without one
the script prints its numbers and ends.

Next to this page: [the tables](tables.md) and [the glossary](glossary.md) of the names used here.
