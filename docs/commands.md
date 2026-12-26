# Environments and tasks

[Back to the README](../README.md)

Everything runs through [pixi](https://pixi.sh) from `pixi.toml` and `pixi.lock`, with each package pinned to the
version of the recorded runs. Use `--frozen`: the environment is then exactly what the lock holds. `--locked` refuses
this workspace (pixi 0.84 and 0.86), because the `jax` environment leaves out two packages that KerasHub declares for
its text models.

| environment | for | GPU |
|---|---|---|
| default | data, splits, scorer, every table | no; linux-64 and osx-arm64 |
| `test` | the tests | no |
| `search` | the driver side: prompt optimisation, the searches, the job drivers | no |
| `cloud` | starting, listing and stopping cloud machines | no |
| `vlm` | the vision-language models (PyTorch, transformers, PEFT) and the baseline as it was recorded | yes |
| `lfm3` | `vlm` with transformers 5.21.0 instead of 5.26.0, for LFM3-VL-2B and the decision model | yes |
| `jax` | Keras 3 on JAX: the file searches, the image encoders, the baseline | yes |

Only the default and the `test` environment also work on osx-arm64; the other five are linux-64 only. The three GPU
environments need a driver new enough for CUDA 13 wheels; the recorded runs had driver 580.

Arguments go after the task name. `pixi task list -e <environment>` prints every task with its description.

## No GPU

```
pixi run --frozen fetch-data                 # the dataset at the pinned revision; prints its folder
pixi run --frozen check                      # draw the splits again, compare split and scorer fingerprints
pixi run --frozen score <predictions.jsonl> <split> [n]
pixi run --frozen reproduce                  # every table, in a scratch folder, compared with results/tables
pixi run --frozen readme-figures             # the charts in docs/figures; --check compares only
pixi run --frozen -e test test
```

The single table tasks are `tables`, `analysis`, `posttraining`, `prompt-compare`, `approaches`, `cost-plan`,
`program-tables`, `proposer-tables`, `analyses`, `ladder` and `lfm3-tables`. They write into `results/tables` directly;
[results/README.md](../results/README.md) says which writes what. Those that need the labels read `GZ2_DIR`, the folder
`fetch-data` prints. Without it several of them leave the old files in place and only say so in the output. `reproduce`
finds the folder by itself.

For the other campaigns there are `fetch-extra` (26 GB), `verify-extra`, `build-manifest` and `check-manifest`, see
[data](data.md).

## One GPU

```
pixi run -e vlm evaluate --model qwen3.5-0.8b --split val --n 300 --out runs/o            # a model as shipped
pixi run -e vlm train --set model=qwen3.5-0.8b --set route=head --train-seconds 1200 --val-n 300 --out runs/ft
pixi run -e jax harness --candidate cnn/rungs/convnet.py --out runs/rung0 --train-seconds 1200
pixi run -e jax harness-transformer --candidate transformer/rungs/patch_sigmoid.py --out runs/t0
pixi run -e jax encoder-train --set model=dinov3-base --set encoder=frozen --train-seconds 1200 --out runs/probe
pixi run -e jax baseline --out runs/baseline --train-seconds 24000 --test
```

Training a recorded run again is `rerun` and `rerun-ladder`, in [reproduce](reproduce.md#training-a-recorded-run-again).

## Searching again

A search needs a proposer: any command that reads a prompt on stdin and prints a reply, named in the environment
variable `PROPOSER_CMD` (`search/reflect.py`). Nothing else needs it. A new search will not propose the same candidates,
so expect other runs and another winner. To check a number, rerun the record instead.

The drivers start their own cloud machines through `cloud/`. `--pool 1` keeps a job to one GPU at a time.

```
pixi run -e search job --job <job> --model qwen3.5-0.8b        # a model job end to end
pixi run -e search job --job <job> --model siglip2-base        # an image-encoder job: frozen probe, then the search
pixi run -e search ladder-job --job cnn-search                 # the open model search: 20 files, then a 2-hour final
pixi run -e search formulation-job --job tf-search             # the same for the plain transformer
pixi run -e search baseline-job --job baseline                 # the baseline on its own machine
pixi run -e search proposer-gepa --job cnn-search-dspy         # optimise the proposer's instructions
pixi run -e search proposer-search-job --job <job>             # a file search with its best-reading final
pixi run -e search program-search --job <job>                  # variant A
pixi run -e search program-score <split> --job <job>           #   its winner on a split
pixi run -e search text-search --job <job>                     # variant B, followed by
pixi run -e search text-two-hour --job <job>                   #   text-gepa, text-final and text-final-cost
pixi run -e search export                                      # from runs/ into results/
pixi run -e cloud vm-status                                    # the machines and their GPU-hours
pixi run -e cloud guard 300                                    # stop every machine at a GPU-hour limit
```

`proposer-search-job` takes `--arm transformer` for the `tf-search` jobs and `--instructions-file` for the optimised
proposer. The pieces the drivers call can also be run alone: `prompt-search`, `config-search`, `ladder-search`,
`formulation-search`, `adapt`, `program-run` (all `-e search`), `serve` and `train-requests` (`-e vlm`), `build-cache`
(`-e jax`) and `vm-stop` (`-e cloud`).
