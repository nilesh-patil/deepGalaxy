# Train a run again

A recorded run can be trained again from its stored settings. The command prints the old and the new error side by side.
You need Linux and an NVIDIA graphics card (GPU) with a driver recent enough for CUDA 13. All recorded runs used an
NVIDIA L4 with 24 GB of memory.

## One model

The smallest vision-language model, SmolVLM 256M, is a good first try. It trains for 2 hours and then scores the test
galaxies. For the full test split that took 437 seconds in the recorded run.

```bash
pixi install --frozen -e vlm
pixi run --frozen fetch-data
pixi run --frozen check
pixi run --frozen -e vlm rerun smolvlm-256m final --test --full-test
```

`check` has to end with `"ok": true`. The last command writes to `runs/rerun/smolvlm-256m/final/`. Its `rerun.json` has
the recorded error, the new one and the difference for each set of galaxies.

Its training time is fixed at 7,200 seconds, whatever the card. A faster GPU sees more pictures in that time, and that
is a different experiment.

## What else can be trained

| what | command | training |
|---|---|---|
| the best 20-minute run of a search | `rerun <job> candidate` | 20 minutes |
| the 2-hour run | `rerun <job> final` | 2 hours |
| the text route | `rerun <job> t` | as long as the kept copy had |
| a searched network | `rerun-ladder cnn-search final` | 2 hours |
| the same, scored every 5 minutes, best copy kept | `rerun-ladder cnn-search bestval` | 2 hours |
| an image encoder | `rerun-ladder enc-siglip2 final` | 2 hours |
| the 2018 network | `baseline` | 6.7 hours |

`rerun` runs in the `vlm` environment, and `rerun-ladder` and `baseline` run in `jax`. Two cases differ: LFM3-VL-2B
needs `-e lfm3` in place of `-e vlm`, and the text route needs the `search` environment installed as well. Add `--test
--full-test` for the test scores. `baseline` takes other options and prints no comparison. The prompts can be scored
again too, without training. [Environments and commands](../reference/commands.md#training-a-recorded-run-again) has the
full commands and options, and the [glossary](../reference/glossary.md#jobs) lists the names of the jobs.

A search can't be repeated this way. It would propose other candidates and find another winner.

## Where the second run lands

A second run lands close to the recorded score, though not on the same number. I tried the command above once on a new
machine:

| galaxies | recorded | again |
|---|---:|---:|
| first 300 of the validation pool | 0.178385 | 0.178404 |
| test subset, 2,000 | 0.174432 | 0.174860 |
| full test, 18,797 | 0.176679 | 0.176766 |

The error is the root mean square error, or RMSE, of the vote shares. Lower is better. The random changes to the
training pictures differ from run to run, and so does the number of steps that fit into two hours. Some recipes land
much further apart than this one, and [comparing runs](../guide/comparing-runs.md#a-second-run-of-the-same-recipe) has
those cases.
