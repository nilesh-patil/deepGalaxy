<img src="docs/figures/banner.svg" width="880" alt="deepGalaxy. A drawing of three galaxies made by a script, not an image from the dataset.">

# deepGalaxy

[Galaxy Zoo](https://www.galaxyzoo.org) volunteers looked at pictures of galaxies and answered up to ten questions about
each one, such as whether it has a bar or how many spiral arms. In 2017-18 I trained CNNs here to predict how their
votes split. I came back to the same task with ten small vision-language models, two image encoders and two automated
searches that write whole training scripts and try them out. Everything is scored on the same test galaxies as the old
network, with the same scorer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/approaches-dark.svg">
  <img src="docs/figures/approaches-light.svg" width="880" alt="Dot plot of test error, one row per approach. No untrained model gets below 0.277, the error of always answering the average. Most trained heads, encoders and searched networks are below the 2018 network at 0.198.">
</picture>

Each mark is one model or one run, scored on the same 18,797 test galaxies. The filled ones are the first comparison;
the rings and diamonds I decided on after seeing test scores. A cross can be from either group and came within 0.002 of
what its own average answer would score. Nothing was trained for the top three rows. Most of the trained models were
trained only once, and two marks 0.001 apart could swap places next time. The 2018 network trained for 6.7 hours, the
adapters in the fourth row for 20 minutes and everything below them for 2 hours. DINOv3 and the two searches were
trained a second time, with a validation score every 5 minutes and the best copy kept. The other models with a head did
not get that.

## Results

RMSE over 30 vote shares on the full test split. Where several models were tried, the row shows the one that did best on
validation data. Only a second run of DINOv3, at 0.1749, scored lower on the test than the model shown for its group.
The last column is the job and stage of the row in `approaches.csv`; the [glossary](docs/glossary.md) explains both.

| approach | RMSE | record |
|---|---:|---|
| plain prompt, Gemma 4 E2B | 0.3227 | `gemma4-e2b` `o` |
| optimised prompt, Qwen3.5 9B | 0.2877 | `qwen35-9b` `d` |
| searched prompt program, Qwen3.5 0.8B | 0.2831 | `qwen35-08b` `p` |
| *the training average, for every galaxy* | *0.2771* | |
| optimised prompt on a 20-minute adapter, Qwen3.5 2B | 0.2612 | `qwen35-2b` `b` |
| **the 2018 network, retrained** | **0.1980** | `baseline` `recomputed_bn_best` |
| text route, 2 hours of training, Qwen3.5 2B | 0.1908 | `qwen35-2b` `t` |
| searched CNN, first 2-hour run | 0.1854 | `cnn-search` `f` |
| regression head, LFM2.5-VL 1.6B | 0.1765 | `lfm25-vl-16b` `f` |
| image encoder and head, SigLIP 2 | 0.1758 | `enc-siglip2` `f` |
| later: searched CNN, best reading of a second search | 0.1721 | `cnn-search-repeat` `f_bestval_kept` |
| later: searched CNN, with three more campaigns | 0.1719 | `cnn-search` `shared_f_moredata_all_kept` |

The text route has no regression head, but it doesn't write its numbers out either. The model answers each question with
a letter or a digit, and the score comes from the probabilities of those.

### Prompting without training

A script that answers the training average for every galaxy gets 0.277. None of the first nine models beat it without
training, with the plain prompt, an optimised prompt or a searched program. The closest was the searched program for
Qwen3.5 0.8B at 0.283, and that one had collapsed. Its own average answer would have scored 0.284. The tenth model,
LFM3-VL-2B, did not beat 0.277 without training either. It has [its own page](docs/lfm3-vl-2b.md).

### Two hours of training

With a LoRA adapter and a small regression head in place of the text answer, eight of the nine models beat the 2018
network on their first try. The ninth, Qwen3.5 0.8B, collapsed on its first start and reached 0.178 on the second.
SigLIP 2, an image encoder without a language model, scored as low as any of them. Through the text route only Qwen3.5
2B got past the 2018 network (0.191); the other eight ended at 0.201 or above.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/size-dark.svg">
  <img src="docs/figures/size-light.svg" width="880" alt="Scatter of parameters against test error for 14 models. Error does not fall with size: a 256M and a 1.6B model score 0.177 and 0.176, a 9B model 0.184.">
</picture>

Bigger models did not do better here, but they all had the same two hours. Qwen3.5 9B saw 35,808 images in that time and
LFM2.5-VL 450M saw 456,624, so the chart can't separate size from the amount of training. The vertical axis starts at
0.168. I ran the DINOv3 config twice and got 0.194 and 0.175. The best reading of the second run was its last, so all of
that gap is run-to-run difference.

### The searched networks trained for too long

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readings-dark.svg">
  <img src="docs/figures/readings-light.svg" width="880" alt="Validation error every five minutes for the searched CNN and transformer. On Galaxy Zoo 2 alone both are best after 15 to 35 minutes and then get worse. With three more campaigns the best point comes later and is lower.">
</picture>

The files were picked on 20-minute runs and then trained for 2 hours. The Galaxy Zoo 2 runs in this chart were at their
best after 15 to 35 minutes and got worse from there. Scoring the copy with the lowest validation error instead of the
last one takes the first searched CNN from 0.185 to 0.174. That pair of runs used the file's own input code and is not
in the chart; its best copy came at minute 70. Images from three more Galaxy Zoo campaigns push the turning point back
and take off another 0.0025 to 0.0027 for the CNN, 0.0007 to 0.0016 for the transformer. Those runs also have an extra
output head per campaign, so I can't say how much of it is the images. The rings mark the lowest error on the same 2,000
galaxies used to choose them, so those values are a little too good.

### Error by number of votes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/votes-dark.svg">
  <img src="docs/figures/votes-light.svg" width="880" alt="Answers with one vote behind them are 11.5 percent of the scored answers and 48.1 percent of the searched CNN's squared error. With ten or more votes the CNN is at 0.080, near the counting-noise floor of 0.065.">
</picture>

A question far down the tree sometimes reaches a single volunteer. The target is then 0 or 1 and every model misses it
by a lot. Those answers are 11.5% of what is scored and 48.1% of the searched CNN's squared error. With ten or more
votes the searched CNN is at 0.080 and the 2018 network at 0.138. The upright bar in the chart is the floor, 0.065 in
that group: counting noise alone gives at least that much, if volunteers vote independently.

## The task

```mermaid
flowchart LR
  A["smooth or featured?"] -->|smooth| R["how rounded?"]
  A -->|featured| E["edge-on disk?"]
  E -->|yes| BS["bulge shape?"]
  E -->|no| B["bar?"]
  B --> S["spiral arms?"]
  S -->|yes| W["how tightly wound?"]
  W --> N["how many arms?"]
  N --> P["how big is the bulge?"]
  S -->|no| P
  R --> O["anything odd?"]
  BS --> O
  P --> O
```

Ten questions with 30 possible answers. For each galaxy the target is the share of volunteers who picked each answer.
The score is the root mean square error over every answer whose question got at least one vote. Lower is better, and
always answering the training average gives 0.277. The galaxies come from the SDSS part of Galaxy Zoo Evo
(`mwalmsley/gz2`): 170,377 to train on, 2,000 held out for validation, 18,797 for the test.

## Try it

To look at the numbers you need [pixi](https://pixi.sh) and a minute. The clone leaves out the 2.8 GB of trained weights;
no table needs them, and [weights/README.md](weights/README.md) says how to get them.

```
git clone https://github.com/nilesh-patil/deepGalaxy.git && cd deepGalaxy
curl -fsSL https://pixi.sh/install.sh | sh
pixi install --frozen
pixi run --frozen python -c "import pandas as pd; t = pd.read_csv('results/tables/ladder_summary.csv'); print(t[['rung', 'kind', 'representative_model', 'representative_test_rmse']].round(4).to_string(index=False))"
```

Rebuilding the tables from the stored predictions takes 40 to 60 minutes on 8 cores, no GPU:

```
pixi run --frozen fetch-data      # the labels, about 2.5 GB
pixi run --frozen check           # are the splits and the scorer the recorded ones?
pixi run --frozen reproduce       # 74 of the 75 tables; the last needs the other campaigns, see docs/reproduce.md
```

With an NVIDIA GPU you can train a recorded run again and see the old and the new score side by side. This one takes
about 2 hours on an L4:

```
pixi run -e vlm rerun smolvlm-256m final --test --full-test
```

`pixi run --frozen -e test test` runs the tests. None of them needs a GPU, and those that need the labels skip without
them. With the labels they are slow: one file rebuilds the tables and took 37 minutes on a busy machine.

## Where things are

| folder | |
|---|---|
| `vlm/` | data access, the scorer, prompts, LoRA training and scoring of the vision-language models |
| `search/` | the searches, the job drivers, and every script that writes a table |
| `encoders/` | SigLIP 2 and DINOv3 with the same head |
| `cnn/`, `transformer/` | the harness for the two file searches, and the files they started from |
| `baseline/` | the 2018 DenseNet on a current Keras |
| `extra/` | the other Galaxy Zoo campaigns, one split by sky position, the shared image loader |
| `cloud/` | scripts that start and stop the GPU machines |
| `results/` | records, predictions and [75 tables](results/README.md) |
| `weights/` | [trained weights](weights/README.md), in Git LFS |
| `tests/` | 40 test files |

The `.py` files at the top level are the 2017-18 code, unchanged: the networks in `model_*.py` and `*_utils.py`, the
image pipeline (crop, resize, adaptive histogram equalisation, flips and rotations) in `data.py` and `generator.py`. It
is Keras 2, and most of it won't import with the packages pinned now. `baseline/` is the version that runs. It takes its
network from `densenet_utils.py`, which still works. The two `*net_utils.py` files are adapted from other people's code,
named in [THIRD_PARTY.md](THIRD_PARTY.md).

## More to read

| page | |
|---|---|
| [docs/glossary.md](docs/glossary.md) | what `o`, `d`, `p`, `b`, `t` and `f` stand for, and which 2,000 galaxies are which |
| [docs/experiments.md](docs/experiments.md) | how each search and each later run was done |
| [docs/lfm3-vl-2b.md](docs/lfm3-vl-2b.md) | one model taken through every step |
| [docs/analyses.md](docs/analyses.md) | noise floor, error split, shared mistakes, leakage check, cost |
| [docs/data.md](docs/data.md) | splits, the sky matching of four campaigns, the shared loader |
| [docs/reproduce.md](docs/reproduce.md) | rebuilding tables, training again, how far a second run lands from the first |
| [docs/commands.md](docs/commands.md) | environments and tasks |

## Limits

All of this is one dataset on one kind of GPU, and most runs have a single seed. Budgets were set by the clock, so
another card would train for a different number of steps. The searches picked their winners on 300 galaxies, so a score
on those is no independent check. Compare models on the test columns only.

## Credits

The votes are the work of the Galaxy Zoo volunteers, and without them there would be nothing here to predict. The
project lists them by name at [authors.galaxyzoo.org](http://authors.galaxyzoo.org). The votes were collected and
published by the Galaxy Zoo team. Mike Walmsley put them and the images into the form used here, the [Galaxy Zoo
Evo](https://huggingface.co/datasets/mwalmsley/gz2) datasets.

If you use the data, or anything here that was computed from it, please cite:

* Galaxy Zoo: Lintott et al. 2008, [MNRAS 389, 1179](https://ui.adsabs.harvard.edu/abs/2008MNRAS.389.1179L)
* Galaxy Zoo 2: Willett et al. 2013, [MNRAS 435, 2835](https://doi.org/10.1093/mnras/stt1458)
* Galaxy Zoo Evo: Walmsley et al. 2025, [arXiv:2512.23691](https://arxiv.org/abs/2512.23691)

The images are from the [Sloan Digital Sky Survey](https://www.sdss.org). The runs with more data also use Galaxy Zoo
DESI, Hubble and CANDELS; their papers are in [DATA_LICENCE.md](DATA_LICENCE.md#citation).

## Licence

The code is under the [MIT licence](LICENSE). The data is not: it is CC BY-NC-SA 4.0, and so is whatever here was
computed from it, the predictions, tables and charts included ([DATA_LICENCE.md](DATA_LICENCE.md)). The weights come
under the data's terms and those of their base models ([weights/README.md](weights/README.md)).
