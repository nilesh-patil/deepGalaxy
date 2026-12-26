<img src="docs/figures/banner.svg" width="880" alt="deepGalaxy. A drawing of three galaxies made by a script, not an image from the dataset.">

# deepGalaxy

[Galaxy Zoo](https://www.galaxyzoo.org) volunteers looked at pictures of galaxies and answered up to ten questions about
each one, such as whether it has a bar or how many spiral arms. In 2017-18 I trained CNNs here to predict how their
votes split. I came back to the same task with ten small vision-language models, two image encoders and two automated
searches that write whole training scripts and try them out.

The documentation is at [www.nilesh42.science/deepGalaxy](https://www.nilesh42.science/deepGalaxy/), with
[pages to get started](https://www.nilesh42.science/deepGalaxy/getting-started/index.html), a
[guide to the results](https://www.nilesh42.science/deepGalaxy/guide/index.html),
[examples](https://www.nilesh42.science/deepGalaxy/gallery/index.html) and a
[reference](https://www.nilesh42.science/deepGalaxy/reference/index.html).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/approaches-dark.svg">
  <img src="docs/figures/approaches-light.svg" width="880" alt="Dot plot of test error, one row per approach. No untrained model gets below 0.277, the error of always answering the average. Most trained heads, encoders and searched networks are below the 2018 network at 0.198.">
</picture>

Each mark is one model or one run, scored on the same 18,797 test galaxies. The filled marks are the first comparison.
I decided on the rings and diamonds after seeing test scores. A cross can be from either group and came within 0.002 of
what its own average answer would score. Nothing was trained for the top three rows. Most of the trained models were
trained only once, and two marks 0.001 apart could swap places next time.

## Results

The table gives the root mean square error, or RMSE, over the 30 vote shares on the full test split. Lower is better.
Where several models were tried, the row shows the one that did best on validation data. Only a second run of DINOv3, at
0.1749, scored lower on the test than the model shown for its group. LFM3-VL-2B came after the others and is not in the
table; [its scores](https://www.nilesh42.science/deepGalaxy/guide/one-model.html) are on the site. The last column is
the job and stage of the row in `approaches.csv`; the
[glossary](https://www.nilesh42.science/deepGalaxy/reference/glossary.html) explains both.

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

No vision-language model beat the training average without training. After two hours of training, with a small
regression head in place of the text answer, eight of the first nine beat the 2018 network on their first try. The
searched prompt program in the table had collapsed to nearly the same answer for every galaxy. It and the text route
were also decided on after seeing test scores. All of this is one dataset on one kind of GPU, and most runs have a
single seed. [Comparing runs](https://www.nilesh42.science/deepGalaxy/guide/comparing-runs.html) says what that means
for close scores.

## Try it

To look at the numbers you need [pixi](https://pixi.sh) and a minute. The clone leaves out the 2.8 GB of trained
weights; no table needs them, and [weights/README.md](weights/README.md) says how to get them.

```
git clone https://github.com/nilesh-patil/deepGalaxy.git && cd deepGalaxy
curl -fsSL https://pixi.sh/install.sh | sh
pixi install --frozen
pixi run --frozen python -c "import pandas as pd; t = pd.read_csv('results/tables/ladder_summary.csv'); print(t[['rung', 'kind', 'representative_model', 'representative_test_rmse']].round(4).to_string(index=False))"
```

If you install pixi with the second line, open a new terminal before running the `pixi` commands.

Rebuilding the tables from the stored predictions takes 40 to 60 minutes on 8 cores, without a GPU:

```
pixi run --frozen fetch-data      # the labels, about 2.5 GB
pixi run --frozen check           # are the splits and the scorer the recorded ones?
pixi run --frozen reproduce       # 74 of the 75 tables; ends with status 1 because of the last
```

How to get the 75th table, score a trained model or train a recorded run again is in
[Getting started](https://www.nilesh42.science/deepGalaxy/getting-started/index.html).

## Where things are

| folder | |
|---|---|
| `docs/`, `examples/` | the website and the scripts of its example gallery |
| `vlm/` | data access, the scorer, prompts, LoRA training and scoring of the vision-language models |
| `search/` | the searches, the job drivers, and every script that writes a table |
| `encoders/` | SigLIP 2 and DINOv3 with the same head |
| `cnn/`, `transformer/` | the harness for the two file searches, and the files they started from |
| `baseline/` | the 2018 DenseNet on a current Keras |
| `extra/` | the other Galaxy Zoo campaigns, one split by sky position, the shared image loader |
| `cloud/` | scripts that start and stop the GPU machines |
| `results/` | records, predictions and [75 tables](results/README.md) |
| `weights/` | [trained weights](weights/README.md), in Git LFS |
| `tests/` | 41 test files |

The `.py` files at the top level are the 2017-18 code, unchanged. Most of it won't import with the packages pinned now;
`baseline/` is the version that runs. The two `*net_utils.py` files are adapted from other people's code, named in
[THIRD_PARTY.md](THIRD_PARTY.md).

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
