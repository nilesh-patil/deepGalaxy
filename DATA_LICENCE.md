# Data licence note

[Back to the README](README.md)

This note covers the data the code reads and what in this repository is derived from it. The code itself is under the
MIT licence (`LICENSE`).

## The sets

Four sets of the Galaxy Zoo Evo collection on Hugging Face, each pinned to one revision and to the sha256 of every
parquet file (`vlm/data.py`, `extra/sets.py`):

| set | dataset | images from | used for |
|---|---|---|---|
| Galaxy Zoo 2 | `mwalmsley/gz2` | Sloan Digital Sky Survey | everything: training, validation, test |
| Galaxy Zoo DESI | `mwalmsley/gz_desi` | DESI Legacy Imaging Surveys | extra training rows of the more-data runs |
| Galaxy Zoo Hubble | `mwalmsley/gz_hubble` | Hubble Space Telescope, ACS legacy surveys | extra training rows of the more-data runs |
| Galaxy Zoo CANDELS | `mwalmsley/gz_candels` | Hubble Space Telescope, CANDELS | extra training rows of the more-data runs |

Each dataset card, at the pinned revision, states the licence in these words:

> **License:** cc-by-nc-sa-4.0. We specifically require **all models trained on these datasets to be released
> as source code by publication**.

(The licence name links to https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en on the cards.)

## In this repository

* The images of 24 test galaxies are in `docs/_static/galaxies/`, for the website: the middle of each picture, made
  smaller. Their votes and the predictions of three models are in `galaxies.json` next to them, and `docs/galaxies.py`
  says how the 24 were drawn. The images come from the Sloan Digital Sky Survey through the Galaxy Zoo 2 set and stay
  under CC BY-NC-SA 4.0.
* No other image is in this repository, and no label file. `pixi run fetch-data` and `pixi run fetch-extra` download the
  sets from their publisher. The banner in `docs/figures/` is a drawing.
* Some votes of single Galaxy Zoo 2 galaxies are quoted in the records:
  * `results/tables/ladder_examples.csv` and `ladder_examples_questions.csv`, 162 test galaxies;
  * the examples inside saved prompt programs, 108 training galaxies (`program.json` under `results/jobs/`);
  * the call logs of the prompt optimiser, rounded to whole percent (`calls.jsonl` under `results/jobs/`);
  * some optimised prompts, which repeat votes of unnamed training galaxies as examples (`prompts/` and
    `prompt_search_*.json` under `results/jobs/`).
* These excerpts are under CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike), and so is everything here that
  was computed from the sets: the id lists of the splits (`vlm/splits/`, `extra/splits/`), the mean training vote
  fraction per answer (`vlm/splits/train_answer_means.txt`), the predictions, scores and tables under `results/`, and
  the charts in `docs/figures/`.
* The cards' request about models: every model file, config and training script of the runs reported here is in this
  repository as source code. The final and kept weights of the runs whose weights were kept are in `weights/`
  (`weights/README.md`); as far as they are derived from the sets they come under the same terms.
* Of the published test splits of Galaxy Zoo DESI, Hubble and CANDELS only the id and the sky coordinates of each row
  are read (to keep galaxies apart across sets); no image and no vote of those rows is read.

## Citation

The votes were given by the Galaxy Zoo volunteers, who are named at http://authors.galaxyzoo.org. The votes were
not altered here. The 24 images were cropped and made smaller; what else was made from the data is listed above.

The cards ask that, for each set used, the original Galaxy Zoo data release paper is cited, and the telescope
description paper cited therein. Galaxy Zoo asks for one of its first two papers as well. The cards also mention a paper
on the machine-learning-friendly versions that could not be cited yet at the pinned revision. It is out now.

* Galaxy Zoo: Lintott et al. 2008, MNRAS 389, 1179; data release: Lintott et al. 2011, MNRAS 410, 166
* Galaxy Zoo Evo, the datasets used here: Walmsley et al. 2025, "Galaxy Zoo Evo: 1 million human-annotated images of
  galaxies", arXiv:2512.23691
* Galaxy Zoo 2: Willett et al. 2013, "Galaxy Zoo 2: detailed morphological classifications for 304 122 galaxies from the
  Sloan Digital Sky Survey", MNRAS 435, 2835. doi:10.1093/mnras/stt1458
* Galaxy Zoo Hubble: Willett et al. 2017, "Galaxy Zoo: morphological classifications for 120 000 galaxies in HST legacy
  imaging", MNRAS 464, 4176. doi:10.1093/mnras/stw2568
* Galaxy Zoo CANDELS: Simmons et al. 2017, "Galaxy Zoo: quantitative visual morphological classifications for 48 000
  galaxies from CANDELS", MNRAS 464, 4420. doi:10.1093/mnras/stw2587
* Galaxy Zoo DESI (two papers): Walmsley et al. 2022, "Galaxy Zoo DECaLS: Detailed visual morphology measurements from
  volunteers and deep learning for 314 000 galaxies", MNRAS 509, 3966. doi:10.1093/mnras/stab2093; and Walmsley et al.
  2023, "Galaxy Zoo DESI: Detailed morphology measurements for 8.7M galaxies in the DESI Legacy Imaging Surveys", MNRAS
  526, 4768. doi:10.1093/mnras/stad2919
