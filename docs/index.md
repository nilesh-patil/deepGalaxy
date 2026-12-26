---
html_theme.sidebar_secondary.remove: true
---

<div class="gz-hero">
<div class="gz-hero-text">

# deepGalaxy

Galaxy Zoo volunteers answered up to ten questions about each picture of a galaxy. This project predicts how their votes
split, with a network from 2018, small vision-language models, image encoders and networks written by an automated search.

<nav aria-label="Start here">
<a href="getting-started/index.html">Getting started</a>
<a href="guide/index.html">User guide</a>
<a href="gallery/index.html">Examples</a>
</nav>
</div>
<div class="gz-mosaic" role="img" aria-label="Twelve galaxies from the test set">
  <img src="_static/galaxies/587741532773351488.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587742189376503932.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587741490891784240.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/588017979449082124.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587742061061603530.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587726015611732134.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587729970178097500.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587727943493943488.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587742571609522378.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587734863756132515.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587742774021259334.jpg" alt="" width="176" height="176">
  <img src="_static/galaxies/587742062127808772.jpg" alt="" width="176" height="176">
</div>
</div>

## Results

<div class="gz-results">
<div>

:::{image} figures/approaches-light.svg
:alt: Dot plot of test error, one row per approach. No untrained model gets below 0.277, the error of always answering the average. Most trained heads, encoders and searched networks are below the 2018 network at 0.198.
:class: only-light
:::
:::{image} figures/approaches-dark.svg
:alt: Dot plot of test error, one row per approach. No untrained model gets below 0.277, the error of always answering the average. Most trained heads, encoders and searched networks are below the 2018 network at 0.198.
:class: only-dark
:::

Each mark is one model or one run on the same 18,797 test galaxies. The error is the root mean square difference between
the predicted and the real vote shares, so lower is better. Rings and diamonds mark runs I decided on after seeing test
scores. A cross marks a run that scored within 0.002 of its own average answer.

</div>
<dl class="gz-scores">
<div><dt>0.277</dt><dd>answering the training average for every galaxy</dd></div>
<div><dt>0.198</dt><dd>the 2018 network, trained again for 6.7 hours</dd></div>
<div><dt>0.176</dt><dd>SigLIP 2, an image encoder, after 2 hours of training</dd></div>
<div><dt>0.172</dt><dd>a searched CNN that also trained on three more surveys, a later run</dd></div>
</dl>
</div>

## Votes and predictions

Pick a galaxy. The grey bar is the share of volunteers who gave an answer, the dots are what three models predicted.

<div id="gz-viewer" data-files="_static/galaxies/">
<div class="gz-picks"></div>
<div class="gz-detail" aria-live="polite"></div>
</div>
<script src="_static/js/galaxies.js" defer></script>

<p class="gz-credit">Three galaxies per shape, drawn at random from the test set before looking at any prediction. Only questions that
at least half of the volunteers reached are shown. Images: Sloan Digital Sky Survey. Votes: Galaxy Zoo 2, in the
<a href="https://huggingface.co/datasets/mwalmsley/gz2">Galaxy Zoo Evo</a> version,
<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</p>

## Topics

:::::{grid} 1 2 3 3
:gutter: 3
:class-container: gz-cards

::::{grid-item-card}
:img-top: gallery/images/thumb/sphx_glr_plot_01_votes_thumb.png

**[The task and the score](guide/task.md)**

The question tree, the vote shares, and why an answer with a single vote behind it can't be predicted well.

:::{card-footer}
Example: [error by the number of votes](gallery/plot_01_votes.rst)
:::
::::

::::{grid-item-card}
:img-top: gallery/images/thumb/sphx_glr_plot_00_approaches_thumb.png

**[Prompting](guide/prompting.md)**

Asking a vision-language model for the shares with a plain prompt, an optimised prompt or a searched program. None of
the ten beat the training average this way.

:::{card-footer}
Example: [every approach against the 2018 network](gallery/plot_00_approaches.rst)
:::
::::

::::{grid-item-card}
:img-top: gallery/images/thumb/sphx_glr_plot_03_size_thumb.png

**[Fine-tuning](guide/fine-tuning.md)**

Two hours of training with a small adapter and a regression head, for models with 256 million to 9.7 billion
parameters.

:::{card-footer}
Example: [model size against test error](gallery/plot_03_size.rst)
:::
::::

::::{grid-item-card}
:img-top: gallery/images/thumb/sphx_glr_plot_04_readings_thumb.png

**[Searches](guide/searches.md)**

A language model writes training scripts. Each one is run for 20 minutes, and the best one is then trained for two
hours.

:::{card-footer}
Example: [validation error during the runs](gallery/plot_04_readings.rst)
:::
::::

::::{grid-item-card}
:img-top: figures/lfm3-light.svg

**[One model through every step](guide/one-model.md)**

LFM3-VL-2B from a plain prompt to a combined final, with the score after each step.

:::{card-footer}
Details: [settings and intervals](reference/experiments.md#lfm3-vl-2b)
:::
::::

::::{grid-item-card}
:img-top: gallery/images/thumb/sphx_glr_plot_02_paired_differences_thumb.png

**[Comparing runs](guide/comparing-runs.md)**

How far a second run lands from the first, and which differences between models are larger than that.

:::{card-footer}
Example: [paired differences](gallery/plot_02_paired_differences.rst)
:::
::::

:::::

## Running it

The tables and the predictions behind them are in the repository, so most of it can be looked at without a GPU:

```sh
git clone https://github.com/nilesh-patil/deepGalaxy.git && cd deepGalaxy
pixi run --manifest-path docs/pixi.toml python examples/plot_00_approaches.py
```

[Getting started](getting-started/index.md) goes on from there: rebuilding the tables, scoring one of the trained models,
training a recorded run again.

## Credits

The votes are the work of the Galaxy Zoo volunteers, who are named at [authors.galaxyzoo.org](http://authors.galaxyzoo.org).
The images are from the [Sloan Digital Sky Survey](https://www.sdss.org), and Mike Walmsley put both into the form used here,
[Galaxy Zoo Evo](https://huggingface.co/datasets/mwalmsley/gz2). Some later runs also use images of the DESI Legacy Surveys
and the Hubble Space Telescope. The code is under the MIT licence. The data, and what was computed from it, is under
CC BY-NC-SA 4.0. [Licence and citation](reference/licence.md) has the papers to cite.

```{toctree}
:hidden:
:maxdepth: 2

Getting started <getting-started/index>
User guide <guide/index>
Examples <gallery/index>
Reference <reference/index>
```
