# The data

The galaxies come from Galaxy Zoo 2, the campaign that showed pictures from the Sloan Digital Sky Survey (SDSS). Some
later runs also train on pictures from three other Galaxy Zoo campaigns. This page says how they are divided and how I
kept test galaxies out of the training.

## Galaxy Zoo 2

I use the version that Mike Walmsley prepared for machine learning, `mwalmsley/gz2` on Hugging Face, which is part of
the Galaxy Zoo Evo datasets. The code pins one revision of it, so the galaxies and votes can't change under the scores.
Each of the 191,174 galaxies has a colour jpeg of 424 by 424 pixels and, for each of the ten questions, the votes and
the [vote shares](task.md#a-vote-share).

`pixi run --frozen fetch-data` downloads about 2.5 GB.

## Training, validation and test

The dataset comes with a training split and a test split. I took 2,000 galaxies out of the training split once, at
random, to choose between models. They are the validation pool.

:::{image} ../_static/diagrams/splits-light.svg
:alt: Two rows of bars. The upper row shows 170,377 training rows, 2,000 validation galaxies and 18,797 test galaxies to scale. The lower row enlarges the validation pool, with its first 300, next 300 and other 1,400 galaxies, and the test split with its subset of 2,000.
:class: only-light
:::
:::{image} ../_static/diagrams/splits-dark.svg
:alt: Two rows of bars. The upper row shows 170,377 training rows, 2,000 validation galaxies and 18,797 test galaxies to scale. The lower row enlarges the validation pool, with its first 300, next 300 and other 1,400 galaxies, and the test split with its subset of 2,000.
:class: only-dark
:::

The upper bar is the whole dataset, and the lower ones enlarge the validation pool and the test split.

* Training rows, 170,377. Everything is trained on these. The searches for a prompt program take their examples from
  2,000 of them.
* Validation pool, 2,000. Each search picks its winner on the first 300, so a score on those 300 is no independent check
  of the winner. The [text route](fine-tuning.md#the-text-route) picks its best moment of training on the next 300.
  Later runs that keep their best [reading](searches.md#keeping-the-best-reading) choose it on all 2,000.
* Test split, 18,797. Nothing is trained on it, and no search or run picks its winner on it. The scores on this site are
  from the full split unless a sentence says otherwise. Some later runs were planned after I had seen test scores, and
  [comparing runs](comparing-runs.md) says which.

The test split has a fixed subset of 2,000 galaxies too. Models that write text were too slow to run on the full split
at every stage, so every approach has a score on the subset, and the full split followed later for the prompt stages.
The two are not interchangeable. The first 2-hour run of SigLIP 2 has a test error of 0.1738 on the subset and 0.1758 on
the full split (lower is better).

## Three more campaigns

After seeing the test scores of the [searched networks](searches.md) I trained them again with more pictures, from the
published training splits of three other sets:

| campaign | pictures from | rows I train on |
|---|---|---:|
| Galaxy Zoo DESI | a ground-based survey | 315,233 |
| Galaxy Zoo Hubble | the Hubble Space Telescope | 74,141 |
| Galaxy Zoo CANDELS | the Hubble Space Telescope | 35,934 |

Together that is 425,308 extra rows, two and a half times the Galaxy Zoo 2 training rows. The questions differ between
campaigns, so a network trained on all of them gets one output part per campaign. Only the Galaxy Zoo 2 part is scored.
[The file searches](searches.md#more-data) has the results.

## Matching by sky position

The four sets cover some of the same sky, and nobody drew their splits together. A galaxy in my test split can sit in
the training split of another campaign under a different id. Two examples: four training rows of Galaxy Zoo Hubble are
galaxies of the Galaxy Zoo 2 test split, and 1,430 training rows of Galaxy Zoo DESI lie so close to a test or validation
galaxy that their picture may show it.

So I sorted all 735,134 rows of the four sets again, by position on the sky:

* Rows at nearly the same position count as one galaxy. For ground-based pictures that means at most 3 arcseconds apart,
  for two Hubble pictures at most 0.5.
* The Galaxy Zoo 2 splits stay as they are. If a row of another campaign is one of my test or validation galaxies, it is
  kept out of the training.
* I drop training rows within 60 arcseconds of a Galaxy Zoo 2 test or validation galaxy, because their pictures may show
  that galaxy.

The full rules, the counts per set and the pairs near each limit are in [the data
details](../reference/data-details.md).

## The leakage check

I counted again afterwards, from the sky positions, over the rows that the runs with more data had trained on. No
training row of the three campaigns lies within 60 arcseconds of a Galaxy Zoo 2 test or validation galaxy.

Of the 425,308 extra rows, 73,983 are within 3 arcseconds of a Galaxy Zoo 2 training galaxy, nearly all of them from
DESI. They are second pictures of galaxies the network already trains on. This is no leak, but the extra data holds less
that is new than its size suggests.

The runs also write down which pictures they open. In every training record that has such a list, the number of
validation and test galaxies is zero.

The new split sets aside validation and test rows of the other three campaigns as well. Nothing here has opened them, so
there is no score on those campaigns.

## Terms of use

The votes and pictures are under a Creative Commons licence that forbids commercial use (CC BY-NC-SA 4.0), and so is
what I computed from them. The [licence page](../reference/licence.md) has the details and the papers to cite.

Next: [the models](models.md) I compared.
