# The score

Every model on this site is judged by one number, the root mean square error (RMSE) between predicted and real vote
shares. Lower is better. This page says how it is computed, what counts as a good or a useless value, and how low it
could go.

## The formula

$$
\mathrm{RMSE} = \sqrt{\frac{1}{N} \sum_{(g,a)\ \text{asked}} \left(\hat{y}_{g,a} - y_{g,a}\right)^2}
$$

Here $y_{g,a}$ is the share of volunteers who gave answer $a$ for galaxy $g$, and $\hat{y}_{g,a}$ is the prediction. I
call one pair of galaxy and answer a cell. A cell counts when its question got at least one vote for that galaxy. The
full test split has 18,797 galaxies and $N$ = 457,013 such cells.

Every cell has the same weight, so a question with six answers counts three times as much as one with two, and an answer
from a single volunteer counts as much as one from forty.

Predictions outside 0 to 1 are moved to the nearest end. If a model writes text that can't be read as a number, the
missing value becomes 1/k for a question with k answers. The scorer is
[`vlm/score.py`](https://github.com/nilesh-patil/deepGalaxy/blob/master/vlm/score.py). No search could change it.

## The training average

The simplest prediction ignores the picture and gives every galaxy the average share of each answer over the training
galaxies. It scores 0.2771. I use it as the zero line: a model above it has not beaten a table of 30 constants.

The network I trained in 2018 gets 0.1980 on the same galaxies, after the retraining described under [the
models](models.md#the-2018-network). The lowest error of a single model is 0.1719. It belongs to a searched
convolutional network (CNN) [trained with more data](searches.md#more-data), and I planned that run after seeing test
scores.

## Collapsed models

Some models give nearly the same answer for every galaxy. To find them I replace each prediction by the model's own
average for that answer and score again. If the two scores are within 0.002 of each other, I call the model collapsed.
Its answers say next to nothing about the single galaxy.

Collapse does not always show as a high error. The [searched prompt program](prompting.md#the-searched-prompt-program)
for Qwen3.5 0.8B, a later step too, gets 0.2831. That is the lowest of the untrained models, and its own average answer
gets 0.2841. Other models are worse than their own average by more than 0.002. Their answers vary from galaxy to galaxy,
but in a way that adds error. Six of the first nine vision-language models did this with the plain prompt.

In `approaches.csv` the mark is judged on the 2,000 galaxies of the test subset.

Example: [what a collapsed model looks like](../gallery/plot_07_collapsed.rst)

## Error by number of votes

:::{image} ../figures/votes-light.svg
:alt: Answers with one vote behind them are 11.5 percent of the scored answers and 48.1 percent of the searched CNN's squared error. With ten or more votes the CNN is at 0.080, near the counting-noise floor of 0.065.
:class: only-light
:::
:::{image} ../figures/votes-dark.svg
:alt: Answers with one vote behind them are 11.5 percent of the scored answers and 48.1 percent of the searched CNN's squared error. With ten or more votes the CNN is at 0.080, near the counting-noise floor of 0.065.
:class: only-dark
:::

The bars on the left compare how many cells have one vote, two to nine, or ten and more with how much of the squared
error they cause. On the right is the error in each group. The upright bar is the noise floor explained below. "Searched
CNN" is the network with the lowest validation error. It comes from a [repeat of the CNN
search](searches.md#repeating-the-searches), which I planned after seeing test scores.

Cells with a single vote are 11.5% of what is scored and 48.1% of this network's squared error. Their target is always 0
or 1. The network has an error of 0.352 there and the training average 0.373, so there is little to gain. With ten votes
or more the same network is at 0.080, the 2018 network at 0.138 and the training average at 0.270.

Example: [error by the number of votes](../gallery/plot_01_votes.rst)

## The noise floor

If 30% of all possible volunteers would see a bar and ten of them are asked, the share that comes out is often 0.2 or
0.4. No model can predict that scatter. For independent votes its size is known, and averaged over the test split it
gives a lowest possible error, whatever the model.

| cells | share of all cells | floor |
|---|---:|---:|
| 2 to 9 votes | 33.6% | 0.182 |
| 10 votes or more | 54.9% | 0.065 |
| all | 100% | between 0.116 and 0.166 |

The scatter of a single vote can't be estimated from that vote, which is why the last row is a range. The lower value
takes the single-vote cells as free of error. The upper one gives them the lowest error I reached there, with an average
of three models. The best models, at 0.172, are not far from the upper value.

The floor assumes that volunteers vote independently. If they don't, the true floor is higher.

A second way to see it is to divide each squared error by the scatter expected for that number of votes. A model limited
by counting noise alone would get about 1. On cells with ten votes or more the 2018 network gets 3.56, the image encoder
SigLIP 2 gets 1.63 and the searched CNN 1.32.

I worked out the floor and the split by votes after seeing the test scores. The definitions are in [the
analyses](../reference/analyses.md).

## The top answer

An easier number to picture is how often a model names the answer that most volunteers chose. I count only galaxies
where the question had at least ten votes and take the plain mean over the ten questions.

| model | RMSE | top answer right |
|---|---:|---:|
| the training average | 0.2771 | 58.7% |
| 2018 network | 0.1980 | 81.8% |
| searched transformer, first 2-hour run | 0.2176 | 85.6% |
| SigLIP 2 with a head | 0.1758 | 88.8% |
| searched CNN, repeated search | 0.1721 | 90.4% |

The transformer in the third row has a worse RMSE than the 2018 network and still names the top answer more often. It
had trained for too long and gave shares that were too extreme. RMSE punishes that and the top answer does not notice. I
chose models by RMSE throughout.

Next: [the data](data.md) behind these numbers.
