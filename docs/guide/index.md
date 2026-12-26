# User guide

The guide explains the project from top to bottom: what the models have to predict, how they are scored, what I tried
and what came out. The pages build on each other, but each one can be read alone.

```{toctree}
:hidden:
:numbered:

task
score
data
models
prompting
fine-tuning
searches
one-model
comparing-runs
```

1. [The questions and the vote shares](task.md): ten questions about a galaxy and the 30 numbers a model has to give.
   * [The question tree](task.md#the-question-tree)
   * [A vote share](task.md#a-vote-share)
   * [An example with made-up votes](task.md#an-example-with-made-up-votes)
   * [Questions with few votes](task.md#questions-with-few-votes)
2. [The score](score.md): the error every model is judged by, and how low it could go.
   * [The training average](score.md#the-training-average)
   * [Collapsed models](score.md#collapsed-models)
   * [Error by number of votes](score.md#error-by-number-of-votes)
   * [The noise floor](score.md#the-noise-floor)
   * [The top answer](score.md#the-top-answer)
3. [The data](data.md): the galaxies, how they are divided, and how test galaxies stay out of the training.
   * [Training, validation and test](data.md#training-validation-and-test)
   * [Three more campaigns](data.md#three-more-campaigns)
   * [Matching by sky position](data.md#matching-by-sky-position)
   * [The leakage check](data.md#the-leakage-check)
4. [The models](models.md): the 2018 network, ten vision-language models, two image encoders and the searched networks.
   * [The table](models.md#the-table)
   * [The 2018 network](models.md#the-2018-network)
5. [Prompting without training](prompting.md): asking a vision-language model for the shares, with three kinds of prompt.
   * [The plain prompt](prompting.md#the-plain-prompt)
   * [The optimised prompt](prompting.md#the-optimised-prompt)
   * [The searched prompt program](prompting.md#the-searched-prompt-program)
   * [Results](prompting.md#results)
6. [Fine-tuning](fine-tuning.md): two hours of training with a small output network, or through the model's own text.
   * [Adapter and head](fine-tuning.md#adapter-and-head)
   * [The text route](fine-tuning.md#the-text-route)
   * [Results after two hours](fine-tuning.md#results-after-two-hours)
   * [Size and error](fine-tuning.md#size-and-error)
7. [The file searches](searches.md): a language model writes whole training files, and the best one is kept.
   * [A round of the search](searches.md#a-round-of-the-search)
   * [Keeping the best reading](searches.md#keeping-the-best-reading)
   * [More data](searches.md#more-data)
   * [Repeating the searches](searches.md#repeating-the-searches)
8. [One model through every step](one-model.md): LFM3-VL-2B from a plain prompt to a combined final.
   * [The steps](one-model.md#the-steps)
   * [The repetition penalty](one-model.md#the-repetition-penalty)
   * [The combined final](one-model.md#the-combined-final)
9. [Comparing runs](comparing-runs.md): how much a small difference between two scores means.
   * [The paired bootstrap](comparing-runs.md#the-paired-bootstrap)
   * [Seeds](comparing-runs.md#seeds)
   * [Runs planned after seeing test scores](comparing-runs.md#runs-planned-after-seeing-test-scores)
   * [What the comparison does not show](comparing-runs.md#what-the-comparison-does-not-show)

Exact names, tables and commands are in the [reference](../reference/index.md). To run something, start with [Getting
started](../getting-started/index.md).
