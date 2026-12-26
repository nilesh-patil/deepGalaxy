# The file searches

In the file searches a language model writes the training code. I call it the proposer model. It gets the task, the
rules and the results so far, and answers with complete Python files. I ran one search for convolutional and other
networks and one for plain transformers.

## A round of the search

:::{image} ../_static/diagrams/search-round-light.svg
:alt: A loop. The table of results goes to the proposer model, which writes up to four new training files. Each is checked and gets a short trial run with at most two repairs, then trains for 20 minutes on one GPU, then is scored on the first 300 validation galaxies. The score goes into the table. After 20 files the one with the lowest score is trained for 2 hours.
:class: only-light
:::
:::{image} ../_static/diagrams/search-round-dark.svg
:alt: A loop. The table of results goes to the proposer model, which writes up to four new training files. Each is checked and gets a short trial run with at most two repairs, then trains for 20 minutes on one GPU, then is scored on the first 300 validation galaxies. The score goes into the table. After 20 files the one with the lowest score is trained for 2 hours.
:class: only-dark
:::

In each round the proposer model sees every earlier file with its score and writes up to four new ones. Each is checked,
gets a short trial run and may be repaired twice. Then it trains for 20 minutes on one GPU and is scored on the first
300 validation galaxies. After 20 files the one with the lowest error is trained for two hours.

A file may choose the network, the loss, the image size, the random changes to the pictures and how it spends its time.
The clock starts before the file is even loaded, so slow set-up costs training time. Files of one round run at the same
time and don't see each other's results.

A program around the file enforces the rules. The file gets the training rows and nothing else. It may not reach for
validation or test galaxies, the scorer, or weights that were trained on Galaxy Zoo votes. The transformer search has
more rules: random starting weights, no layers made for images, at most one convolution to cut the picture into patches.

## The first winners

The CNN search began with two files I gave it, the plain network and the DenseNet from 2018. They scored 0.2290 and
0.2322 on the 300 validation galaxies after 20 minutes (RMSE, lower is better). The third file used a network pretrained
on ImageNet and got 0.1799. The winner, file 17, got 0.1745. It is a ConvNeXt-Tiny with 27.8 million parameters that
looks at the central half of the picture, averages its weights over the last part of the training, and changes the early
layers more slowly than the late ones.

The transformer search went from 0.1931 to 0.1810 on the same galaxies, also after 20 minutes. Its winner has 3.4
million parameters and resamples the picture before it cuts it up: one axis is the distance from the centre of the
galaxy, the other the angle around it. Turning the galaxy then only shifts the picture along the second axis.

## Two hours of training

:::{image} ../figures/readings-light.svg
:alt: Validation error every five minutes for the searched CNN and transformer. On Galaxy Zoo 2 alone both are best after 15 to 35 minutes and then get worse. With three more campaigns the best point comes later and is lower.
:class: only-light
:::
:::{image} ../figures/readings-dark.svg
:alt: Validation error every five minutes for the searched CNN and transformer. On Galaxy Zoo 2 alone both are best after 15 to 35 minutes and then get worse. With three more campaigns the best point comes later and is lower.
:class: only-dark
:::

Each line is one 2-hour run, scored every 5 minutes on the 2,000 validation galaxies, with two seeds per colour. The
dashed line is the length of a run in the search. A ring marks the lowest point of a line. It was picked on the same
galaxies that are shown, so it is a little too low. These are the later runs described [below](#more-data).

The winners were chosen for doing well after 20 minutes. When I trained them for two hours they got worse. On the 300
validation galaxies the CNN went from 0.1745 to 0.1910 and the transformer from 0.1810 to 0.2206. The training error
kept falling in the runs shown above, so I read this as networks that start to learn the training galaxies by heart.

Example: [validation error during the two-hour runs](../gallery/plot_04_readings.rst)

## Keeping the best reading

So I ran both again with a copy of the weights every 5 minutes. After the run each copy is scored on the 2,000
validation galaxies, and the one with the lowest error is kept. I call such a score a reading. The test split is scored
for the kept copy and the last one only.

| network | kept at minute | kept, test error | last, test error |
|---|---:|---:|---:|
| CNN | 70 | 0.1742 | 0.1853 |
| transformer | 15 | 0.1783 | 0.2170 |

I decided on these runs, and on everything below, after seeing the test scores of the first 2-hour runs.

## More data

To see whether more pictures delay the point where the error turns, I trained both networks on Galaxy Zoo 2 alone and
with [three more campaigns](data.md#three-more-campaigns), twice each. All of them read their pictures through the same
loader.

| network | Galaxy Zoo 2 | more data | difference | 95% interval |
|---|---:|---:|---:|---|
| CNN, seed 0 | 0.1744 | 0.1719 | -0.0025 | -0.0027 to -0.0022 |
| CNN, seed 1 | 0.1746 | 0.1719 | -0.0027 | -0.0029 to -0.0025 |
| transformer, seed 0 | 0.1783 | 0.1776 | -0.0007 | -0.0009 to -0.0004 |
| transformer, seed 1 | 0.1782 | 0.1766 | -0.0016 | -0.0018 to -0.0013 |

Test error (RMSE) of the kept copy, with the [interval](comparing-runs.md#the-paired-bootstrap) over the test galaxies.

More data helped a little in all four pairs. The best reading comes later, for the CNN after 90 to 95 minutes in place
of 30 to 35. The runs with more data also have one extra output part per campaign, so I can't say how much of the gain
comes from the pictures. And part of the new pictures show galaxies the network already had.

## Repeating the searches

A search has luck in it. Run again from the same starting files, the proposer model writes other files. I repeated both
searches once with the same instructions, and once more with instructions for the proposer model that had been optimised
beforehand. One thing differs: for the first 15 files of the first CNN search the proposer model could also read files,
which it could not in the repeats.

| network | first search | plain repeat | optimised instructions |
|---|---:|---:|---:|
| CNN | 0.1742 | 0.1721 | 0.1728 |
| transformer | 0.1783 | 0.1808 | 0.1828 |

Test error after a 2-hour run with the best reading kept.

Optimising the instructions didn't help. For the CNN no changed version did better than the original text, so the third
column is one more search with the same instructions. For the transformer the optimised version came out behind both
others. Its 2-hour run had to be trained twice. In the first attempt every reading had scored the final weights, so it
is marked as failed and has no test score.

The CNN searches ended at different sizes. The first and the third chose ConvNeXt-Tiny with 27.8 million parameters. The
second went to ConvNeXt-Large with 196 million, seven times as many, for 0.0021 less error than the first. Three
searches per network are too few to say how wide the spread is.

The rules that were fixed before each of these runs are in the reference under
[experiments](../reference/experiments.md), and the shared loader is under [data
details](../reference/data-details.md#the-shared-loader).

Next: [one model through every step](one-model.md).
