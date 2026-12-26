# The questions and the vote shares

Galaxy Zoo showed volunteers a picture of a galaxy and asked them simple questions about its shape. This page has the
questions, the order they come in, and the 30 numbers a model has to predict for each galaxy.

## The question tree

There are ten questions with 30 possible answers in all. Nobody gets every question. A volunteer who says the galaxy is
smooth is asked how round it is. One who sees a disk, a flat plate of stars, is asked whether it is seen from the side.
If it is not, the next questions are about a bar (a straight band of stars across the middle), spiral arms and the
bulge, the bright round part in the centre.

:::{image} ../_static/diagrams/question-tree-light.svg
:alt: The question tree. Smooth or featured comes first. Smooth leads to how rounded, featured or disk leads to edge-on disk. Edge-on yes leads to bulge shape, no leads to bar and then spiral arms. With spiral arms come how tightly wound and how many arms, then the size of the bulge. All three branches end at anything odd. The answer artifact ends the questions.
:class: only-light
:::
:::{image} ../_static/diagrams/question-tree-dark.svg
:alt: The question tree. Smooth or featured comes first. Smooth leads to how rounded, featured or disk leads to edge-on disk. Edge-on yes leads to bulge shape, no leads to bar and then spiral arms. With spiral arms come how tightly wound and how many arms, then the size of the bulge. All three branches end at anything odd. The answer artifact ends the questions.
:class: only-dark
:::

Each box is a question with its possible answers below it. A blue label is the answer that leads down that line. Lines
without a label are followed whatever the answer was.

"Artifact" means that the picture shows a star or a fault in the image. That answer ends the questions. The full Galaxy
Zoo 2 tree has one more question after "anything odd?", about what the odd thing is. The dataset I use leaves it out.

## A vote share

The target for an answer is its vote share: the volunteers who picked it, divided by the volunteers who were asked that
question. The shares of one question add up to 1. They are the raw shares, without the weighting of volunteers or the
correction for distance that some published Galaxy Zoo catalogues apply.

A model sees the picture and has to give all 30 shares. It is not told how many people voted.

This makes the task a regression. For many galaxies the volunteers disagree, and the split is the thing to predict. A
faint disk where 55% see a bar should get 0.55, and a model that is sure of the bar and says 1 is wrong by 0.45.

## An example with made-up votes

These votes are invented to show the arithmetic and belong to no galaxy in the dataset. Forty volunteers look at one
picture:

| question | asked | votes | shares |
|---|---:|---|---|
| Smooth or featured? | 40 | smooth 10, featured 30, artifact 0 | 0.25, 0.75, 0 |
| How rounded? | 10 | round 4, in between 6, cigar 0 | 0.40, 0.60, 0 |
| Edge-on disk? | 30 | yes 3, no 27 | 0.10, 0.90 |
| Bulge shape? | 3 | round 2, boxy 0, no bulge 1 | 0.67, 0, 0.33 |
| Bar? | 27 | yes 9, no 18 | 0.33, 0.67 |
| Spiral arms? | 27 | yes 18, no 9 | 0.67, 0.33 |
| How tightly wound? | 18 | tight 9, medium 6, loose 3 | 0.50, 0.33, 0.17 |
| How many arms? | 18 | one 0, two 9, three 3, four 0, more 0, can't tell 6 | 0, 0.50, 0.17, 0, 0, 0.33 |
| How big is the bulge? | 27 | dominant 0, obvious 9, just noticeable 18, no bulge 0 | 0, 0.33, 0.67, 0 |
| Anything odd? | 40 | yes 4, no 36 | 0.10, 0.90 |

The 10 people who said "smooth" are the 10 who were asked how round it is, and the 3 who saw an edge-on disk are the
only ones asked about the shape of its bulge. If those 3 had said "no" as well, the bulge-shape question would have no
votes and no shares. Such a question is left out of the training loss and out of the score for that galaxy.

## Questions with few votes

The further down the tree a question sits, the fewer people reach it. This is how it looks in the test split, the 18,797
galaxies kept for scoring:

| question | galaxies with at least one vote | of those, with a single vote |
|---|---:|---:|
| Smooth or featured? | 18,797 | 0.0% |
| How rounded? | 18,323 | 2.2% |
| Edge-on disk? | 18,569 | 4.0% |
| Bulge shape? | 9,091 | 40.8% |
| Bar? | 17,994 | 7.8% |
| Spiral arms? | 17,996 | 7.8% |
| How tightly wound? | 11,078 | 27.7% |
| How many arms? | 11,075 | 27.7% |
| How big is the bulge? | 17,996 | 7.8% |
| Anything odd? | 18,797 | 0.0% |

By the tree, the bar and the spiral arms should have the same count. The difference of two galaxies is in the dataset
itself.

With a single vote the share can only be 0 or 1, whatever the galaxy looks like. A model can't know which way that one
person went, and these answers make up much of every model's error. The [next page](score.md) says how much.

## Names in the code

In the code and in the prediction files the questions have short names and a fixed order: `smooth-or-featured`,
`disk-edge-on`, `has-spiral-arms`, `bar`, `bulge-size`, `something-odd`, `how-rounded`, `bulge-shape`, `spiral-winding`
and `spiral-arm-count`. A prediction is a row of 30 numbers in that order. The list is `QUESTIONS` in
[`vlm/data.py`](https://github.com/nilesh-patil/deepGalaxy/blob/master/vlm/data.py), and the tree is in
[`search/question_tree.py`](https://github.com/nilesh-patil/deepGalaxy/blob/master/search/question_tree.py).

Example: [one galaxy, the votes and two models](../gallery/plot_08_one_galaxy.rst)

Next: [the score](score.md), or [the data](data.md) if you want to know where the galaxies come from.
