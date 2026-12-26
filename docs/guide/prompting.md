# Prompting without training

A vision-language model can be asked for the vote shares directly. I tried that in three ways that train nothing, and in
a fourth that puts an optimised prompt on a model with 20 minutes of training. Without training no model beat the
training average, the score of giving every galaxy the average shares.

## The plain prompt

The plain prompt says that the picture shows a galaxy, that volunteers answered ten questions about it, and that the
model should estimate the percentages. It asks for exactly ten lines in this form:

```text
smooth-or-featured: smooth=N featured-or-disk=N artifact=N
disk-edge-on: yes=N no=N
...
```

A parser reads the numbers. What it can't read is filled in as 1/k for a question with k answers.

For most of the small models this format was already too much. LFM2.5-VL 450M, Qwen3.5 0.8B and SmolVLM 256M gave no
readable number for any test galaxy, so all three have the score of the fill-in value, 0.3575. For three more, between
87% and 96% of the values were missing. Qwen3.5 4B and 9B kept to the format nearly every time and still have the
highest errors, 0.4038 and 0.3829.

## The optimised prompt

Next I let an optimiser rewrite the instructions, GEPA from the DSPy library. It tries a prompt on a few training
galaxies, shows the replies and their errors to another language model, and gets back a changed prompt. It had 50
galaxies to learn from, 50 to choose on and 600 scored replies per model.

The prompts it wrote are long. They repeat the format, say how volunteers usually vote, and warn against habits of the
model in question. All nine models of the first comparison improved. LFM2.5-VL 450M, LFM2.5-VL 1.6B and Qwen3.5 0.8B got
there by giving one and the same answer for every galaxy in the test split. Three more models are marked as collapsed in
the table below. Their answers vary a little, but score about the same as their own average.

## The searched prompt program

The third way changes more than the wording. A candidate is a small program that may ask one question at a time, follow
the question tree, show labelled examples, ask several times and average, or read the probabilities of the answer
letters instead of written numbers. It may not train the model or fit numbers of its own.

A proposer model wrote these programs. Each vision-language model got 20 candidates, and the one with the lowest error
on 300 validation galaxies won. Many programs were too slow or broke: 131 of the 180 for the first nine models could be
scored.

On the full test split the winner beats the optimised prompt for seven of the nine models. It is worse for Qwen3.5 4B.
For Qwen3.5 2B the winner is the program the search was given, which is the optimised prompt itself. The 0.0001 between
the two in the table is the spread between two passes. I planned this step after seeing the test scores of the first
two.

## The optimised prompt on a short adapter

Here the model gets 20 minutes of training to write the percentages, and the prompt is optimised again on top of that.
The training changes a small set of added weights, an [adapter](fine-tuning.md#adapter-and-head). For LFM3-VL-2B the
optimiser kept the plain prompt. Qwen3.5 9B ran out of GPU memory in its only training run of this kind and has no
score.

## Results

Test error (RMSE) on the full test split; lower is better. The training average scores 0.2771 and the 2018 network
0.1980. A "c" marks a [collapsed](score.md#collapsed-models) model, one that scores within 0.002 of its own average
answer. LFM3-VL-2B ran with the repetition penalty it ships with; [its page](one-model.md#the-repetition-penalty) has
the scores without.

| model | plain | optimised | searched program | optimised, on adapter |
|---|---:|---:|---:|---:|
| SmolVLM 256M | 0.3575&nbsp;c | 0.3413 | 0.3165&nbsp;c | 0.3064 |
| LFM2.5-VL 450M | 0.3575&nbsp;c | 0.3109&nbsp;c | 0.2894 | 0.2749 |
| Qwen3.5 0.8B | 0.3575&nbsp;c | 0.2934&nbsp;c | 0.2831&nbsp;c | 0.2730 |
| LFM2.5-VL 1.6B | 0.3477 | 0.2996&nbsp;c | 0.2928&nbsp;c | 0.2699 |
| LFM3-VL-2B | 0.3369 | 0.3168&nbsp;c | 0.2876 | 0.2498 |
| SmolVLM2 2.2B | 0.3667 | 0.3086&nbsp;c | 0.2996&nbsp;c | 0.3186&nbsp;c |
| Qwen3.5 2B | 0.3596 | 0.2912 | 0.2913 | 0.2612 |
| Qwen3.5 4B | 0.4038 | 0.2999 | 0.3027 | 0.2638 |
| Gemma 4 E2B | 0.3227 | 0.3092&nbsp;c | 0.2888 | 0.2988 |
| Qwen3.5 9B | 0.3829 | 0.2877 | 0.2852 | |

The lowest value without training, 0.2831, belongs to a collapsed model. Among the models that did not collapse, Qwen3.5
9B with the searched program is lowest at 0.2852.

With 20 minutes of training, five of the first eight models get below the training average, and so does LFM3-VL-2B. None
of them reaches the 2018 network.

## Signal and scale


A score above the training average does not mean that a model sees nothing. The searched program of Qwen3.5 4B scores
0.3027, worse than its optimised prompt. Its answers follow the votes more closely than those of any other untrained
model, with a mean correlation of 0.33. Its numbers are on the wrong scale.

One straight line per answer, fitted on the 2,000 validation galaxies, brings that program to 0.2516. The same
correction takes five of the nine searched programs below the training average. It uses 2,000 labelled galaxies, so I
don't count it as prompting without training, and I tried it after the test scores were known.

## Limits

These are ten small models, one prompt optimiser and one search per model. A larger model or another way of asking may
do better, and the runs here say nothing about that.

Next: [fine-tuning](fine-tuning.md), where the same models get two hours of training.
