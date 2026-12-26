# Fine-tuning

With two hours of training on one graphics card, every vision-language model beats the 2018 network, provided its answer
is read by a small output network and not from text. One of them needed a second start. An image encoder without a
language model does as well as the best of them.

## Adapter and head

The weights of a vision-language model stay as they were published. Training changes two small additions.

The first is a LoRA adapter: pairs of narrow matrices added to the layers of the model, which shift what the layers do
without touching the original weights. The second is a regression head. It takes the model's internal vector for the
last word of the prompt and turns it into 30 vote shares, with the shares of each question adding up to 1. For an [image
encoder](#image-encoders-with-a-head), which has no prompt, it takes the vector that sums up the picture. Both are
trained to reduce the squared error on the questions that were asked.

The model then writes nothing. This is one of three ways I used to get 30 numbers out of a language model:

:::{image} ../_static/diagrams/thirty-numbers-light.svg
:alt: Three rows. Written percentages: ten questions in one prompt, the model writes lines such as bar yes=30 no=70, a parser reads the numbers. Answer letters: a question with A, B, C as answers, the probability of A, B and C as the next token, the shares follow from those. Regression head: a fixed short prompt, the hidden state of the last token, a small network gives 30 shares.
:class: only-light
:::
:::{image} ../_static/diagrams/thirty-numbers-dark.svg
:alt: Three rows. Written percentages: ten questions in one prompt, the model writes lines such as bar yes=30 no=70, a parser reads the numbers. Answer letters: a question with A, B, C as answers, the probability of A, B and C as the next token, the shares follow from those. Regression head: a fixed short prompt, the hidden state of the last token, a small network gives 30 shares.
:class: only-dark
:::

The upper way is used for [prompts](prompting.md). The other two are the routes compared on this page.

## The search for settings

Learning rate, image size, adapter size and the like were searched for each model separately. A search tried 20 settings
for 20 minutes each and scored them on 300 validation galaxies. The best one was trained again from the start for two
hours, the "2-hour final".

These searches were free to choose between the head and written percentages. The first setting of each was written text.
After that the language model that proposed them went over to the head. For the first nine models (all in the table
below except LFM3-VL-2B) the text got one try per model, and a second one for Gemma 4 E2B. That second try failed, and
so did the only one of Qwen3.5 9B. So I gave the text a search of its own.

## The text route

In the text route the model keeps its language output. A program asks the questions, usually several times per galaxy,
and the answers are single letters or digits. The adapter is trained on such questions and answers.

The score is not taken from written text. For each question the program reads the probabilities the model gives to the
possible letters and computes the shares from them. In the simplest case a probability of 0.3 for the letter B stands
for a share of 30%.

The search was again 20 candidates of 20 minutes, this time of a program together with training settings. The winner
trained for two hours. Its best moment was chosen on validation galaxies, and the prompt was then optimised once more
and kept unless the error rose. I planned the text route after seeing the test scores of the heads.

Example: [a search, round by round](../gallery/plot_05_search.rst)

## Results after two hours

Test error (RMSE) on the full test split; lower is better. The 2018 network has 0.1980.

| model | regression head | text route |
|---|---:|---:|
| SmolVLM 256M | 0.1767 | 0.2038 |
| LFM2.5-VL 450M | 0.1791 | 0.2067 |
| Qwen3.5 0.8B | 0.1780 (second start) | 0.2048 |
| LFM2.5-VL 1.6B | 0.1765 | 0.2049 |
| LFM3-VL-2B | 0.1795 | 0.2201 |
| SmolVLM2 2.2B | 0.1791 | 0.2768 (collapsed) |
| Qwen3.5 2B | 0.1790 | 0.1908 |
| Qwen3.5 4B | 0.1796 | 0.2071 |
| Gemma 4 E2B | 0.1940 | 0.2273 |
| Qwen3.5 9B | 0.1844 | 0.2010 |
| SigLIP 2, image encoder | 0.1758 | |
| DINOv3, image encoder | 0.1936, second run 0.1749 | |

The head beats the text route for every model. Through the text route only Qwen3.5 2B gets past the 2018 network. For
the first nine models without the collapsed one, the gap between the two routes is 0.012 to 0.033, and for LFM3-VL-2B
0.041.

## Image encoders with a head

SigLIP 2 and DINOv3 got the same head and the same kind of search. SigLIP 2 has the lowest error of the first
comparison, 0.1758. By that I mean the runs [planned before](comparing-runs.md#runs-planned-after-seeing-test-scores) I
had looked at test scores. The next two, LFM2.5-VL 1.6B and SmolVLM 256M, are within 0.001 of it, too close to [call an
order](comparing-runs.md#seeds).

The two runs of DINOv3 used the same settings and ended 0.019 apart. The second one also kept its best reading from the
validation galaxies, but the best reading was the last one, so that explains nothing. All of the gap is run-to-run
difference, and I decided on the second run after seeing the first score.

Each encoder was also tried with its own weights frozen and only the head trained, for 20 minutes. On the test subset of
2,000 galaxies that gives 0.1998 for DINOv3 and 0.2057 for SigLIP 2, both behind the 2018 network at 0.1965.

## Size and error

:::{image} ../figures/size-light.svg
:alt: Scatter of parameters against test error for 14 models. Error does not fall with size. A 256M and a 1.6B model score 0.177 and 0.176, a 9B model 0.184.
:class: only-light
:::
:::{image} ../figures/size-dark.svg
:alt: Scatter of parameters against test error for 14 models. Error does not fall with size. A 256M and a 1.6B model score 0.177 and 0.176, a 9B model 0.184.
:class: only-dark
:::

Each filled dot is a model after two hours, further right for more parameters and lower for less error. An open circle
is a second run of the same settings with the best reading kept. The cross in the corner is the start that collapsed.
The vertical axis starts at 0.168, so small differences look large.

The error does not fall with size. SmolVLM with 256 million parameters gets 0.1767 and Qwen3.5 with 9.7 billion 0.1844.
But all of them had the same two hours, and a large model is slower. In that time Qwen3.5 9B saw 35,808 pictures and
LFM2.5-VL 450M saw 456,624. The chart can't tell how much of the difference is the model and how much the amount of
training.

Example: [model size against test error](../gallery/plot_03_size.rst)

## The start that collapsed

Qwen3.5 0.8B was trained twice for two hours with the same settings and the same seed. The first run ended at 0.2771,
the score of the training average, and had learned nothing about single galaxies. The second reached 0.1780. The logs
don't show why. Both runs are in the tables, and I quote the second and say so.

## Averaging several runs

The mean of the predictions of LFM2.5-VL 1.6B, SmolVLM 256M and SigLIP 2 scores 0.1743, lower than each of them alone.
They are the three with the lowest validation error among the first 2-hour runs, and I tried this after seeing the test
scores. Other steps of this kind are in [the reference](../reference/experiments.md#steps-after-training).

Example: [averaging the predictions of several models](../gallery/plot_09_averaging.rst)

Next: [the file searches](searches.md), where a language model writes the whole training file.
