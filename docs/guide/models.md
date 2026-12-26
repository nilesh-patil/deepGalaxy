# The models

I compared four kinds of model: the convolutional network I trained in 2018, ten vision-language models, two image
encoders, and the winners of two searches that write their own networks. This page introduces them. How they were
trained and what they scored comes on the next pages.

## The table

"Trained" is the number of weights that change in the 2-hour run. It includes the small output network and any added
weights, which are not part of "parameters". "Images seen" counts pictures shown during that run, repeats included.

| model | parameters | trained | images seen |
|---|---:|---:|---:|
| **2018 network** | | | |
| DenseNet, 6.7 hours | 5.8M | all | 2,087,424 |
| **vision-language models** | | | |
| [SmolVLM 256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | 256M | 25.4M | 189,888 |
| [LFM2.5-VL 450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) | 449M | 32.5M | 456,624 |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), second start | 873M | 39.1M | 277,848 |
| [LFM2.5-VL 1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B) | 1,597M | 7.0M | 235,968 |
| [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B), first seed | 1,918M | 37.3M | 187,584 |
| [SmolVLM2 2.2B](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) | 2,247M | 83.3M | 77,072 |
| [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 2,274M | 5.3M | 90,080 |
| [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4,660M | 123.4M | 88,560 |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 5,123M | 25.0M | 140,608 |
| [Qwen3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 9,653M | 11.2M | 35,808 |
| **image encoders** | | | |
| DINOv3 ViT-B/16 | 85.7M | all | 798,912 |
| SigLIP 2 base | 92.9M | 57.3M | 1,117,312 |
| **searched networks** | | | |
| transformer | 3.4M | all | 53,659,904 |
| CNN, a ConvNeXt-Tiny | 27.8M | all | 5,733,888 |

Two hours on the same graphics card is 36 thousand pictures for the largest model and 54 million for the smallest. The
budget was set by the clock, so model size and amount of training go together in every comparison here.

## The 2018 network

The 2018 network is a DenseNet, a convolutional network in which each layer also gets the outputs of the layers before
it. It has 5.8 million parameters and starts from random weights. It sees the central part of the picture shrunk to 75
by 75 pixels, with the contrast evened out. I trained it again, on the data and splits used now, with a current version
of Keras.

Three things in the retraining need a word:

* The 2018 code had a penalty on the size of every layer's output. With it on, the network did not learn, so it is off.
* The network trained for 24,000 seconds, 6.7 hours. The other models had 2.
* Batch normalisation keeps running averages of what passes through the network and uses them when it predicts. Those
  averages lagged behind the weights. Computing them again from training images took the test error from 0.2031 to
  0.1980 (lower is better).

I use the lower number everywhere. It belongs to the weights with the lowest validation error, step 29,282 of 32,616.
The images in the table are those of the whole run. "The 2018 network" on this site means this retrained one. The
predictions from 2018 are not part of the comparison.

## Vision-language models

A vision-language model takes a picture and a text and writes a reply. It has two halves: an image encoder that turns
the picture into a list of vectors, and a language model that reads those vectors together with the prompt. I picked
small ones, from 256 million to 9.7 billion parameters, that can be trained on a single 24 GB card. The largest needed
its fixed weights stored in 4 bits for that.

They are the only models here that can be asked something without training. The next page is about [what they
answer](prompting.md). For the [trained runs](fine-tuning.md) most of their weights stay as they were published.

Nine of them went through the same steps together. LFM3-VL-2B came last, after I had seen all test scores of the others,
and has [its own page](one-model.md).

## Image encoders

SigLIP 2 and DINOv3 are image encoders without a language half. SigLIP 2 learned from pictures paired with text, DINOv3
from pictures alone. They show whether the language half adds anything on this task. I put the same small output network
on top and searched for training settings in the same way as for the vision-language models.

The search chose different treatments for the two. In SigLIP 2 only added weights are trained and the published ones
stay fixed. In DINOv3 every weight changes.

## Searched networks

In the last group I chose neither the network nor the training. Another language model wrote complete training files,
and a search kept what worked:

* The CNN search was free to use any network. It started from two networks of 2018 and settled on ConvNeXt, a modern
  convolutional network, with weights pretrained on ImageNet.
* The transformer search had to use a plain transformer from random weights. It could change how a galaxy is cut into a
  sequence and how the 30 shares are asked for.

[The file searches](searches.md) explains how that works and what the winners look like. Their parameter counts in the
table are those of the first winners.

## Frameworks

The vision-language models run on PyTorch. The encoders and the searched networks run on Keras with JAX, and the 2018
network was trained with Keras on PyTorch. A comparison between the groups is therefore a comparison between two sets of
training code as well. [`models.csv`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/tables/models.csv)
lists the framework of every model but LFM3-VL-2B, which runs on PyTorch too, and says how the parameters were counted.
[The weights page](../reference/weights.md) says which trained weights can be downloaded.

Next: [prompting](prompting.md), the cheapest thing to try.
