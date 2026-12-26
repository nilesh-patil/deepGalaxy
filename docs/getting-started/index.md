# Getting started

These five short pages show how to run the project yourself, from reading a table to training a model. The first three
need no graphics card (GPU). If you only want to read about the results, go to the [user guide](../guide/index.md).

```{toctree}
:hidden:

install
first-look
rebuild
score-a-model
train-again
```

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Install
:link: install
:link-type: doc

Download the code, the tables and the stored predictions to your machine.

:::{card-footer}
435 MB for the clone, 495 MB for the default environment. No GPU.
:::
::::

::::{grid-item-card} A first look
:link: first-look
:link-type: doc

Read a results table, plot it, and load the predictions of two models.

:::{card-footer}
278 MB for an environment with matplotlib. No GPU, no dataset.
:::
::::

::::{grid-item-card} Rebuild the tables
:link: rebuild
:link-type: doc

Compute 74 of the 75 tables again from the stored predictions.

:::{card-footer}
2.5 GB of labels and 40 to 60 minutes on 8 cores. No GPU.
:::
::::

::::{grid-item-card} Score a trained model
:link: score-a-model
:link-type: doc

Fetch one set of trained weights and run it on the test galaxies.

:::{card-footer}
Linux and an NVIDIA GPU, 2.5 GB for the dataset and 24 to 229 MB for the weights shown.
:::
::::

::::{grid-item-card} Train a run again
:link: train-again
:link-type: doc

Repeat a recorded run and see the old and the new score side by side.

:::{card-footer}
Linux and an NVIDIA GPU with 24 GB, the dataset and, for the example, about 2 hours.
:::
::::

:::::

Start with [the installation](install.md).
