# Tables

The result tables are CSV files in
[`results/tables/`](https://github.com/nilesh-patil/deepGalaxy/tree/master/results/tables), 75 of them. This page lists
them by the command that writes them, then describes the files with the predictions. Every table can be
[rebuilt](../getting-started/rebuild.md) from the predictions, the records of the runs and the Galaxy Zoo labels.

The text below is taken from
[`results/README.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/results/README.md), which also has the list
of protocols with their checksums. Stage letters and job names are in the [glossary](glossary.md).

## The list

```{include} ../../results/README.md
:start-after: "## Tables\n"
:end-before: "## Protocols"
:relative-docs: ../docs/
```

## The prediction files

```{include} ../../results/README.md
:start-after: "## Predictions\n"
:end-before: "## Tables"
```

See also [the analyses](analyses.md) for what the less obvious tables contain, and [cost](cost.md) for the GPU-hours.
