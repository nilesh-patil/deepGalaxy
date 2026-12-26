# Install

You need Git and [pixi](https://pixi.sh), a package manager that also runs the project's commands. The packages are
fixed for Linux (x86-64) and for Macs with Apple silicon, but I have only used Linux. Everything that needs a graphics
card (GPU) is for Linux alone, and so are the searches.

## The code

```bash
git clone https://github.com/nilesh-patil/deepGalaxy.git
cd deepGalaxy
```

The clone takes 435 MB, most of it results. The 2.8 GB of trained weights stay behind; small text files
stand in their place. No table needs them, and [Score a trained model](score-a-model.md) shows how to fetch one set.

## Pixi and the packages

If you don't have pixi, this is its installer for Linux and macOS. Open a new terminal afterwards.

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Then, in the folder of the repository:

```bash
pixi install --frozen
```

This installs Python with numpy, pandas and a few more packages into `.pixi/` inside the repository, 495 MB on Linux.
`--frozen` means that you get exactly the versions written down in `pixi.lock`, which are those of the recorded runs.
Keep it in every command.

## Environments

The default environment reads tables, predictions and labels. The other environments are for training on a GPU, for
running searches, for the tests and for this website. Pixi installs each of them when a command first asks for it.
[Environments and commands](../reference/commands.md) has the list.

## A check

This command prints one line per group of approaches, with the model that did best on validation data in that group and
its test error. The error is the root mean square error, or RMSE, where lower is better:

```bash
pixi run --frozen python -c "
import pandas as pd
table = pd.read_csv('results/tables/ladder_summary.csv')
table.columns = table.columns.str.removeprefix('representative_')
table = table[['rung', 'kind', 'model', 'test_rmse']].round(4)
print(table.to_string(index=False))
"
```

```text
                rung               kind              model  test_rmse
        network_2018                all densenet-2018-port     0.1980
      agent_networks                all  open model search     0.1854
      agent_networks                all  open model search     0.1721
    vlm_plain_prompt                all        gemma-4-e2b     0.3227
vlm_optimised_prompt                all         qwen3.5-9b     0.2877
  vlm_prompt_program                all       qwen3.5-0.8b     0.2831
          fine_tuned image_encoder_head       siglip2-base     0.1758
          fine_tuned image_encoder_head        dinov3-base     0.1749
          fine_tuned           vlm_head     lfm2.5-vl-1.6b     0.1765
          fine_tuned vlm_adapter_prompt         qwen3.5-2b     0.2612
          fine_tuned    vlm_text_search         qwen3.5-2b     0.1908
          fine_tuned                all     lfm2.5-vl-1.6b     0.1765
          fine_tuned                all        dinov3-base     0.1749
```

The same rung and kind appear twice when some runs were validated on 300 galaxies and others on 2,000, since those two
sets can't be compared. [The six groups](../reference/analyses.md#the-six-groups) are explained in the reference.

Next: [a first look](first-look.md) at the tables and predictions.
