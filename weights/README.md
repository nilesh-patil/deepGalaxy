# Trained weights

You don't need these to read or rebuild any table. They are for scoring the trained models again without training them.

The large files are in Git LFS, 34 of them and 2.8 GB together. A clone has small pointer files in their place
(`.lfsconfig` leaves `weights/` out, which is why the lines below need the empty `--exclude`). Please pull only the model
you need, the downloads count against a small monthly limit:

```
git lfs pull --include "weights/qwen35-08b/**" --exclude ""     # one model
git lfs pull --include "weights/**" --exclude ""                # everything
cd weights && shasum -a 256 -c SHA256SUMS                       # fails on files that are still pointers
```

## What is here

| folder | run | files | base model and its licence |
|---|---|---|---|
| `baseline/` | the 2018 network, retrained | `best.weights.h5` (lowest validation reading), `last.weights.h5` | none, trained from random weights |
| `enc-siglip2/f/`, `enc-siglip2/linear_probe/` | the 2-hour final, and the run with the encoder frozen | `config.yaml`, `adapter/trained.npz`, `adapter/trained.json` | SigLIP 2 base, Apache-2.0 |
| `<model>/f/` | a vision-language model with the regression head, 2-hour final | `config.yaml`, `adapter/` (LoRA, as PEFT writes it), `head.pt` | below |
| `qwen35-08b/f_second_start/` | the second start of that final, the one that learned | the same | Qwen3.5 0.8B, Apache-2.0 |
| `<model>/t/` | the text route after its 2-hour run | `config.yaml`, `adapter/`, `adapter_sha256.json` | below |
| `lfm25-vl-450m/t_rehearsal/` | a rehearsal of the text route | `adapter/`, `adapter_sha256.json` | LFM2.5-VL 450M |

`<model>` is one of `qwen35-08b`, `qwen35-2b`, `qwen35-4b`, `qwen35-9b`, `smolvlm-256m`, `smolvlm2-22b`, `gemma4-e2b`
(all Apache-2.0), `lfm25-vl-450m` and `lfm25-vl-16b` (LFM Open License v1.0). The licence names are the ones the cards
carry. Base models are not here; they are downloaded from their publishers when a run starts.

`qwen35-08b/f/` is the start that collapsed. Use `f_second_start/` if you want that model to work.

## Scoring them

```
pixi run -e vlm evaluate --model qwen3.5-0.8b --run weights/qwen35-08b/f_second_start --split test --out runs/w/q08b
pixi run -e jax encoder-evaluate --model siglip2-base --run weights/enc-siglip2/f --split test --out runs/w/siglip2
pixi run -e vlm baseline-rescore --weights weights/baseline/best.weights.h5 --recalibrate 30 --splits test --out runs/w/baseline
```

`--recalibrate 30` gives the 2018 network fresh batch-norm statistics, which is the number the README quotes. The scores
to expect are in `results/tables/stages.csv`. I put these three lines together from the scripts' arguments and have not
run them against this folder.

The `t` adapters are different. Their recorded score came from a searched program asking the questions
(`results/jobs/<job>/text_search/`), and `evaluate` would ask with the plain prompt instead. `pixi run -e vlm rerun
<job> t` goes through the recorded steps. `baseline/` and `t_rehearsal/` have no `config.yaml`.

## What is not here

The fine-tuned DINOv3 weights are left out because the DINOv3 License limits who may have them. The weights of the
searched CNNs and transformers were not kept, nor were those of the search rounds in between, LFM3-VL-2B or the decision
model. Their files, configs, records and predictions are under `results/`,
and a rerun trains its own weights.

## Terms

Everything here was trained on Galaxy Zoo data under CC BY-NC-SA 4.0 ([DATA_LICENCE.md](../DATA_LICENCE.md)). As far as
the weights derive from that data they come under the same terms: attribution, non-commercial, share-alike. An adapter
or a fine-tuned encoder also derives from its base model and comes under that model's licence too. Copies of both
licences are in [licences/](licences):

| base model | publisher | licence |
|---|---|---|
| Qwen3.5 0.8B, 2B, 4B, 9B | Alibaba Cloud (Copyright 2026) | [Apache-2.0](licences/apache-2.0.txt) |
| Gemma 4 E2B | Google | [Apache-2.0](licences/apache-2.0.txt) |
| SigLIP 2 base | Google, in the Keras version | [Apache-2.0](licences/apache-2.0.txt) |
| SmolVLM 256M, SmolVLM2 2.2B | Hugging Face | [Apache-2.0](licences/apache-2.0.txt) |
| LFM2.5-VL 450M, 1.6B | Liquid AI | [LFM Open License v1.0](licences/lfm-open-license-1.0.txt) |

What I changed: I trained LoRA adapters and a small regression head on these models with Galaxy Zoo 2 votes. The text
route (`t`) has an adapter and no head, `enc-siglip2/linear_probe/` a head and no adapter. The files here are those
adapters and heads. The publishers' own weights are not among them.
