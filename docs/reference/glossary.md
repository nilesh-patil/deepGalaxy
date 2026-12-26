# Glossary

The names used in the tables, file names and commands: stages, sets of galaxies, words with a special meaning here, and
jobs.

## Stages

The letters are column values and parts of file names, so they were not renamed.

| stage | what was scored | step of [LFM3-VL-2B](experiments.md#lfm3-vl-2b) |
|---|---|---|
| `o` | the model as shipped, plain prompt | 1 |
| `d` | the same model with a prompt optimised by DSPy GEPA | 2 |
| `p` | a prompt program found by a search ("variant A"); no training | 3 |
| `b` | an optimised prompt on an adapter that had 20 minutes of training | 4 |
| `t` | the text route after a search of its own and 2 hours of training ("variant B"); scored from the probabilities of the answer letters, not from written numbers | 5 |
| `f20` | the best 20-minute run of the config search or of a file search | 6 |
| `f` | the winning config or file for 2 hours from the start; its first run | 7 |
| `f_second_start` | `f` started again, only for Qwen3.5 0.8B | |
| `f_bestval` | `f` again with a reading every 5 minutes | |
| `shared_f_bestval` | the same on the shared image loader, Galaxy Zoo 2 alone | |
| `shared_f_moredata_desi`, `shared_f_moredata_all` | the same with one or three more campaigns | |
| `linear_probe` | an image encoder left frozen under a trained head. The head is a small MLP, so the name is wrong but it is in every file | |
| `as_trained_*`, `recomputed_bn_*` | the 2018 network with its own batch-norm statistics, or with fresh ones; `_best` is the lowest validation reading, `_final` the end of the run | |

An ending tells which weights were scored. `_kept` is the reading with the lowest error on the 2,000 validation
galaxies. `_last` is where the clock ran out. `_seed1` is a second seed.

`p_superseded` appears once. The search for Gemma 4 E2B was reopened and found a better program, and the old winner kept
its row.

## Which galaxies

```text
Galaxy Zoo 2, 191,174 galaxies
├── official train split, 172,377
│   ├── training rows, 170,377
│   │   └── program pool, 2,000  examples for the program search
│   └── validation pool, 2,000
│       ├── first 300            every search picks its winner here
│       ├── next 300             the text route picks its reading here
│       └── other 1,400
└── full test split, 18,797
    └── test subset, 2,000       every approach is scored here

DESI, Hubble and CANDELS, 425,308 training rows, more-data runs only
```

The later runs choose their `_kept` weights on the whole validation pool. Three sets have 2,000 galaxies and are easy to
mix up. The program pool and the validation pool come out of the train split, and the test subset comes out of the test
split.

In the names of the prediction files, `val` is the first 300, `val_pool` is all 2,000, and `test_subset` and `test` are
as above. In the commands `--split val` is the whole pool, and `--n 300` takes the first 300 of it.

## Words

| word | meaning here |
|---|---|
| collapsed | the score is within 0.002 of what the same predictions get when each answer is replaced by its own average over all galaxies. Such a run says next to nothing about the single galaxy. In `approaches.csv` this is judged on the test subset |
| worse than its own constant | worse than that average answer by more than 0.002. This is so for six of the nine plain prompts and three later stages of the first nine models, and is not called collapsed |
| accepted | a search candidate that was the best of its generation and improved on every earlier one |
| final | the winner of a search, trained again from the start for 2 hours |
| reading | the validation score of a run at one moment of its training. The later runs copy the weights every 5 minutes and score each copy. For LFM3-VL-2B also one way of getting 30 numbers out of the same model |
| adapter | the LoRA weights trained on top of a vision-language model whose own weights stay fixed |
| head | the small network that turns the model's last hidden state, or an encoder's output, into the 30 shares |
| rung, ladder | in `ladder_*.csv`: six groups of approaches, from the 2018 network to fine-tuning. In `lfm3_*.csv`: the seven steps of one model. In `cnn/rungs` and `transformer/rungs`: the files a search was given to start from |
| `ladder-job`, `rerun-ladder` | task names from when the file search was the only ladder. `rerun-ladder` also reruns the image encoders |
| variant A, B, C | the program search (`p`), the text-route search (`t`), and the two file searches repeated, once as they were and once with an optimised proposer |
| `D1` to `D5`, `combined` | in `lfm3_*.csv`: `D1` the reply forced onto the number grid, `D2` the expected value, `D2n` the same divided by the sum per question, `D3` draft models, `D4` and `D5` the decision model as shipped and trained, `combined` the [combined final](experiments.md#the-combined-final) |
| proposer | the outside command that suggests the next candidate of a search |
| cell | one (galaxy, answer) pair. It is scored when the question got at least one vote |

## Jobs

| job | model |
|---|---|
| `baseline` | the 2018 DenseNet, 5.8M parameters |
| `cnn-search`, `cnn-search-repeat`, `cnn-search-dspy` | search over training files, free choice of network |
| `tf-search`, `tf-search-repeat`, `tf-search-dspy` | search over ways to pose the task to a plain transformer |
| `enc-siglip2`, `enc-dinov3` | SigLIP 2 base, DINOv3 ViT-B/16 |
| `smolvlm-256m`, `smolvlm2-22b` | SmolVLM 256M, SmolVLM2 2.2B |
| `lfm25-vl-450m`, `lfm25-vl-16b`, `lfm3-vl-2b` | LFM2.5-VL 450M and 1.6B, LFM3-VL-2B |
| `qwen35-08b`, `qwen35-2b`, `qwen35-4b`, `qwen35-9b` | Qwen3.5 0.8B, 2B, 4B, 9B |
| `gemma4-e2b` | Gemma 4 E2B |

`--model` and `--set model=` take another spelling, for example `smolvlm2-2.2b` for the job `smolvlm2-22b`. It is the
`model` column of `results/tables/models.csv`. LFM3-VL-2B is not in that table; its name is `lfm3-vl-2b` in both places.

## Names of one approach in different tables

| stage | `order` in `approaches.csv` | group in `ladder_*.csv` |
|---|---|---|
| `o` | 1 | `vlm_plain_prompt` |
| `d` | 2 | `vlm_optimised_prompt` |
| `p` | 3 | `vlm_prompt_program` |
| `b` | 4 | `fine_tuned`, `vlm_adapter_prompt` |
| `t` | 5 | `fine_tuned`, `vlm_text_search` |
| baseline stages | 6 | `network_2018` |
| stages of the file searches | 7 (transformer), 8 (CNN) | `agent_networks` |
| encoder stages | 9 | `fine_tuned`, `image_encoder_head` |
| `f20`, `f`, `f_second_start` of a vision-language model | 10 | `fine_tuned`, `vlm_head` |
| steps after training | 11 | not in the ladder |

The numbers are in the column `order`. The other columns are explained in [the
analyses](analyses.md#every-approach-in-one-table).
