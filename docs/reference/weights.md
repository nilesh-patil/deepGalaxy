# Weights

You don't need the trained weights to read or rebuild any table. They are for scoring the trained models again without
training them, and [Score a trained model](../getting-started/score-a-model.md) shows how.

They are in the [`weights/`](https://github.com/nilesh-patil/deepGalaxy/tree/master/weights) folder of the repository,
in Git LFS: 34 large files, 2.8 GB together. A clone has small pointer files in their place. Please pull only the model
you need, since the downloads count against a small monthly limit.

| kept | what |
|---|---|
| the 2018 network, retrained | the lowest validation reading and the last weights |
| SigLIP 2 | the 2-hour final, and the run with the encoder frozen |
| the first nine vision-language models | adapter and head of the 2-hour final; the adapter of the text route; for Qwen3.5 0.8B also the second start |
| LFM2.5-VL 450M | an adapter from a trial run of the text-route steps |

`weights/qwen35-08b/f/` is the start that collapsed. The one that learned is `f_second_start/`.

The base models are not in the repository. They are downloaded from their publishers when a run starts.

## Not kept

The fine-tuned DINOv3 weights are left out because the DINOv3 License limits who may have them. The weights of the
searched CNNs and transformers were not kept, nor were those of the search rounds in between, LFM3-VL-2B or the decision
model. Their files, configs and records are under `results/`, with the predictions of the finals and of some search
runs, and [a rerun](commands.md#training-a-recorded-run-again) trains its own weights.

## Files, checksums and terms

[`weights/README.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/weights/README.md) has the layout of the
folder, the files of each run, the checksums and the licence of every base model. The weights come under
[the data's terms](licence.md#the-weights) and those of their base models.
