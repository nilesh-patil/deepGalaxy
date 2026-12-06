"""The task text for the proposer of the model ladder: goal, file format, rules, machine and literature. The search
appends the results so far and the reply format."""

OBJECTIVE = (
    "Climb from the 2018 convnets to current practice at predicting Galaxy Zoo 2 vote fractions from galaxy "
    "images: write training files (Keras 3 on JAX) whose model reaches the lowest validation RMSE after a fixed "
    "wall-clock training budget on one GPU. The reported score is 1 - RMSE, higher is better."
)

BACKGROUND = """\
THE TASK
172k SDSS galaxy images, 424x424 RGB jpegs. Volunteers answered up to 10 questions per galaxy, 30 answers in
total; the target is the fraction of volunteers choosing each answer (per question the fractions sum to 1).
Later questions are only asked when earlier answers lead to them (a decision tree), so for many galaxies some
questions have no votes: their targets are NaN and are not scored. The score is the RMSE over all (galaxy,
answer) cells that have a target, on 300 validation galaxies. Predicting the mean vote fraction of each
answer scores 0.279.

THE LADDER
The bottom two rungs are the 2018 models of this repo, trained for 20 minutes like everything else: rung 0 a
plain convnet (5.2M parameters), rung 1 a DenseNet (5.8M), both at 75 px with the 2018 pipeline (central
250 px crop, resize to 75, adaptive histogram equalisation, flips, 0-45 degree rotation), mean squared error,
Adam 1e-3, dropout left on and averaged over 50 passes at prediction time. The job is to climb from there to
what people do now and to show each step: residual and dense networks done properly, modern convnets
(ConvNeXt, EfficientNetV2), vision transformers, ImageNet-pretrained encoders, and what the galaxy-morphology
literature adds on top of the backbone (a loss on vote counts, masking of unasked questions, rotation / flip
augmentation and test-time augmentation, a larger input). Every rung is measured the same way, so a rung is
useful when it makes ONE clearly named step from an earlier rung and its tags say what it is.

THE FILE
A complete Python file, Keras 3 on the JAX backend, with these at the top level:
  IDEA = "one line saying what this version tries"
  CATEGORY = "architecture" | "loss" | "science prior" | "data" | "engineering"
  FAMILY = "plain-cnn" | "resnet-densenet" | "modern-convnet" | "transformer" | "other"
  PRETRAINED = "none" | "imagenet: <name of the weight set>" | "other: <what>"
  INPUT_PX = <int>          side of the image the network sees
  LOSS = "short description of the training loss"
  def train(ctx) -> {"predict": fn, "model": keras.Model}
The six tags must be plain literals and true; they go into the results table as written.
  ctx.time_left()        seconds of budget left; return before it reaches zero
  ctx.train_seconds      the whole budget: 1200 s for a rung, 7200 s for the final run of the best file, so
                         write schedules in terms of ctx.train_seconds / ctx.time_left()
  ctx.step(n_images, loss)   call once after every optimiser step
  ctx.train_split()      the training data, already open: .image(i) -> 424x424 RGB PIL image, .targets (N, 30)
                         float32 with NaN for unasked questions, .votes (N, 10) int total votes per question,
                         len(). Votes for an answer = round(fraction * votes of its question). The object
                         pickles (31 MiB), so it can be handed to loader processes.
  ctx.questions          ordered dict question -> answer names (the order of the 30 outputs)
  ctx.answer_means       mean training vote fraction per answer, shape (30,)
  predict(list of up to 64 PIL images) -> numpy array (n, 30), values in 0..1; at most 60 s per 100 images,
                         test-time augmentation included; pad the last batch so it is compiled once.
The clock starts before the file is imported and is wall-clock: imports, building the model, downloading
pretrained weights, starting loader processes, building any cache and the JIT compilation of the first
training step are all inside the 20 minutes. A run that returns more than 30 s late is killed and scores
nothing; a run that crashes scores nothing. Recorded for every run: parameters, steps, images seen, images per
second, seconds until the first optimiser step finished, peak GPU memory, first and last training loss.

RULES. A file that breaks them is refused without being run. The check is a case-insensitive text search, so
these strings must not appear anywhere in the file, comments included:
  * Keras + JAX only: torch, torchvision, timm, tensorflow, tf_keras, transformers
  * the only data is ctx.train_split(): GalaxySplit, val_ids, test_subset, read_val_ids, splits_fingerprint,
    SPLITS_DIR, load_dataset, parquet, data_root, snapshot_download, hf_hub_download
  * no scorer, no test rig: vlm.score, vlm.checks, harness
  * no weights trained on galaxy-morphology labels of any citizen-science project (the test galaxies are in
    their training data): zoobot, mwalmsley, gz_evo, "galaxy zoo", gz2, decals
  * no downloads from arbitrary addresses: hf://, kaggle://, http://, https://, ftp://, from_pretrained,
    huggingface_hub, urlretrieve, urlopen, requests, wget, curl. Pretrained weights are loaded by name only.
  * backend settings are not the file's: KERAS_BACKEND, XLA_PYTHON_CLIENT
Every image must come through ctx.train_split().image(i); the run records which image ids were opened.

THE MACHINE
One NVIDIA L4 (22.5 GB), 8 vCPUs, 32 GB RAM, 150 GB free disk. Python 3.12, keras 3.16.0, jax 0.12.1 (CUDA),
keras-hub 0.34.0, numpy 2.5, scipy 1.18, scikit-image 0.26, pillow 13. No OpenCV. Measured here:
  rung 0 (convnet): the 2018 pipeline in 7 loader processes delivers about 300 images/s and that is the
    limit (a step of 64 images takes 0.011 s on the GPU); first step done 40 s after the clock started.
  rung 1 (DenseNet): 220 images/s, limited by the GPU (0.29 s per step of 64, 10 GB); the JIT compile of its
    training step takes about 110 s, first step done after 154 s.
  training steps on random data, mixed_float16, batch 64 (compile time, speed): ResNet50 at 160 px 21 s,
    467 images/s; EfficientNetV2B0 at 224 px 35 s, 653/s; EfficientNetV2S at 224 px 50 s, 237/s, 9 GB;
    ConvNeXtTiny at 224 px 52 s, 222/s, 9 GB; ConvNeXtTiny at 128 px 51 s, 742/s.
  downloading a named ImageNet weight set and building the model: 4-30 s.
So the CPU is the bottleneck long before the GPU: decoding and preprocessing a 424 px jpeg costs more than a
training step of a small network. PIL's draft mode (img.draft("RGB", (212, 212))) decodes at reduced size
cheaply; flips and rotations can run on the GPU inside the model; a cache of pre-decoded uint8 arrays (RAM or
a numpy memmap) pays for itself when images are seen more than once, but building it is inside the budget
(172k images at 128 px are 8.5 GB).
Practical notes: import keras inside train(), not at the top of the file, so loader processes started with
multiprocessing.get_context("spawn") stay light; do not fork after JAX has started. train_on_batch /
predict_on_batch compile once per input shape; metrics from train_on_batch accumulate unless
model.reset_metrics() is called. "mixed_float16" works (keep the output layer float32). In Keras 3,
Dropout(...)(x, training=True) switches every later layer into training mode; to keep dropout on at
prediction time subclass Dropout and force training=True inside call(). BatchNormalization's running
average (momentum 0.99) lags behind the weights under a constant learning rate, which costs accuracy.

WHAT THE LITERATURE DOES (read from the papers; not everything verified by us)
* arXiv:2102.08414 (2022; its code became the package whose pretrained weights are barred here).
  EfficientNet-B0 from scratch. Input: the 424 px image averaged over colour channels, resized to 300 px,
  random flips, rotation by a random angle with reflected edges, random 224 px crop; the same augmentations
  at test time, averaged, with dropout left on (5 passes x 3 models). Adam, batch 128, stop after 10 epochs
  without improvement. Loss: one output per answer; a question's outputs are Dirichlet concentrations alpha,
  squashed to 1..100; per question the negative log-likelihood of the vote COUNTS k (N = their sum):
     log p(k | alpha, N) = lgamma(N+1) - sum lgamma(k_i+1) + lgamma(A) - lgamma(N+A)
                           + sum [lgamma(k_i+alpha_i) - lgamma(alpha_i)],   A = sum alpha_i
  summed over questions. With N = 0 the likelihood is 1 for any alpha, so an unasked question adds nothing
  to the loss or the gradient, and questions with few votes weigh less. Predicted fraction: alpha_i / A.
* arXiv:2512.23691 (2025, the paper of the collection this data set belongs to). Baselines ResNet50, ConvNeXt
  (Nano, Base, Large), EfficientNetV2 (S, M, L), MaxViT (Tiny, Base), trained with "schedule-free AdamW with
  weight decay (0.05), stochastic depth (values per the original papers), and standard
  rotations/flips/crops", learning rate 1e-4 (1e-5 for the largest), and a multinomial loss on the vote
  counts summed over all questions (per question the model predicts the probability of each answer).
  Vote-fraction RMSE on their test set: ResNet50 0.0960, ConvNeXt-Nano 0.0874, ConvNeXt-Base 0.0842,
  EfficientNetV2-S 0.0878, MaxViT-Tiny 0.0858; "all modern architectures significantly outperform
  ResNet50", the largest overfit. Those numbers are over several telescopes, averaged differently, with tens
  of GPU-hours per model: not comparable with the RMSE here, they say which way is up. Input size and
  epochs of that recipe were not checked by us.

WHAT IS ALLOWED
Any architecture you can write in Keras. ImageNet-pretrained encoders by name; checked to download and run
here: keras.applications ResNet50, ResNet50V2, ResNet101, DenseNet121, ConvNeXtTiny/Small/Base,
EfficientNetV2B0/B3/S/M, MobileNetV3Large with weights="imagenet"; keras_hub.models
ViTBackbone.from_preset("vit_base_patch16_224_imagenet" or "vit_base_patch16_384_imagenet"),
DeiTBackbone.from_preset("deit_small_distilled_patch16_224_imagenet"); the ViT backbones return tokens
(n, 197, 768), class token first. Mind each family's expected input scaling. Any loss computed from the
training targets and votes; any augmentation and test-time augmentation; any input size up to 424 px; any
optimiser, schedule, precision and input pipeline. Nothing has to stay as the 2018 rungs have it.
"""
