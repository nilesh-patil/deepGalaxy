"""Prompt texts for the proposer of the formulation search: objective, background and request.

``search/code_search.py --arm transformer`` adds the results so far.
"""

OBJECTIVE = (
    "Find the way to POSE the task of predicting Galaxy Zoo 2 vote fractions from galaxy images so that a plain "
    "transformer, trained from random weights for a fixed wall-clock budget on one GPU, learns it: write training "
    "files (Keras 3 on JAX) that reach the lowest validation RMSE. The model family is fixed; how a galaxy becomes a "
    "sequence and how the answer is posed are what you change. The reported score is 1 - RMSE, higher is better."
)

# measured on the job's first VM before the search started
MEASURED = """\
One NVIDIA L4 (23 GB), 8 vCPUs, 31 GB RAM, 147 GB free disk. Python 3.12, keras 3.16.0, jax 0.12.1 (CUDA),
numpy 2.5, scipy 1.18, scikit-image 0.26, pillow 13. No OpenCV. Measured here, a 240 s run of each given file
(float32, batch 128, 7 loader processes doing the full jpeg decode and the 2x2 block average):
  rung 0 (patch_sigmoid): 2,835,294 parameters; first optimiser step done 41 s after the clock started; after
    that 2,800 images/s (543,616 images in 235 s: one pass over the training split about every 61 s); 0.7 GB of
    GPU memory in use; training loss 0.093 -> 0.045 over those four minutes.
  rung 1 (patch_softmax): the same network and speed (2,880 images/s); cross-entropy 0.887 -> 0.617.
So a 20-minute run of the given files passes over the training split about 19 times, with no augmentation.
Whether the loader or the GPU sets that speed was not measured; attention cost grows with the square of the
sequence length, and the 7 loader processes share 8 vCPUs with the training loop."""

BACKGROUND = """\
THE TASK
172k SDSS galaxy images, 424x424 RGB jpegs, the galaxy in the centre. Volunteers answered up to 10 questions
per galaxy, 30 answers in total; the target is the fraction of volunteers choosing each answer (per question the
fractions sum to 1). The questions form a decision tree, checked on the training labels:
  smooth-or-featured (smooth | featured-or-disk | artifact)        asked for every galaxy
    smooth            -> how-rounded (round | in-between | cigar)
    featured-or-disk  -> disk-edge-on (yes | no)
        yes -> bulge-shape (round | boxy | no-bulge)
        no  -> has-spiral-arms (yes | no), bar (yes | no), bulge-size (dominant | obvious | just-noticeable | no)
               has-spiral-arms yes -> spiral-winding (tight | medium | loose),
                                      spiral-arm-count (1 | 2 | 3 | 4 | more-than-4 | cant-tell)
  something-odd (yes | no)                                         asked for every galaxy
A question further down is answered only by the volunteers whose earlier answers led to it, so its vote
fractions rest on few votes (median votes where asked, training split: smooth-or-featured 43, something-odd 41,
how-rounded 33, disk-edge-on 8, has-spiral-arms / bar / bulge-size 6, spiral-winding / spiral-arm-count 4,
bulge-shape 2), and for many galaxies it has no votes at all (bulge-shape has votes for 48% of the galaxies, the two
spiral questions for 58%, the rest for 95% or more): those targets are NaN and are not scored. The score is the
RMSE over all (galaxy, answer) cells that have a target, every such cell counting the same, on 300 validation
galaxies. Predicting the mean vote fraction of each answer scores 0.279. For scale: the two 2018 convnets of this
repo, trained the same 20 minutes, reached 0.229 (plain convnet) and 0.232 (DenseNet) on those 300 galaxies.

THE QUESTION OF THIS SEARCH
Another search of this project asks "which model". This one asks "how do you pose the task so that a plain
transformer, trained from nothing, learns it". A small transformer trained from random weights on about 170,000
images in 20 minutes is starved of both data and time: it has none of a convnet's built-in sense of locality,
and it sees every image only a few times. The point is to find the framing that makes that workable, not to
scale the model up. A candidate is useful when it changes ONE clearly named thing about the formulation and its
tags say what.

WHAT IS FIXED (checked twice: the text of the file before it runs, and the layers of the trained model)
* The trainable network is a standard transformer: token embedding (a linear projection of the input tokens),
  position information, a stack of the usual blocks (multi-head attention, MLP, layer norm, residuals), an
  output layer. Encoder-only, decoder-only and encoder-decoder are all allowed.
* No convolution other than ONE patch projection: a single Conv1D/Conv2D layer with stride = kernel size,
  padding "valid", no activation (or a Dense layer on flattened patches). No convolutional stem, no pooling over
  image grids, no attention variant built for images (windowed / shifted-window attention, hierarchical merging
  of tokens). A file that wants those belongs in the other search.
* Random initialisation. No pretrained weights of any kind, image or text, and no downloads.
* train() must return the trained network as ONE keras.Model under "model", holding every trained weight; its
  layers are walked and counted. Use keras.layers.MultiHeadAttention, or, if you write attention yourself (for
  relative positions, say), a keras.layers.Layer subclass with "Attention" in its class name. Layers you write
  yourself (class token, position codes, query tokens, a decoder step) are fine and are listed in the record.

WHAT IS OPEN
* How a galaxy becomes a sequence: patch size and stride, crop and resolution, grey or three bands, flattened
  patches or per-pixel tokens on a small crop, patches sampled on a polar or log-polar grid centred on the galaxy
  (a rotation of the galaxy becomes a shift along the sequence), multi-scale tokens (centre fine, outskirts
  coarse), a class token or registers, learned / fixed / 2-D / relative position codes, dropping or masking
  tokens. Any resampling of pixels into tokens is done on the CPU or with plain array operations, not with
  trained convolutions.
* How the answer is posed: 30 sigmoid outputs with masked MSE (the plain version); one softmax per question
  over its answers; one query token per question (or per answer) read out separately; the decision tree unrolled
  as a sequence the model emits step by step (a question token, then its quantised vote fractions), trained with
  cross-entropy; a loss on vote counts (multinomial, Dirichlet-multinomial); conditioning later questions on
  earlier answers. Whatever the training target is, predict() must return 30 vote fractions per image, and the
  OUTPUT_RULE tag must say how the model's output becomes those fractions.
* Auxiliary objectives on the training split only: masked-patch reconstruction, rotation or flip consistency,
  as a warm-up inside the same budget or jointly with the main loss. No extra data.
* Size and recipe: depth, width, heads, dropout / stochastic depth, optimiser, schedule, warm-up, batch size,
  mixed precision, augmentation, test-time augmentation, the input pipeline.

THE FILE
A complete Python file, Keras 3 on the JAX backend, with these at the top level, all plain literals and true
(they go into the results table as written):
  IDEA = "one line saying what this version tries"
  CATEGORY = "tokenisation" | "target" | "auxiliary objective" | "architecture size" | "recipe"
             the ONE kind of change this file makes against the file it is based on
  FAMILY = "transformer"
  PRETRAINED = "none"
  INPUT_PX = <int>              side of the image region the tokens are made from, in the pixels the model sees
  LOSS = "short description of the training loss"
  FORMULATION_INPUT = "one line: how a galaxy becomes the sequence"
  FORMULATION_OUTPUT = "one line: how the answer is posed and trained"
  OUTPUT_RULE = "one line: how the model's output becomes the 30 vote fractions"
  TOKENS_PER_IMAGE = <int>      tokens made from one image
  SEQUENCE_LENGTH = <int>       the longest sequence any attention layer sees (class, query and answer tokens included)
  def train(ctx) -> {{"predict": fn, "model": keras.Model}}
  ctx.time_left()        seconds of budget left; return before it reaches zero
  ctx.train_seconds      the whole budget: 1200 s for a candidate, 7200 s for the final run of the best file (and
                         240 s in the trial run), so write schedules in terms of ctx.train_seconds / ctx.time_left()
  ctx.step(n_images, loss)   call once after every optimiser step
  ctx.train_split()      the training data, already open: .image(i) -> 424x424 RGB PIL image, fully decoded (a
                         reduced-size jpeg decode is NOT available through it; img.reduce(2) is a cheap 2x2 block
                         average), .targets (N, 30) float32 with NaN for unasked questions, .votes (N, 10) int
                         total votes per question, len(). Votes for an answer = round(fraction * votes of its
                         question). The object pickles (31 MiB), so it can be handed to loader processes.
  ctx.questions          ordered dict question -> answer names (the order of the 30 outputs, as in the tree above:
                         smooth-or-featured, disk-edge-on, has-spiral-arms, bar, bulge-size, something-odd,
                         how-rounded, bulge-shape, spiral-winding, spiral-arm-count)
  ctx.answer_means       mean training vote fraction per answer, shape (30,)
  predict(list of up to 64 PIL images) -> numpy array (n, 30), values in 0..1; at most 60 s per 100 images,
                         test-time augmentation and any step-by-step decoding included; pad the last batch so it
                         is compiled once.
The clock starts before the file is imported and is wall-clock: imports, building the model, starting loader
processes, building any cache and the JIT compilation of the first training step are all inside the 20 minutes.
A run that returns more than 30 s late is killed and scores nothing; a run that crashes scores nothing. Recorded
for every run: parameters, steps, images seen, images per second, seconds until the first optimiser step
finished, peak GPU memory, first and last training loss, the layer types of the model.

RULES. A file that breaks them is refused without being run. The check is a case-insensitive text search, so
these strings must not appear anywhere in the file, comments included:
  * Keras + JAX only: torch, torchvision, timm, tensorflow, tf_keras, transformers (as an import)
  * the only data is ctx.train_split(): GalaxySplit, val_ids, test_subset, read_val_ids, splits_fingerprint,
    SPLITS_DIR, load_dataset, parquet, data_root, snapshot_download, hf_hub_download
  * no scorer, no test rig: vlm.score, vlm.checks, harness
  * nothing trained on galaxy-morphology labels: zoobot, mwalmsley, gz_evo, "galaxy zoo", gz2, decals
  * no downloads and no pretrained weights: hf://, kaggle://, http://, https://, ftp://, from_pretrained,
    huggingface_hub, urlretrieve, urlopen, requests, wget, curl, keras.applications, keras_hub, keras_cv,
    from_preset, load_weights, load_model, get_file, weights="...", imagenet
  * no image architectures: swin, maxvit, coatnet, convnext, efficientnet, resnet, densenet, mobilenet,
    patch_merging, "shifted window", window_attention
  * no convolution or pooling beyond the one patch projection: MaxPooling1D/2D/3D, AveragePooling1D/2D/3D,
    GlobalMaxPooling2D/3D, GlobalAveragePooling2D/3D (GlobalAveragePooling1D / GlobalMaxPooling1D over the tokens
    as the read-out, or ops.mean, are fine),
    DepthwiseConv, SeparableConv, Conv1DTranspose/Conv2DTranspose/Conv3DTranspose, Conv3D, ops.conv, ops.nn.conv,
    conv_transpose, depthwise_conv, separable_conv, max_pool, average_pool, avg_pool, lax.conv, conv_general,
    reduce_window
  * backend settings are not the file's: KERAS_BACKEND, XLA_PYTHON_CLIENT
Every image must come through ctx.train_split().image(i); the run records which image ids were opened.

THE MACHINE
{measured}
Practical notes: import keras inside train(), not at the top of the file, so loader processes started with
multiprocessing.get_context("spawn") stay light; do not fork after JAX has started. train_on_batch /
predict_on_batch compile once per input shape; the loss returned by train_on_batch is a running mean unless
model.reset_metrics() is called first. A learning rate set with model.optimizer.learning_rate.assign(...) between
train_on_batch calls takes effect at the next call. A cache of pre-cut uint8 views (RAM or a numpy memmap) pays
for itself when images are seen more than once, but building it is inside the budget.

THE TWO GIVEN FILES (trained in the first generation as they are; shown to you in full)
rung 0, patch_sigmoid: the central 256 px at half resolution (128 px), an 8x8 grid of 16 px patches, linear patch
  embedding, learned positions, 6 pre-norm blocks of width 192 (3 heads, MLP 768), mean over the 64 tokens, 30
  sigmoid outputs, masked MSE, AdamW (weight decay 0.05, warm-up to 5e-4 over 5% of the budget, cosine to zero),
  batch 128, float32, no augmentation.
rung 1, patch_softmax: the same sequence and network with the answer posed as one softmax per question and a
  cross-entropy against the vote fractions of the asked questions.

WHAT IS KNOWN (read from the papers; not verified by us)
* arXiv:2010.11929 (ViT): an image as a sequence of 16x16 patches, linear embedding, learned positions, a class
  token. Trained from scratch on mid-sized data sets it does worse than comparable convnets; the paper puts that
  down to the missing built-in locality and translation priors.
* arXiv:2012.12877 (DeiT): a ViT trained on 1.3M images alone works when the recipe carries strong augmentation
  and regularisation (random augmentation, mixing of images, stochastic depth, repeated augmentation).
* arXiv:2112.13492: for small data sets, tokens made from the image concatenated with shifted copies of itself
  before patching ("shifted patch tokenisation", still one linear projection), and attention with a learned
  temperature and the diagonal masked out.
* arXiv:2111.06377 (masked autoencoders): hide 75% of the patches, run the encoder on the visible ones only (so
  the encoder is several times cheaper), reconstruct the hidden pixels with a small decoder; then train on labels.
* arXiv:2005.12872 (DETR): a set of learned query tokens, one per thing to be read out, decoded against the image
  tokens with cross-attention. arXiv:2109.10852 (Pix2Seq): a structured answer written as a sequence of
  quantised-number tokens that a decoder emits step by step, trained with cross-entropy.
* arXiv:2102.08414 (galaxy morphology from vote counts): one output per answer; a question's outputs are Dirichlet
  concentrations alpha, squashed to 1..100; per question the negative log-likelihood of the vote COUNTS k
  (N = their sum):
     log p(k | alpha, N) = lgamma(N+1) - sum lgamma(k_i+1) + lgamma(A) - lgamma(N+A)
                           + sum [lgamma(k_i+alpha_i) - lgamma(alpha_i)],   A = sum alpha_i
  summed over questions. With N = 0 the likelihood is 1 for any alpha, so an unasked question adds nothing, and
  questions with few votes weigh less. Predicted fraction: alpha_i / A. arXiv:2512.23691 trains with a multinomial
  loss on the vote counts summed over all questions (per question the model predicts a probability per answer).
  Both train on random flips and rotations; a galaxy has no preferred orientation.
""".format(measured=MEASURED)

ASK = """\
Write exactly {k} new training files. They are trained at the same time on {k} identical machines and none of
them sees the others' results, so make them {k} DIFFERENT formulations (a different way to turn the galaxy into a
sequence, a different way to pose the answer, a different auxiliary objective), not small variations of one idea
and not a larger copy of an earlier file. {left} more candidates can be tried after these, in later generations
that will see these results.

Each file must be complete and must stand on its own. Before its real run a file gets a trial run with a
{trial} s budget and {trial_val} validation images; it must get through that too (set-up and compilation
included, and the check of the model's layers), and a file that fails its trial can be repaired at most twice. Reply with {k} sections and nothing else, each of the form

### Candidate <n>: <one line: what this file tries and why>
Based on: <the id of the candidate above whose file you started from, or "new">
```python
<the complete file>
```
"""

# declared tags copied into a candidate's row, and fields added by the model check
ROW_TAGS = ("formulation_input", "formulation_output", "output_rule", "tokens_per_image", "sequence_length")
CHECKED = ("transformer_check", "layer_types", "own_layer_classes", "attention_layers", "convolution_layers",
           "attention_sequence_lengths")
