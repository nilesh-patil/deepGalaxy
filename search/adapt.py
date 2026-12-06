"""Adapt the winning file of a search to the shared loader (``extra/loader.py``), for runs that differ in data alone.

The proposer rewrites the file once per job, so that it takes its batches from ``ctx.batches()`` and has one output
head per campaign. The same adapted file serves as control (Galaxy Zoo 2, one head) and for the runs with more data.
It has to pass the source check of the harness and a trial run; a file that fails goes back with the error, at most
``REPAIRS`` times. Versions, requests and replies are kept under ``runs/<job>/shared_loader``, and the version that ran
is exported to ``results/jobs/<job>/shared_loader/candidate.py``.

    python -m search.adapt <job> propose                 ask for the adaptation (once)
    python -m search.adapt <job> repair --error err.txt  send the current version back with what went wrong
    python -m search.adapt <job> check                   the source check of the current version
    python -m search.adapt <job> request                 print the request
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from cnn.harness import check_source, declared

from .code_search import REPAIRS
from .config_search import candidate_hash
from .reflect import proposer_setting, run_proposer

REPO = Path(__file__).resolve().parent.parent
ARM = {"open model search": "ladder", "formulation search for a plain transformer": "transformer"}

REQUEST = """\
The training file at the end of this message won a search: Keras 3 on JAX, one NVIDIA L4, a fixed wall-clock
budget, scored on Galaxy Zoo 2 vote fractions (30 answers; validation RMSE over the answers of asked questions).
In its two-hour run it memorised its training data, the 170,377 images of the Galaxy Zoo 2 training split
({passes}). We now compare, for this file, a two-hour run on the same data with two-hour runs that also get
images of other galaxy surveys. So that such runs differ in their data and in nothing else, ALL of them take
their training batches from one shared loader. Rewrite the file ONCE so that it trains from that loader. This is
not a search and nothing about the model or the recipe is to be improved: change what the loader forces you to
change and nothing else. The SAME rewritten file is used for the control and for the runs with more data; it
finds out which one it is from what the loader hands it.

THE LOADER
    feed = ctx.batches(batch_size=BATCH, augment="{augment}", seed=SEED, workers=4)     # once, inside train()
    x, y, mask = next(feed)                                                            # one training step
* x: uint8 (BATCH, H, W, 3). Every image is the file's own cache_view (see below) of a training image, ALREADY
  augmented by the loader: {augment_words}
  The file must not augment training images any further and must not decode a training image itself.
* y: float32 (BATCH, A) vote fractions. A cell that does not count is NaN (the question was not asked or got no
  votes, or the row's image was not shown in that head's campaign). mask: float32 (BATCH, A), 1 where y counts.
* feed.heads: ordered dict, head name -> slice of the A columns. The first head is always "main": columns 0:30, the
  30 answers of ctx.questions, the only ones that are scored. In the control it is the only head (A = 30) and
  every row of a batch is a Galaxy Zoo 2 training row. In a run with more data there are up to five more heads
  ({heads}; A up to {n_answers}); then the first half of every batch is Galaxy Zoo 2 rows (only "main" counts
  for them) and the second half rows of the other surveys (only their own heads count for them).
* feed.answer_means: (A,) mean training fraction per column (the first 30 equal ctx.answer_means).
* The feed never ends. Take exactly one batch per optimiser step, in order, and call ctx.step(BATCH, loss) once
  per step as now. Which rows and which augmentation step s gets depends on (SEED, s) only.
* The images come from a cache that is made BEFORE the clock starts, by calling the file's module-level function
      cache_view(img)    # one 424x424 RGB PIL image -> uint8 array (H, W, 3)
  on every training image. It must be exactly the view the file's predict() computes for an image before its
  test-time views ({view_words}). predict() must use the same function, so that training and prediction see
  the same view. The cache builder imports the file WITHOUT keras or jax installed and from several processes:
  at module level import only the standard library, numpy and PIL (as now), and keep cache_view free of
  global state. Add the tag
      CACHE_VIEW = "<one line: what the view is: crop, size, resize filter>"
* The loader's threads live in the harness process. The file's own loader processes, its first pass over the
  images, its own cache and its own sampling of training rows go away; ctx.train_split() is not called any more.

THE DESIGN IS FIXED
* The trunk is the winning model, unchanged: {trunk}
* One output head per entry of feed.heads: a separate output layer for every head, each over that head's columns,
  all reading the same features the 30 outputs read now and with the same output activation as now; name the
  layers after the heads. The model's output is the heads concatenated in the order of feed.heads (A columns).
  With "main" as the only head the model must be exactly the winning model (same layers, same initialisation of
  the 30 outputs). Initialise every head the way the file initialises its 30 outputs now (where it uses
  ctx.answer_means, use feed.answer_means[the head's slice]).
* The loss, exactly:
      L(head) = the file's own loss restricted to the head's columns
              = sum of squared errors over the head's cells that count / number of those cells
      total   = L(main) + the mean of L(head) over the OTHER heads that have at least one counting cell in the batch
  With "main" alone, total = L(main): the file's loss as it is now. A head without a counting cell in a batch
  adds nothing and is not counted in the mean; nothing may divide by zero, and nothing may make the compiled
  training step compile again from one batch to the next (the shapes never change: decide "has a counting cell"
  with arithmetic inside the compiled function, not with Python branches on data). Report total to ctx.step.
* predict() returns the main head only: an array (n, 30), exactly as now. Validation and test images are Galaxy
  Zoo 2 images and reach predict() as PIL images, as now.
* One seed: a module-level line
      SEED = 0
  exactly like this, used for every seed in the file (keras.utils.set_random_seed(SEED), the seed of
  ctx.batches, and SEED + k for any further generator the file still needs). A second run of the same file is
  started with that one line changed to SEED = 1.
* Everything else stays as it is: input size, the model, the form of the loss, optimiser, learning rates and
  schedule (by the clock, ctx.time_left()), weight averaging, test-time views, batch size, precision, the stop
  margin.{keep}
* The six tags stay as they are, except IDEA, which says in one line that this is the winning file trained from
  the shared loader with one head per campaign{extra_tags}.

THE MACHINE
One NVIDIA L4 (23 GB), 8 vCPUs, 31 GB RAM. {machine}

THE RULES OF THE HARNESS still hold, and the check is a case-insensitive text search over the whole file,
comments included: the only training data are ctx.batches(); none of these strings may appear anywhere: {forbidden}.
Do not write the name of the citizen-science project or of a survey into the file, in a tag or a comment either:
take head names from feed.heads.
The clock starts before the file is imported; a run that returns more than 30 s late is killed.

The file gets a trial run first ({trial} s budget, {trial_val} validation images, set-up and compilation
included) and then runs of 7200 s. During them the harness copies the model's weights every few minutes{readings}
do not change how and where the file keeps its weights during training.

Reply with the complete file in one ```python block and nothing else.

The winning file:
```python
{source}```
"""

FORBIDDEN_WORDS = ("torch, torchvision, timm, tensorflow, tf_keras, transformers (as an import), GalaxySplit, val_ids, test_subset, "
                   "read_val_ids, splits_fingerprint, SPLITS_DIR, load_dataset, parquet, data_root, snapshot_download, "
                   "hf_hub_download, vlm.score, vlm.checks, harness, zoobot, mwalmsley, gz_evo, \"galaxy zoo\", gz2, decals, "
                   "hf://, kaggle://, http://, https://, ftp://, from_pretrained, huggingface_hub, urlretrieve, urlopen, "
                   "requests, wget, curl, KERAS_BACKEND, XLA_PYTHON_CLIENT")

PER_JOB = {
    "cnn-search": dict(
        passes="33.7 passes over it; validation RMSE 0.1745 after 20 minutes, 0.1910 after two hours",
        augment="dihedral",
        augment_words=("one of the 8 symmetries of the square per image (quarter turns and a mirror), an exact\n"
                       "  rearrangement of pixels. The random scale, shift and free rotation of the winning file do NOT happen any more;\n"
                       "  that is a known and accepted change. Remove the training branch of the file's preprocessing."),
        view_words="for this file: its preprocess(img, train=False), the centre crop resized to 160 px",
        trunk="the same ImageNet-pretrained ConvNeXtTiny at 160 px with the same head norm and dropout in front of the outputs.",
        keep=" The layer-wise learning rates stay; every head gets the head's rate.",
        extra_tags="",
        machine=("The winning file was limited by its 7 loader processes (about 800 images per second, each image decoded "
                 "and augmented every time it was used). The feed hands out several thousand cached images per second, so "
                 "the GPU now sets the pace."),
        readings=" (after\nthe file has started its average of the weights, the average `ema`; before that, the model's variables):",
        trial=300, trial_val=16),
    "tf-search": dict(
        passes="315 passes over it; validation RMSE 0.1810 after 20 minutes, 0.2206 after two hours, training loss 0.003",
        augment="turn",
        augment_words=("a cyclic shift along axis 2 of the view (the angle axis: any of its positions) and, half of the\n"
                       "  time, the reversal of that axis. That is the file's own augment(); it is now done by the loader."),
        view_words="for this file: its view(img), the 128 x 128 log-polar resampling",
        trunk=("the same plain transformer on the same log-polar shifted-patch tokens, trained from random weights. The "
               "rules of that search hold and are checked on the file's text and on the trained model's layers: no pretrained "
               "weights, no downloads, no convolution or pooling beyond the one patch projection, no image architectures."),
        keep="",
        extra_tags=("; the five formulation tags stay true (FORMULATION_OUTPUT and OUTPUT_RULE must now say that there is one "
                    "head per campaign and that the 30 fractions are the main head)"),
        machine=("The winning file built its view cache in a first pass and then sampled batches ON THE GPU at about 7,500 "
                 "images per second. Both go away: every batch now comes from the feed as a numpy array (128 x 128 x 128 x 3 "
                 "bytes, about 6 MB) and is moved to the GPU with jax.device_put as the file's first pass did. The feed can "
                 "deliver more than 10,000 images per second from memory; ask for workers=6. Keep the compiled training step "
                 "and the way the loss is read back one step late."),
        readings=" (from\nthe file's `state` dictionary, the entries `tv` and `ntv`, as the file has them now):",
        trial=300, trial_val=16),
}


def table_facts() -> dict:
    """The output heads when all sets are used, from the label columns of the files on disk."""
    from extra import sets
    from vlm import data

    heads, start = [], data.N_ANSWERS
    for key in sets.SETS:
        for campaign, questions in sets.tree(sets.label_columns(key)).items():
            width = sum(len(a) for a in questions.values())
            heads.append(f"{campaign} {start}:{start + width}")
            start += width
    return dict(n_answers=start, heads=", ".join(heads))


def request_for(job: str, source: str) -> str:
    return REQUEST.format(source=source, forbidden=FORBIDDEN_WORDS, **table_facts(), **PER_JOB[job])


def parse(reply: str) -> str:
    found = re.findall(r"```(?:python|py)?\n(.*?)\n```", reply, flags=re.S)
    if not found:
        raise ValueError("no ```python block in the reply")
    return max(found, key=len).rstrip() + "\n"


def versions(folder: Path) -> list[Path]:
    return sorted(folder.glob("candidate_v*.py"), key=lambda p: int(re.search(r"_v(\d+)_", p.name).group(1)))


def main():
    from .code_search import REPAIR

    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("what", choices=["propose", "repair", "check", "request"])
    ap.add_argument("--error", help="file with what went wrong in the trial run, for `repair`")
    a = ap.parse_args()

    info = json.loads((REPO / "results" / "jobs" / a.job / "job.json").read_text())
    arm = ARM[info["kind"]]
    winner = (REPO / "results" / "jobs" / a.job / "final" / "candidate.py").read_text()
    folder = REPO / "runs" / a.job / "shared_loader"
    folder.mkdir(parents=True, exist_ok=True)
    have = versions(folder)

    def keep(revision: int, text: str, request: str, reply: str) -> Path:
        path = folder / f"candidate_v{revision}_{candidate_hash(text)}.py"
        path.write_text(text)
        (folder / f"request_v{revision}.txt").write_text(request)
        (folder / f"reply_v{revision}.txt").write_text(reply)
        (folder / "proposer_setting.txt").write_text(proposer_setting())
        return path

    if a.what == "request":
        print(request_for(a.job, winner))
        return
    if a.what == "propose":
        if have:
            raise SystemExit(f"already proposed: {have[0].name}; there is one adaptation per job (use `repair` for a failed trial)")
        request = request_for(a.job, winner)
        reply = run_proposer(request, timeout=2400, retries=2)
        path = keep(0, parse(reply), request, reply)
    elif a.what == "repair":
        if not have:
            raise SystemExit("nothing to repair: run `propose` first")
        if len(have) > REPAIRS:
            raise SystemExit(f"this file has been repaired {REPAIRS} times; the adaptation has failed")
        trial = PER_JOB[a.job]
        request = (request_for(a.job, winner) + "\n\n" +
                   REPAIR.format(seconds=trial["trial"], val=trial["trial_val"], error=Path(a.error).read_text()[-4000:],
                                 source=have[-1].read_text()))
        reply = run_proposer(request, timeout=2400, retries=2)
        path = keep(len(have), parse(reply), request, reply)
    else:
        if not have:
            raise SystemExit("no adaptation yet")
        path = have[-1]
    source = path.read_text()
    problems = check_source(source, arm)
    print(json.dumps({"job": a.job, "file": str(path.relative_to(REPO)), "revision": len(versions(folder)) - 1, "accepted": not problems,
                      "problems": problems, "declared": declared(source, arm), "lines": source.count("\n"),
                      "calls_ctx_batches": source.count("ctx.batches("), "has_cache_view": "def cache_view(" in source,
                      "has_cache_view_tag": bool(re.search(r"^CACHE_VIEW = ", source, flags=re.M)),
                      "seed_lines": len(re.findall(r"^SEED = 0$", source, flags=re.M)),
                      "still_calls_train_split": "train_split(" in source}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
