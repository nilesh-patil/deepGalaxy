"""Train or score again from the records in ``results/``, on one GPU. No proposer is needed.

    python -m search.rerun <job> o                    the model as shipped, validation subset
    python -m search.rerun <job> d                    the same with the optimised prompt
    python -m search.rerun <job> candidate --round 7  one 20-minute search run
    python -m search.rerun <job> final                the winning config or model file, 2 hours
    python -m search.rerun <job> bestval              2 hours with a copy of the weights every 5 minutes. Keeps the best
                                                      on the validation pool and the last (file searches, enc-dinov3)
    python -m search.rerun <job> bestval --shared     file searches: the same on the shared loader (extra/loader.py),
                                                      with images from the cache of `pixi run build-cache`
    python -m search.rerun <job> moredata --data all  the shared loader with other campaigns in half of every batch
                                                      (`desi`: Galaxy Zoo DESI only). Needs `fetch-extra`, the
                                                      manifest in extra/splits and the cache
    python -m search.rerun <job> b                    the optimised prompt on a trained adapter, which has to be rerun
                                                      first with `candidate` or `final`
    python -m search.rerun <job> probe                image encoders: the linear probe (encoder frozen)
    python -m search.rerun <job> p                    winner of the program search, variant A (search/rerun_programs.py)
    python -m search.rerun <job> t                    final of variant B, with its adapter trained again

    --test, --full-test   also score the test subset, the whole test split
    --seed 1              `bestval` or `moredata` of a file search with its seed set to 1
    --steps N             stop a shared-loader run after N steps instead of by the clock. With the same seed the first N
                          batches are the same, the GPU arithmetic is still not repeatable bit for bit
    --stored runs/x       score the weights that an earlier `bestval` or `moredata` run kept in runs/x. A 5-minute run
                          rebuilds the model, and its predictions with the stored weights are first compared with the
                          stored ones on the validation pool

Vision-language jobs need the ``vlm`` environment, file searches and image encoders ``jax``. Output goes to
``runs/rerun/<job>/<what>``, with the recorded RMSE, the new one and their difference in ``rerun.json``. The two
differ a little because augmentation, loader order and GPU arithmetic vary, and a run with a time budget trains for as
many steps as the machine manages.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from encoders.config import ENCODERS, probe_config

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "jobs"


def run(module: str, *args) -> None:
    cmd = [sys.executable, "-m", module, *[str(a) for a in args]]
    print("+", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def with_seed(source: Path, seeds: dict, seed: int, out: Path) -> Path:
    """Write a copy of the training file with its seed literals replaced."""
    text = source.read_text()
    if seed != seeds["first_seed"]:
        for literal in seeds["literals"]:
            if text.count(literal["text"]) != literal["count"]:
                raise SystemExit(f"{source}: expected {literal['count']} x {literal['text']!r}")
            text = text.replace(literal["text"], literal["becomes"].format(seed=seed, seed_plus_1=seed + 1))
    target = out / f"candidate_seed_{seed}.py"
    target.write_text(text)
    return target


def recorded_candidate(job: str, round_no: int) -> dict:
    for line in (RESULTS / job / "candidates.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("round") == round_no:
            return row
    raise SystemExit(f"{job} has no search run {round_no} in results/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("what", choices=["o", "d", "candidate", "final", "bestval", "moredata", "b", "probe", "p", "t"])
    ap.add_argument("--round", type=int, help="which search run, for `candidate` (default: the best one)")
    ap.add_argument("--seconds", type=float, help="training time (default: 1200 for a candidate or the probe, 7200 for the final)")
    ap.add_argument("--every", type=float, help="seconds between validation readings, for `bestval` and `moredata` (default: 300)")
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--test", action="store_true", help="also score the fixed 2,000-image test subset")
    ap.add_argument("--full-test", action="store_true", help="also score the whole official test split")
    ap.add_argument("--out", help="output folder (default: runs/rerun/<job>/<what>)")
    ap.add_argument("--seed", type=int, help="for `bestval` and `moredata` of the two file searches: the same file with its seed "
                    "literals set to this seed (final/seeds.json says which literals); default: the file as it is")
    ap.add_argument("--stored", metavar="RUN", help="for `bestval` and `moredata`: score the checkpoints kept in this earlier run's folder")
    ap.add_argument("--checkpoints", help="with --stored: which of best_on_val_pool,last (default: both)")
    ap.add_argument("--keep-readings", action="store_true", help="for `bestval` and `moredata` without --stored: keep every "
                    "reading's weights in <out>/readings, not only the kept and the last ones")
    ap.add_argument("--tta", action="store_true", help="with --stored: test-time augmentation. Every image goes through the model in its "
                    "8 symmetries and the 8 outputs are averaged; validation pool first, then the test subset and the test split once "
                    "(<RUN>/tta_scores.json). Give --checkpoints best_on_val_pool to do it for the kept weights only")
    ap.add_argument("--shared", action="store_true", help="`bestval` of the two file searches on the shared loader: the adapted file "
                    "(results/jobs/<job>/shared_loader/) trained from the cache; `moredata` always runs that way")
    ap.add_argument("--data", choices=("desi", "all"), default="all", help="for `moredata`: which other campaigns are added")
    ap.add_argument("--cache", help="folder of the image cache (default: build/cache/<job>; `pixi run build-cache` makes it)")
    ap.add_argument("--steps", type=int, help="for a shared-loader run: replay this many training steps instead of running by the clock")
    a = ap.parse_args()

    src = RESULTS / a.job
    if not (src / "job.json").exists():
        raise SystemExit(f"no records for {a.job!r} under results/jobs")
    info = read(src / "job.json")
    numbers = info["numbers"]
    if a.what in ("p", "t"):
        from .rerun_programs import rerun_program

        out = Path(a.out) if a.out else REPO / "runs" / "rerun" / a.job / a.what
        result = rerun_program(a, info, out)
        (out / "rerun.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result))
        return
    ladder = info.get("kind") in ("open model search", "formulation search for a plain transformer")   # one file per candidate
    arm = ["--arm", "transformer"] if info.get("kind") == "formulation search for a plain transformer" else []
    encoder = info["model"] in ENCODERS   # image encoder with a regression head (encoders/)
    if a.what == "probe" and not encoder:
        raise SystemExit("`probe` is the linear-probe run of an image-encoder job")
    shared = a.what == "moredata" or (a.what == "bestval" and a.shared)
    data_name = a.data if a.what == "moredata" else "gz2"
    what = (a.what + ("_stored" if a.stored else "")) if a.what != "candidate" else f"candidate_{a.round or info['best_round']:02d}"
    if shared:
        what = ("shared_" + a.what + (f"_{a.data}" if a.what == "moredata" else "") + (f"_seed{a.seed}" if a.seed is not None else "")
                + ("_stored" if a.stored else ""))
    out = Path(a.out) if a.out else REPO / "runs" / "rerun" / a.job / what
    out.mkdir(parents=True, exist_ok=True)
    rel = out.relative_to(REPO) if out.is_relative_to(REPO) else out
    result = {"job": a.job, "what": what, "model": info["model"]}
    tests = [("test_subset", "test")] * a.test + [("test", "test_full")] * a.full_test

    row = None
    readings = []
    if a.what in ("bestval", "moredata"):
        if not (ladder or (encoder and a.what == "bestval")):
            raise SystemExit(f"`{a.what}` is not a stage of this job")
        stage = ("shared_" if shared else "") + f"f_{a.what}" + (f"_{a.data}" if a.what == "moredata" else "") + (f"_seed{a.seed}" if shared and a.seed else "")
        if not ladder:
            setting = {}
        else:   # says where the file keeps its weights during training
            setting = read(src / ("shared_loader" if shared else "final") / "readings.json")
        if a.stored:   # the short run only rebuilds the model
            readings = ["--score-stored", a.stored] + (["--checkpoints", a.checkpoints] if a.checkpoints else []) + (["--tta"] if a.tta else [])
            a.seconds = a.seconds or 300
        else:
            readings = ["--readings-every", a.every or setting.get("every_seconds", 300)]
            readings += ["--weights-in", setting["weights_in"]] if setting.get("weights_in") else []
            readings += ["--state-in", setting["state_in"]] if setting.get("state_in") else []
            readings += ["--keep-readings"] if a.keep_readings else []
        if shared:
            if not ladder:
                raise SystemExit("the shared loader is for the two file searches")
            readings += ["--cache", a.cache or Path("build") / "cache" / a.job, "--train-data", data_name]
            readings += ["--steps", a.steps] if a.steps else []
    if a.what in ("candidate", "final", "probe", "bestval", "moredata"):
        seconds = a.seconds or (7200 if a.what in ("final", "bestval", "moredata") else 1200)
        if a.what == "candidate":
            row = recorded_candidate(a.job, a.round or info["best_round"])
            recorded = row.get("val_rmse")
            source = (src / "files" / Path(row["source_file"]).name) if ladder else src / "configs" / f"round_{row['round']:02d}.yaml"
        elif a.what == "probe":
            recorded = numbers.get("linear_probe_val_rmse")
        elif readings:
            recorded = numbers.get(f"{stage}_val_rmse")
            source = src / ("shared_loader" if shared else "final") / "candidate.py"
            if a.seed is not None and ladder:
                source = with_seed(source, read(source.parent / "seeds.json"), a.seed, out)
                result["seed"] = a.seed
            elif a.seed is not None:
                raise SystemExit("--seed is for the two file searches; an image-encoder config carries its seed")
        else:
            recorded = numbers.get("f_val_rmse")
            source = src / "final" / ("candidate.py" if ladder else "config.yaml")
        if encoder:   # the config as recorded
            config = probe_config(info["model"]) if a.what == "probe" else (row or read(src / "final" / "record.json"))["config"]
            (out / "recorded_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            run("encoders.run", "--config", rel / "recorded_config.yaml", "--out", rel, "--train-seconds", seconds, "--val-n", a.val_n,
                *readings, *(["--test"] if tests and readings else []))
            rec = read(out / "record.json")
            for split, name in tests:
                if readings:   # checkpoints are scored inside the run
                    continue
                run("encoders.evaluate", "--model", info["model"], "--run", rel, "--split", split, "--out", rel / name)
                result[f"{name}_rmse"] = read(out / name / "record.json")["result"]["rmse"]
        elif ladder:
            run("cnn.harness", "--candidate", source.relative_to(REPO) if source.is_relative_to(REPO) else source, "--out", rel, "--train-seconds", seconds,
                "--val-n", a.val_n, *(["--test"] if tests else []), *arm, *readings)
            rec = read(out / "record.json")
            for split, name in tests:
                key = "test_subset" if split == "test_subset" else "test"
                if not readings:
                    result[f"{name}_rmse"] = (rec.get(key) or {}).get("rmse")
        else:
            run("vlm.train_lora", "--config", source.relative_to(REPO), "--out", rel, "--train-seconds", seconds,
                "--val-n", a.val_n)
            rec = read(out / "record.json")
            for split, name in tests:
                run("vlm.evaluate", "--model", info["model"], "--run", rel, "--split", split, "--out", rel / name)
                result[f"{name}_rmse"] = read(out / name / "record.json")["result"]["rmse"]
        result.update(recorded_val_rmse=recorded, rerun_val_rmse=rec["val"]["rmse"], train_seconds=rec.get("train_seconds"),
                      images_seen=rec.get("images_seen"), recorded_images_seen=row.get("images_seen") if row else
                      numbers.get("linear_probe_images_seen" if a.what == "probe" else f"{stage}_images_seen" if readings else "f_images_seen"))
        if readings:   # scores of each checkpoint
            marks = rec["tta_scores" if a.tta else "stored_scores"]["checkpoints"] if a.stored else rec["checkpoints"]
            result["readings"] = None if a.stored else rec["readings"]["n_readings"]
            for name, mark in marks.items():
                mark = marks[mark["same_weights_as"]] if "same_weights_as" in mark else mark
                result[name] = {"reading": mark["reading"], "minute": mark["minute"]} | {
                    f"{split}_rmse": mark[split]["rmse"] for split in ("val", "val_pool", "test_subset", "test") if split in mark}
                if "over_symmetries" in mark:   # --tta: averaged over the 8 symmetries of an image
                    result[name]["over_symmetries"] = {f"{split}_rmse": mark["over_symmetries"][split]["rmse"]
                                                       for split in ("val", "val_pool", "test_subset", "test") if split in mark["over_symmetries"]}
            result["recorded"] = {name: numbers.get(f"{stage}_{name}") for name in marks}
    else:
        if ladder or encoder:
            raise SystemExit("this job has no prompt stages; use `candidate` or `final`" + (" or `probe`" if encoder else ""))
        args = ["--model", info["model"]]
        if a.what in ("d", "b"):
            args += ["--prompt-file", (src / "prompts" / f"{a.what}.txt").relative_to(REPO)]
        if a.what == "b":
            if numbers.get("b_val_rmse") is None:
                raise SystemExit(f"{a.job} has no recorded stage b" + (f": {numbers['b_note']}" if numbers.get("b_note") else ""))
            # if the winner has a regression head, stage b used the adapter of the text-route run named in the record
            text_round = numbers.get("b_text_round")
            first = f"candidate --round {text_round}" if text_round else "final"
            adapter = REPO / "runs" / "rerun" / a.job / (f"candidate_{text_round:02d}" if text_round else "final")
            if not (adapter / "record.json").exists():
                raise SystemExit(f"stage b of {a.job} scores the adapter of `{first}`: run `rerun {a.job} {first}` first")
            args += ["--run", adapter.relative_to(REPO)]
            result["adapter"] = first
        run("vlm.evaluate", *args, "--split", "val", "--n", a.val_n, "--out", rel / "val")
        result.update(recorded_val_rmse=numbers.get(f"{a.what}_val_rmse"),
                      rerun_val_rmse=read(out / "val" / "record.json")["result"]["rmse"])
        for split, name in tests:
            run("vlm.evaluate", *args, "--split", split, "--out", rel / name)
            result[f"{name}_rmse"] = read(out / name / "record.json")["result"]["rmse"]
    stage = {"candidate": "f20", "final": "f", "probe": "linear_probe", "bestval": "f_bestval", "moredata": f"f_moredata_{a.data}"}.get(a.what, a.what)
    stage = ("shared_" + stage + (f"_seed{a.seed}" if a.seed else "")) if shared else stage
    if a.test:
        result["recorded_test_rmse"] = numbers.get(f"{stage}_test_rmse")
    if a.full_test:
        result["recorded_test_full_rmse"] = numbers.get(f"{stage}_full_test_rmse")
    if result.get("recorded_val_rmse") is not None and result.get("rerun_val_rmse") is not None:
        result["val_difference"] = result["rerun_val_rmse"] - result["recorded_val_rmse"]
    if result.get("recorded_test_rmse") is not None and result.get("test_rmse") is not None:
        result["test_difference"] = result["test_rmse"] - result["recorded_test_rmse"]
    if result.get("recorded_test_full_rmse") is not None and result.get("test_full_rmse") is not None:
        result["test_full_difference"] = result["test_full_rmse"] - result["recorded_test_full_rmse"]
    (out / "rerun.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
