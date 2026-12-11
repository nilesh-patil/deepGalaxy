"""GPU-hours planned for the later steps, worked out from the run records.

    python -m search.cost_plan

Writes ``results/tables/cost_plan.csv`` and its sums, ``cost_plan_summary.csv``. ``basis`` says where a figure comes
from, and ``basis_detail`` names the file or gives the arithmetic:

    measured   read from a record of the same thing
    derived    arithmetic on measured numbers or on numbers fixed by the plan
    guessed    the best estimate, with the short timing run that would replace it

Inputs are ``records/test_{o,d,b}.json``, ``stage_time.json`` and ``gpu_time.json`` in ``results/jobs/<job>/``.
Numbers without a record there are in ``search/cost_plan_inputs.json``.

    speeds   seconds per image of the text route, per model and stage
    1        program search without training: 20 candidates x 20 minutes, set-up, scoring of the winner
    2        the same number of candidates with training, then a 2-hour run, one prompt optimisation and scoring
    3        file searches with an optimised proposer: two searches of 20 x 20 minutes each, trial runs, 2-hour finals
    4        full-test scoring of the prompt stages o, d, b and of the finals of sections 1 and 2

Rows with ``counted_in_total`` = no are outside the plan's total, such as speeds, costs already measured and scorings
that another section counts.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from .analysis import RESULTS, write_csv

INPUTS = Path(__file__).with_name("cost_plan_inputs.json")
MODEL_JOBS = ("gemma4-e2b", "lfm25-vl-16b", "lfm25-vl-450m", "qwen35-08b", "qwen35-2b", "qwen35-4b", "qwen35-9b",
              "smolvlm-256m", "smolvlm2-22b")
FILE_SEARCHES = ("cnn-search", "tf-search")
IMAGES = {"val_pool": 2000, "test_subset": 2000, "test": 18797}
SPLIT_NAME = {"val_pool": "the validation pool", "test_subset": "the test subset", "test": "the full test split"}
CANDIDATES, CANDIDATE_SECONDS = 20, 1200
FINAL_SECONDS = 7200
PROPOSER_TRIAL_CAP_HOURS = 10
READINGS = (300, 2000)
BYTES_PER_PARAMETER = 2   # weights are downloaded in 16 bits, also for the model loaded in 4 bits

SPEEDS = "speeds"
S1 = "1 program search, no training"
S2 = "2 text route trained, config and program searched together"
S3 = "3 file searches with an optimised proposer"
S4 = "4 full-test scoring of the prompt rows"
SECTIONS = (SPEEDS, S1, S2, S3, S4)
BASES = ("measured", "derived", "guessed")
COLUMNS = ["section", "step", "job", "model", "unit", "units", "seconds_per_unit", "gpu_hours", "basis", "basis_detail",
           "counted_in_total", "note"]
SUMMARY_COLUMNS = ["summary", "section", "basis", "rows", "gpu_hours", "note"]
FIXED_SEARCH = f"{CANDIDATES} x {CANDIDATE_SECONDS // 60} min, fixed by the plan"
ONE_CALL = ("one call per image; a program that makes one call per question (10 questions) or draws k samples per "
            "image multiplies this by 10 or by k")
STAGE_NAME = {"o": "stage o (plain prompt)", "d": "stage d (optimised prompt)", "b": "stage b (optimised prompt on a trained adapter)"}


# reading the records

def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def rel(path: Path) -> str:
    return "results/" + str(path.relative_to(RESULTS))


def hours(seconds):
    return None if seconds is None else round(seconds / 3600, 4)


def row(section, step, job, model, unit, units, seconds_per_unit, basis, detail, note="", counted=True, gpu_hours=None):
    if basis not in BASES:
        raise AssertionError(f"basis {basis!r}")
    if gpu_hours is None and units is not None and seconds_per_unit is not None:
        gpu_hours = hours(units * seconds_per_unit)
    return {"section": section, "step": step, "job": job, "model": model, "unit": unit, "units": units,
            "seconds_per_unit": None if seconds_per_unit is None else round(seconds_per_unit, 4),
            "gpu_hours": gpu_hours, "basis": basis, "basis_detail": detail, "counted_in_total": "yes" if counted else "no",
            "note": note}


def median_ratio(pairs: dict[str, float]) -> float | None:
    return statistics.median(pairs.values()) if pairs else None


def f4(x) -> str:
    return "none" if x is None else f"{x:.4f}"


def f0(x) -> str:
    return "none" if x is None else f"{x:.0f}"


def plus(*xs):
    return None if any(x is None for x in xs) else sum(xs)


def times(*xs):
    out = 1.0
    for x in xs:
        if x is None:
            return None
        out *= x
    return out


def ratio_text(pairs: dict[str, float]) -> str:
    return ", ".join(f"{k} {v:.2f}" for k, v in sorted(pairs.items()))


class Job:
    def __init__(self, job: str):
        self.job, self.folder = job, RESULTS / "jobs" / job
        self.info = read_json(self.folder / "job.json") or {}
        self.model = self.info.get("model", "")
        self.numbers = self.info.get("numbers") or {}
        self.stage = {s: read_json(self.folder / "records" / f"test_{s}.json") for s in "odb"}
        self.time = read_json(self.folder / "stage_time.json") or {}
        self.candidates = read_rows(self.folder / "candidates.jsonl")

    def speed(self, s: str) -> dict | None:
        """Measured seconds per image of stage ``s`` on the test subset."""
        r = self.stage.get(s)
        if not r or not (r.get("predict") or {}).get("seconds") or not r.get("n"):
            return None
        p = r["predict"]
        per = p["seconds"] / r["n"]
        asked = f" (asked {r['batch_size']})" if r.get("batch_size") != p.get("batch_size") else ""
        return {"seconds_per_image": per, "seconds": p["seconds"], "n": r["n"], "record": rel(self.folder / "records" / f"test_{s}.json"),
                "detail": (f"{rel(self.folder / 'records' / f'test_{s}.json')}: predict.seconds {p['seconds']} over n {r['n']} "
                           f"images of the test subset = {per:.4f} s per image (predict.images_per_second {p.get('images_per_second')}); "
                           f"batch {p.get('batch_size')}{asked}, {p.get('new_tokens_per_image')} new and {p.get('prompt_tokens')} prompt "
                           f"tokens per image, four_bit {r.get('four_bit')}"),
                "load_seconds": r.get("load_seconds"),
                "note": f"model load {r.get('load_seconds')} s (load_seconds) is not inside predict.seconds"}

    def reading(self) -> dict | None:
        t = self.time.get("text_route_reading")
        if not t or not t.get("seconds") or not t.get("n"):
            return None
        return {**t, "seconds_per_image": t["seconds"] / t["n"],
                "detail": (f"{rel(self.folder / 'stage_time.json')}: text_route_reading of search run {t['run']} (the adapter stage b ran "
                           f"on): seconds {t['seconds']} over n {t['n']} validation images (images_per_second "
                           f"{t.get('images_per_second')}, batch {t.get('batch_size')}, {t.get('new_tokens_per_image')} new and "
                           f"{t.get('prompt_tokens')} prompt tokens per image)")}

    def optimisation(self, s: str) -> dict | None:
        """The last finished prompt optimisation of the stage."""
        done = [a for a in (self.time.get("prompt_optimisation") or {}).get(s) or [] if a.get("finished")]
        return done[-1] if done else None

    def adapter(self) -> dict | None:
        return self.time.get("adapter_of_stage_b")

    def candidate(self, n) -> dict:
        return next((c for c in self.candidates if c.get("round") == n), {})

    def text_route_failure(self) -> str:
        """Why no text-route search run finished, going by the candidates."""
        failed = [c for c in self.candidates if c.get("state") == "failed" and (c.get("config") or {}).get("route") == "text"]
        if not failed:
            return "no finished text-route search run in the records"
        said = [f"round {c.get('round')} " + ("ran out of GPU memory" if "out of memory" in str(c.get("error") or "").lower() else "failed")
                for c in failed]
        return f"no text-route search run finished (candidates.jsonl: {', '.join(said)})"

    def step_wall_clock(self) -> float | None:
        """Median seconds of a finished search run. The clock of a resumed run starts at the restart, so those are
        left out."""
        times = [c["eval_seconds"] for c in self.candidates
                 if c.get("state") == "done" and c.get("eval_seconds") and not c.get("eval_seconds_note")]
        return statistics.median(times) if times else None


# speeds, and guesses for the missing ones

def guesses(jobs: dict[str, Job], inputs: dict) -> dict:
    """Ratios of the jobs with a stage b, to scale the others by: scoring and reading time against the feasibility
    check, stage-b optimisation time against stage d."""
    feas = inputs["feasibility_text_route"]["eval_images_per_second"]
    ratio_b, ratio_read, ratio_opt = {}, {}, {}
    for name, j in jobs.items():
        b, r, ob, od = j.speed("b"), j.reading(), j.optimisation("b"), j.optimisation("d")
        if b and feas.get(name):
            ratio_b[name] = b["seconds_per_image"] * feas[name]
        if r and feas.get(name):
            ratio_read[name] = r["seconds_per_image"] * feas[name]
        if ob and od:
            ratio_opt[name] = ob["seconds_first_to_last_log_line"] / od["seconds_first_to_last_log_line"]
    return {"b": ratio_b, "reading": ratio_read, "optimisation": ratio_opt}


def text_route_b(j: Job, ratios: dict, inputs: dict) -> dict:
    """Seconds per image of the trained text route, guessed if stage b was never scored."""
    got = j.speed("b")
    if got:
        return {**got, "basis": "measured"}
    feas = inputs["feasibility_text_route"]["eval_images_per_second"].get(j.job)
    m = median_ratio(ratios["b"])
    settle = (f"Timing run that settles it: score {j.model} with a text-route adapter on 300 validation images (batch as large "
              f"as fits) and read predict.seconds")
    if not feas or m is None:
        return {"seconds_per_image": None, "basis": "guessed", "load_seconds": None, "note": "no figure",
                "detail": f"no stage-b record, and no feasibility figure or no other job to scale from. {settle}"}
    return {"seconds_per_image": m / feas, "basis": "guessed", "load_seconds": None,
            "detail": (f"no stage-b record (job.json b_note: {j.numbers.get('b_note')!r}). Feasibility check before the experiment "
                       f"(search/cost_plan_inputs.json: {feas} images/s on 100 validation images after 50 LoRA steps on the text "
                       f"route; not a result) times the median, over the jobs that have both, of (stage-b seconds per image x "
                       f"feasibility images/s): {m:.3f} ({ratio_text(ratios['b'])}); = {m:.3f} / {feas} = {m / feas:.4f} s per "
                       f"image. {settle}"),
            "note": "guessed: the text route of this model was never trained in the records"}


def text_route_reading(j: Job, ratios: dict, inputs: dict) -> dict:
    """Seconds per image of a validation reading on the trained text route, guessed without a record."""
    got = j.reading()
    if got:
        return {**got, "basis": "measured"}
    feas = inputs["feasibility_text_route"]["eval_images_per_second"].get(j.job)
    m = median_ratio(ratios["reading"])
    settle = f"Timing run that settles it: one validation reading of 300 images with a text-route adapter of {j.model}"
    if not feas or m is None:
        return {"seconds_per_image": None, "basis": "guessed", "n": 300, "load_seconds": None,
                "detail": f"no text-route reading in the records, and nothing to scale from. {settle}"}
    return {"seconds_per_image": m / feas, "basis": "guessed", "n": 300, "load_seconds": None,
            "detail": (f"{j.text_route_failure()}. Feasibility check (search/cost_plan_inputs.json: {feas} images/s; not a "
                       f"result) times the median, over the jobs that have both, of (reading seconds per image x feasibility "
                       f"images/s): {m:.3f} ({ratio_text(ratios['reading'])}); = {m / feas:.4f} s per image. {settle}")}


def prompt_optimisation(j: Job, ratios: dict, reading: dict) -> dict:
    """Seconds of a prompt optimisation on a trained adapter and the 300-image scoring before and after. Without a
    stage-b record, stage d is scaled by the median ratio of the other jobs."""
    ob, od, m = j.optimisation("b"), j.optimisation("d"), median_ratio(ratios["optimisation"])
    before_after = times(2, reading["seconds_per_image"], 300)
    source = f"results/jobs/{j.job}/stage_time.json"
    if ob:
        span, load = ob["seconds_first_to_last_log_line"], reading.get("load_seconds") or 0
        return {"seconds": plus(span, before_after, load), "basis": "derived" if reading["basis"] == "measured" else "guessed",
                "detail": (f"{span} s optimisation loop ({source} prompt_optimisation.b: seconds_first_to_last_log_line, "
                           f"{ob['metric_calls_reached']} of {ob['metric_calls_budget']} metric calls, {ob['proposer_replies']} "
                           f"proposer replies taking {ob['proposer_reply_seconds']} s of it) + {f0(before_after)} s for the "
                           f"validation scoring of 300 images before and after (2 x the 300-image reading) + {load} s model load")}
    span = times(od and od["seconds_first_to_last_log_line"], m)
    return {"seconds": plus(span, before_after), "basis": "guessed",
            "detail": (f"no stage-b optimisation in the records. This job's stage-d optimisation loop "
                       f"{od['seconds_first_to_last_log_line'] if od else 'none'} s ({source} prompt_optimisation.d) x the median "
                       f"ratio stage b / stage d of the other jobs {f4(m)} ({ratio_text(ratios['optimisation'])}) + "
                       f"{f0(before_after)} s for the 300-image scoring before and after ({reading['basis']} reading). Timing run "
                       f"that settles it: the stage-b optimisation once on a text-route adapter of {j.model}")}


# the sections

def speed_rows(j: Job, ratios: dict, inputs: dict) -> list[dict]:
    out = []
    for s in "odb":
        got = j.speed(s)
        if got:
            out.append(row(SPEEDS, f"text-route scoring speed, {STAGE_NAME[s]}", j.job, j.model, "an image", got["n"],
                           got["seconds_per_image"], "measured", got["detail"],
                           f"a record of a past scoring, not part of the plan; gpu_hours is that scoring's predict.seconds; {got['note']}",
                           counted=False, gpu_hours=hours(got["seconds"])))
        elif s == "b":
            g = text_route_b(j, ratios, inputs)
            out.append(row(SPEEDS, f"text-route scoring speed, {STAGE_NAME[s]}", j.job, j.model, "an image", None,
                           g["seconds_per_image"], "guessed", g["detail"], g["note"], counted=False))
        else:
            out.append(row(SPEEDS, f"text-route scoring speed, {STAGE_NAME[s]}", j.job, j.model, "an image", None, None,
                           "guessed", f"no record of stage {s} (results/jobs/{j.job}/records/test_{s}.json)", "no figure",
                           counted=False))
    r = text_route_reading(j, ratios, inputs)
    out.append(row(SPEEDS, "text-route validation reading speed, trained adapter", j.job, j.model, "an image", r.get("n"),
                   r["seconds_per_image"], r["basis"], r["detail"],
                   "a record of a past reading, not part of the plan" + (f"; model load {r['load_seconds']} s not inside" if r.get("load_seconds") else ""),
                   counted=False, gpu_hours=hours(r.get("seconds")) if r["basis"] == "measured" else None))
    return out


def set_up(j: Job, inputs: dict) -> dict:
    s = inputs["set_up"]
    first, second = s["environment_on_a_fresh_vm_seconds"]["first_vm"], s["environment_on_a_fresh_vm_seconds"]["second_vm"]
    steps = ("get_pixi", "install_default", "install_vlm", "fetch_data", "check")
    env = max(sum(first[k] for k in steps), sum(second[k] for k in steps))
    boot = s["clone_from_snapshot_seconds"]["staging_high"] + s["clone_from_snapshot_seconds"]["running_to_ready"]
    rate = s["dataset_download"]["bytes"] / s["dataset_download"]["seconds"]
    params = j.info.get("model_params") or 0
    download = params * BYTES_PER_PARAMETER / rate
    load = (j.stage.get("o") or {}).get("load_seconds") or 0
    total = boot + env + download + load
    return {"seconds": total, "detail": (
        f"no record times the set-up of a model job's VM or a model download. Sum of: VM up and ready {boot} s (the "
        f"clone figures of the project notes, 5 min in STAGING + 1 min to ready, for want of a fresh-VM boot time); "
        f"environment {env} s (the slower of two fresh VMs: get pixi, install default and vlm, fetch data, check; "
        f"search/cost_plan_inputs.json); model download {download:.0f} s ({params:,} parameters (job.json model_params) x "
        f"{BYTES_PER_PARAMETER} bytes at the {rate / 1e6:.0f} MB/s the dataset download reached on a fresh GPU VM); model load "
        f"{load} s (records/test_o.json load_seconds). Timing run that settles it: one fresh L4 VM from the plain image, "
        f"time create-to-ready, the environment steps and one scoring of 10 images of {j.model} with an empty model cache")}


def search_note(j: Job) -> str:
    wall = j.step_wall_clock()
    return ("the 20 minutes are the training clock of a run; in this job's records a finished search run took a median "
            f"{wall:.0f} s from start to end as the search loop timed it (candidates.jsonl eval_seconds: model load, the "
            "validation reading and copies included), which the plan's figure leaves out" if wall else "")


def scoring_rows(section: str, j: Job, speed: dict | None, what: str, basis: str, note: str) -> list[dict]:
    out = []
    speed = speed or {"seconds_per_image": None, "detail": "no speed in the records"}
    for split, n in IMAGES.items():
        guessed = "the guessed " if basis == "guessed" else ""
        detail = f"{basis}: {n:,} images x {guessed}{f4(speed['seconds_per_image'])} s per image ({what}); " + speed["detail"]
        out.append(row(section, f"scoring on {SPLIT_NAME[split]} ({n:,} images)", j.job, j.model, "an image", n,
                       speed["seconds_per_image"], basis, detail, note))
    return out


def section_1(j: Job, inputs: dict) -> list[dict]:
    out = [row(S1, "program search: 20 candidates of 20 minutes on one L4", j.job, j.model, "a candidate", CANDIDATES,
               CANDIDATE_SECONDS, "derived", f"derived: {FIXED_SEARCH}", search_note(j))]
    su = set_up(j, inputs)
    out.append(row(S1, "VM set-up (VM up, environment, model download)", j.job, j.model, "a VM", 1, su["seconds"], "guessed",
                   su["detail"], "one VM; a pool of k VMs needs k set-ups"))
    d, o = j.speed("d"), j.speed("o")
    note = (f"{ONE_CALL}; the speed of stage d (the optimised prompt) is used, the closest recorded program; stage o (the "
            f"plain prompt) ran at {f4(o and o['seconds_per_image'])} s per image; {d['note'] if d else ''}")
    out += scoring_rows(S1, j, d, "stage d, the model as shipped", "derived" if d else "guessed", note)
    out += full_test_cost_rows(j)
    return out


def full_test_cost_rows(j: Job) -> list[dict]:
    """A winner's full-test pass that took two starts, as measured."""
    path = j.folder / "program_search" / "scored_test" / "full_test_cost.json"
    cost = read_json(path)
    if not cost or cost.get("total_vm_hours_both_starts") is None:
        return []
    first = (cost.get("first_start") or {}).get("total_vm_hours")
    second = (cost.get("second_start") or {}).get("vm_hours")
    total = cost["total_vm_hours_both_starts"]
    note = (f"first start {first} VM-hours, lost to the set-up failure (one part finished and is kept); second start "
            f"{second} VM-hours, the rerun accepted over the guard; both starts {total}")
    return [row(S1, "full-test pass of the winner, both starts, as measured", j.job, j.model, "a pass", 1, total * 3600,
                "measured", f"measured: {rel(path)}: total_vm_hours_both_starts ({total}); VM time of every VM of both "
                "starts of the pass", note, counted=False, gpu_hours=total)]


def section_2(j: Job, ratios: dict, inputs: dict) -> list[dict]:
    out = [row(S2, "config and program search: 20 candidates of 20 minutes", j.job, j.model, "a candidate", CANDIDATES,
               CANDIDATE_SECONDS, "derived", f"derived: {FIXED_SEARCH}", search_note(j)),
           row(S2, "one 2-hour training run", j.job, j.model, "a run", 1, FINAL_SECONDS, "derived",
               "derived: 2 hours of training clock, fixed by the plan",
               "model load, readings and copies come on top; this job's 2-hour final trained for "
               f"{j.numbers.get('f_train_seconds')} s (job.json f_train_seconds)")]
    b, r = text_route_b(j, ratios, inputs), text_route_reading(j, ratios, inputs)
    no_text = "" if j.reading() else f"; {j.text_route_failure()}, so a text-route training run of this model may need another config to fit"
    for n in READINGS:
        if n == 300:
            per, basis = r["seconds_per_image"], r["basis"]
            detail = (f"measured: one reading of 300 validation images on the trained text route; {r['detail']}" if basis == "measured"
                      else f"guessed: 300 x {f4(per)} s; {r['detail']}")
            seconds = r["seconds"] if basis == "measured" else times(n, per)
        else:
            per = b["seconds_per_image"]
            basis = "derived" if b["basis"] == "measured" else "guessed"
            detail = (f"{basis}: 2,000 x {f4(per)} s per image, the speed of the stage-b scoring of 2,000 test-subset images on "
                      f"the trained text route; " + b["detail"])
            seconds = times(n, per)
        rate = f"{3600 / seconds:.1f} readings of this size per GPU-hour" if seconds else "no figure"
        out.append(row(S2, f"one validation reading of {n:,} images during the training run", j.job, j.model, "a reading", 1, seconds,
                       basis, detail, f"per reading: {rate}; how many readings is the owner's choice, so none is in the total{no_text}",
                       counted=False))
    out += first_generation_rows(j)
    out += final_cost_rows(j)
    opt = prompt_optimisation(j, ratios, r)
    out.append(row(S2, "one prompt optimisation on the kept adapter", j.job, j.model, "a run", 1, opt["seconds"], opt["basis"],
                   f"{opt['basis']}: {opt['detail']}", "the GPU is held while the proposer writes its replies" + no_text))
    out += scoring_rows(S2, j, b, "the trained text route, stage b", "derived" if b["basis"] == "measured" else "guessed",
                        ONE_CALL + "; the speed of the stage-b scoring is used (an adapter on the text route)" + no_text)
    return out


def section_4(j: Job, ratios: dict, inputs: dict) -> list[dict]:
    n, out = IMAGES["test"], []
    for s in "od":
        got = j.speed(s)
        if got:
            out.append(row(S4, f"full test, {STAGE_NAME[s]}", j.job, j.model, "an image", n, got["seconds_per_image"], "derived",
                           f"derived: {n:,} x {got['seconds_per_image']:.4f} s per image; " + got["detail"], got["note"]))
        else:
            out.append(row(S4, f"full test, {STAGE_NAME[s]}", j.job, j.model, "an image", n, None, "guessed",
                           f"no record of stage {s} to take the speed from", "no figure", counted=False))
    got, adapter = j.speed("b"), j.adapter() or {}
    if got and adapter.get("on_this_machine") and adapter.get("complete"):
        run = j.candidate(adapter.get("run"))
        out.append(row(S4, f"full test, {STAGE_NAME['b']}", j.job, j.model, "an image", n, got["seconds_per_image"], "derived",
                       f"derived: {n:,} x {got['seconds_per_image']:.4f} s per image; " + got["detail"],
                       f"the adapter is kept: search run {adapter['run']}'s adapter file is on the machine the records were "
                       f"exported on ({adapter.get('bytes'):,} bytes, {adapter.get('tensors')} tensors, length agrees with its header; "
                       f"stage_time.json adapter_of_stage_b); it was trained {run.get('train_seconds')} s (candidates.jsonl round "
                       f"{adapter['run']}); it has to be copied to the scoring VM; {got['note']}"))
    else:
        why = (f"no adapter was ever trained for stage b: {j.numbers.get('b_note') or 'no stage b'} ({j.text_route_failure()})"
               if not got else "adapter not kept: its file is not on the machine the records were exported on")
        out.append(row(S4, f"full test, {STAGE_NAME['b']}", j.job, j.model, "an image", n, None, "guessed",
                       f"no figure: {why}; stage_time.json adapter_of_stage_b: {json.dumps(adapter) if adapter else 'none'}",
                       "adapter not kept", counted=False))
        reading = text_route_reading(j, ratios, inputs)
        own = j.candidate(adapter.get("run")).get("train_seconds") if adapter.get("run") else None
        train = own or CANDIDATE_SECONDS
        train_text = (f"{train} s training (train_seconds of search run {adapter.get('run')}, candidates.jsonl, the run stage b ran on)"
                      if own else f"{train} s training (the stage-b adapters of the other jobs were 20-minute text-route search runs)")
        opt, speed = prompt_optimisation(j, ratios, reading), text_route_b(j, ratios, inputs)
        one_reading, scoring = times(reading["seconds_per_image"], 300), times(n, speed["seconds_per_image"])
        out.append(row(S4, "retrain the stage-b adapter, optimise its prompt and score the full test (NOT part of the plan as written)",
                       j.job, j.model, "a run", 1, plus(train, one_reading, opt["seconds"], scoring), "guessed",
                       f"guessed: {train_text} + one 300-image reading {f0(one_reading)} s ({reading['basis']}) + prompt "
                       f"optimisation {f0(opt['seconds'])} s ({opt['basis']}: {opt['detail']}) + full test {f0(scoring)} s ({n:,} x the "
                       f"{speed['basis']} {f4(speed['seconds_per_image'])} s per image of the speeds section). Timing run that "
                       f"settles it: one 20-minute text-route run of {j.model} that fits in memory, then its 300-image reading",
                       "not part of the plan as written" + ("" if j.reading() else f"; {j.text_route_failure()}"),
                       counted=False))
    d, b = j.speed("d"), text_route_b(j, ratios, inputs)
    out.append(row(S4, "full test, the section-1 winner", j.job, j.model, "an image", n, d and d["seconds_per_image"],
                   "derived" if d else "guessed",
                   f"derived: {n:,} x {f4(d and d['seconds_per_image'])} s per image (stage d); " + (d["detail"] if d else "no stage-d record"),
                   f"the same scoring as the section-1 row 'scoring on the full test split': not counted twice; {ONE_CALL}",
                   counted=False))
    out.append(row(S4, "full test, the section-2 final", j.job, j.model, "an image", n, b["seconds_per_image"],
                   "derived" if b["basis"] == "measured" else "guessed",
                   f"{n:,} x {f4(b['seconds_per_image'])} s per image (trained text route, stage b); " + b["detail"],
                   f"the same scoring as the section-2 row 'scoring on the full test split': not counted twice; {ONE_CALL}",
                   counted=False))
    return out


def section_3(job: str) -> list[dict]:
    folder = RESULTS / "jobs" / job
    info, time = read_json(folder / "job.json") or {}, read_json(folder / "gpu_time.json") or {}
    model, later = info.get("model", ""), time.get("later_runs") or {}
    source = rel(folder / "gpu_time.json")
    trained = {k: v["training_seconds"] for k, v in later.items() if v.get("training_rc") == 0}
    scored = {k: v["scoring_seconds"] for k, v in later.items() if v.get("scoring_rc") == 0}
    failed = {k: (v.get("scoring_rc"), v.get("scoring_seconds")) for k, v in later.items() if "scoring_rc" in v and v["scoring_rc"] != 0}
    per_vm = {}
    for v in later.values():
        m = re.search(r"(\d+) seconds on that VM", v.get("not_included") or "")
        if m:
            per_vm[v["vm"]] = int(m.group(1))
    out = [row(S3, "search with the optimised proposer: 20 candidates of 20 minutes", job, model, "a candidate", CANDIDATES,
               CANDIDATE_SECONDS, "derived", f"derived: {FIXED_SEARCH}"),
           row(S3, "repeat search with the plain proposer: 20 candidates of 20 minutes", job, model, "a candidate", CANDIDATES,
               CANDIDATE_SECONDS, "derived", f"derived: {FIXED_SEARCH}"),
           row(S3, "GPU trial runs for optimising the proposer (cap)", job, model, "a search", 1, PROPOSER_TRIAL_CAP_HOURS * 3600,
               "derived", f"derived: cap fixed by the plan, {PROPOSER_TRIAL_CAP_HOURS} GPU-hours per search",
               "a cap, not an estimate: the spend can be lower")]
    if trained:
        mean = statistics.mean(trained.values())
        out.append(row(S3, "2-hour final, one per search", job, model, "a run", 2, mean, "derived",
                       f"derived: 2 finals x the mean training step of this job's later runs, {mean:.0f} s ({source} later_runs "
                       f"training_seconds, exit status 0: {', '.join(f'{k} {v}' for k, v in sorted(trained.items()))})",
                       "a training step is the 7,200 s clock plus model build, compilation, the 5-minute readings on validation "
                       "data and the copies; the scoring of the validation pool after the clock is inside it"))
    if scored:
        mean = statistics.mean(scored.values())
        out.append(row(S3, "scoring of each final (test subset and full test)", job, model, "a run", 2, mean, "derived",
                       f"derived: 2 finals x the mean scoring step of this job's later runs, {mean:.0f} s ({source} later_runs "
                       f"scoring_seconds, exit status 0: {', '.join(f'{k} {v}' for k, v in sorted(scored.items()))})"
                       + (f"; left out, not finished: {', '.join(f'{k} exit {rc} after {s} s' for k, (rc, s) in sorted(failed.items()))}" if failed else ""),
                       "the validation-pool scoring is inside the training step"))
    if per_vm:
        mean = statistics.mean(per_vm.values())
        out.append(row(S3, "VM set-up, one per search", job, model, "a VM", 2, mean, "derived",
                       f"derived: 2 x the mean over the VMs this job's later runs trained on of the time not in any run's step, "
                       f"{mean:.0f} s ({source} later_runs not_included: {', '.join(f'{k} {v} s' for k, v in sorted(per_vm.items()))})",
                       "that time holds set-up of the VM, cache builds, speed checks and trial runs together, shared by the "
                       "runs of the VM: an upper figure for set-up alone; a pool of k VMs per search needs k set-ups"))
    return out


# the two tables

def first_generation_rows(j: Job) -> list[dict]:
    """The first generation as measured. Hours per candidate are the uptime of all VMs over the candidates."""
    path = j.folder / "text_search" / "first_generation_cost.json"
    cost = read_json(path)
    if not cost or not cost.get("gpu_hours_per_candidate") or not cost.get("candidates"):
        return []
    n, done, failed = cost["candidates"], cost.get("candidates_done"), cost.get("candidates_failed")
    note = (f"{done} of its {n} candidates were scored and {failed} failed"
            + ("; every candidate failed, so this measures the cost of failing, not of a scored candidate"
               if done == 0 else "")
            + f"; {cost.get('workers')} VMs; generation {f0((cost.get('seconds') or {}).get('generation'))} s, "
              f"proposer {f0((cost.get('seconds') or {}).get('proposer'))} s")
    return [row(S2, "config and program search: first generation as measured", j.job, j.model, "a candidate", n,
                cost["gpu_hours_per_candidate"] * 3600, "measured",
                f"measured: {rel(path)}: gpu_hours_per_candidate ({cost['gpu_hours_per_candidate']}) = pool_vm_hours "
                f"({cost.get('pool_vm_hours')}) / candidates ({n}); VM uptime of the pool from its first VM's creation to "
                "the end of generation 1", note, counted=False, gpu_hours=cost.get("pool_vm_hours"))]


def final_cost_rows(j: Job) -> list[dict]:
    """The final as measured: uptime of every VM from the start of the 2-hour run to the end of the final scoring."""
    path = j.folder / "text_search" / "final_cost.json"
    cost = read_json(path)
    if not cost or cost.get("vm_uptime_gpu_hours") is None:
        return []
    steps, total, split, said = cost.get("steps") or [], 0.0, [], []
    for s_ in steps:   # for a pass split over several GPUs the file has the wall time of the longest part
        seconds, text = s_.get("seconds"), f"{s_['step']} {f0(s_.get('seconds'))} s"
        if (s_.get("parts") or 0) > 1:
            parts_path = j.folder / "text_search" / "final" / s_["step"].removeprefix("final scoring ") / "split_parts.json"
            parts = (read_json(parts_path) or {}).get("parts") or []
            if parts and all(p.get("score_seconds") is not None for p in parts):
                seconds = sum(p["score_seconds"] for p in parts)
                text = (f"{s_['step']} {f0(seconds)} s, its {len(parts)} parts' own seconds summed (wall time "
                        f"{f0(s_.get('seconds'))} s, the longest part; {rel(parts_path)})")
                split.append(s_)
            else:
                text += f" (wall time of a pass in {s_['parts']} parts; the parts' own seconds not found)"
        total += round(seconds / 3600, 3) if seconds is not None else 0   # rounded per step like final_cost.json
        said.append(text)
    using = round(total, 3)
    note = (f"{cost.get('vms')} VMs; the steps' own measured seconds sum to {using} GPU-hours "
            "(the rest of the uptime: set-up, model loads, copies, idle)"
            + (f"; final_cost.json's gpu_hours_of_steps ({cost.get('gpu_hours_of_steps')}) counts a pass in parts by "
               "its wall time on several GPUs, here they are counted by the parts' own seconds summed" if split else "")
            + "; " + "; ".join(said))
    return [row(S2, "final (2-hour run, readings, GEPA, final scoring) as measured", j.job, j.model, "a final", 1,
                cost["vm_uptime_gpu_hours"] * 3600, "measured",
                f"measured: {rel(path)}: vm_uptime_gpu_hours ({cost['vm_uptime_gpu_hours']}); VM uptime of every VM of "
                "the final's steps after the 2-hour run's start mark, from the cloud's operation history",
                note, counted=False, gpu_hours=cost["vm_uptime_gpu_hours"])]


def build(model_jobs=MODEL_JOBS, file_searches=FILE_SEARCHES, inputs: dict | None = None) -> list[dict]:
    inputs = inputs or json.loads(INPUTS.read_text())
    jobs = {name: Job(name) for name in model_jobs if (RESULTS / "jobs" / name / "job.json").exists()}
    ratios = guesses(jobs, inputs)
    rows = []
    for j in jobs.values():
        rows += speed_rows(j, ratios, inputs)
    for j in jobs.values():
        rows += section_1(j, inputs)
    for j in jobs.values():
        rows += section_2(j, ratios, inputs)
    for job in file_searches:
        if (RESULTS / "jobs" / job / "job.json").exists():
            rows += section_3(job)
    for j in jobs.values():
        rows += section_4(j, ratios, inputs)
    for r in rows:
        if not r["basis_detail"]:
            raise AssertionError(f"no basis_detail: {r['section']} {r['job']} {r['step']}")
        if r["basis"] == "measured" and "results/" not in r["basis_detail"]:
            raise AssertionError(f"measured without a record file: {r['section']} {r['job']} {r['step']}")
    return rows


def summary(rows: list[dict]) -> list[dict]:
    out = []
    counted = [r for r in rows if r["counted_in_total"] == "yes" and r["gpu_hours"] is not None]
    total = lambda rs: round(sum(r["gpu_hours"] for r in rs if r["gpu_hours"] is not None), 3)
    for section in SECTIONS[1:]:
        mine = [r for r in counted if r["section"] == section]
        for basis in BASES:
            part = [r for r in mine if r["basis"] == basis]
            out.append({"summary": "section by basis", "section": section, "basis": basis, "rows": len(part), "gpu_hours": total(part)})
        out.append({"summary": "section total", "section": section, "basis": "all", "rows": len(mine), "gpu_hours": total(mine)})
    s4 = [r for r in rows if r["section"] == S4 and r["gpu_hours"] is not None and "NOT part of the plan" not in r["step"]]
    out.append({"summary": "section 4 with the winner and final rows that are counted in sections 1 and 2", "section": S4,
                "basis": "all", "rows": len(s4), "gpu_hours": total(s4),
                "note": "all five full-test rows per model where a figure exists: the cost of section 4 if done on its own"})
    missing = [r for r in rows if r["section"] == S4 and r["gpu_hours"] is None]
    if missing:
        out.append({"summary": "section 4 rows without a figure", "section": S4, "basis": "", "rows": len(missing), "gpu_hours": None,
                    "note": "; ".join(f"{r['job']}: {r['step']} ({r['note']})" for r in missing)})
    retrain = [r for r in rows if "NOT part of the plan" in r["step"]]
    if retrain:
        out.append({"summary": "not part of the plan as written: retraining an adapter that is not kept", "section": S4,
                    "basis": "guessed", "rows": len(retrain), "gpu_hours": total(retrain)})
    for basis in BASES:
        part = [r for r in counted if r["basis"] == basis]
        out.append({"summary": "plan total by basis", "section": "all", "basis": basis, "rows": len(part), "gpu_hours": total(part)})
    out.append({"summary": "plan total", "section": "all", "basis": "all", "rows": len(counted), "gpu_hours": total(counted),
                "note": "the rows with counted_in_total = yes; the plan only, no GPU-hours already spent"})
    return out


def main() -> int:
    rows = build()
    write_csv("cost_plan.csv", COLUMNS, rows)
    write_csv("cost_plan_summary.csv", SUMMARY_COLUMNS, summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
