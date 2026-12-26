"""GPU cost against test RMSE for every ladder member, and the Pareto frontier between the two.

    python -m search.ladder_cost

Writes ``ladder_cost.csv`` and ``ladder_cost_summary.csv`` to ``results/tables/``. RMSEs are on the full test split and
checked against the stored predictions. They are compared with the training mean (constant answer) and with the
representative of the 2018 network.

Cost comes in two readings (``docs/reference/cost.md``), both taken from ``results/jobs/<job>/``:
  ``*_recorded_gpu_hours``  seconds of training, search and scoring in the job records, without set-up and idle time
  ``*_vm_hours``            up-time of the VMs, with set-up and idle time. For later runs it is the queue step instead.

``run_*`` covers the run behind the predictions. ``total_*`` adds what led to it, such as the search candidates, the
probe or the proposer's trial runs. A cell is empty where the records do not separate the cost, for example when VMs
were passed between jobs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import ladder_common as lc

COST_COLUMNS = (
    "run_recorded_gpu_hours",
    "total_recorded_gpu_hours",
    "run_vm_hours",
    "total_vm_hours",
)

COST_SHORT = {
    "run_recorded_gpu_hours": "run_recorded_gpu_hour",
    "total_recorded_gpu_hours": "total_recorded_gpu_hour",
    "run_vm_hours": "run_vm_hour",
    "total_vm_hours": "total_vm_hour",
}

COLUMNS = [
    "rung",
    "kind",
    "job",
    "model",
    "stage",
    "variant",
    "validation_set",
    "is_rung_representative",
    "is_kind_representative",
    "test_rmse",
    "constant_answer_rmse",
    "improvement_over_constant",
    "network_2018_rep_rmse",
    "improvement_over_2018",
    "run_recorded_gpu_hours",
    "total_recorded_gpu_hours",
    "recorded_gpu_hours_note",
    "run_vm_hours",
    "total_vm_hours",
    "vm_hours_note",
    "improvement_over_constant_per_run_recorded_gpu_hour",
    "improvement_over_constant_per_total_recorded_gpu_hour",
    "improvement_over_constant_per_run_vm_hour",
    "improvement_over_constant_per_total_vm_hour",
    "improvement_over_2018_per_run_recorded_gpu_hour",
    "improvement_over_2018_per_total_recorded_gpu_hour",
    "improvement_over_2018_per_run_vm_hour",
    "improvement_over_2018_per_total_vm_hour",
    "on_frontier_run_recorded_gpu_hours",
    "on_frontier_total_recorded_gpu_hours",
    "on_frontier_run_vm_hours",
    "on_frontier_total_vm_hours",
    "on_frontier_with_constant_run_recorded_gpu_hours",
    "on_frontier_with_constant_total_recorded_gpu_hours",
    "on_frontier_with_constant_run_vm_hours",
    "on_frontier_with_constant_total_vm_hours",
    *lc.METADATA_COLUMNS,
    "source",
]

SUMMARY_COLUMNS = [
    "rung",
    "kind",
    "rung_label",
    "n_full_test_rows",
    "n_beats_2018",
    "rung_total_recorded_gpu_hours",
    "rung_total_recorded_gpu_hours_note",
    "rung_total_vm_hours",
    "rung_total_vm_hours_note",
    "cheapest_beating_2018_run_recorded_gpu_hours_row",
    "cheapest_beating_2018_run_recorded_gpu_hours",
    "cheapest_beating_2018_run_recorded_gpu_hours_rmse",
    "cheapest_beating_2018_total_recorded_gpu_hours_row",
    "cheapest_beating_2018_total_recorded_gpu_hours",
    "cheapest_beating_2018_total_recorded_gpu_hours_rmse",
    "cheapest_beating_2018_run_vm_hours_row",
    "cheapest_beating_2018_run_vm_hours",
    "cheapest_beating_2018_run_vm_hours_rmse",
    "cheapest_beating_2018_total_vm_hours_row",
    "cheapest_beating_2018_total_vm_hours",
    "cheapest_beating_2018_total_vm_hours_rmse",
    "cheapest_beating_2018_note",
    "frontier_rows_run_recorded_gpu_hours",
    "frontier_rows_total_recorded_gpu_hours",
    "frontier_rows_run_vm_hours",
    "frontier_rows_total_vm_hours",
    "frontier_rows_with_constant_run_recorded_gpu_hours",
    "frontier_rows_with_constant_total_recorded_gpu_hours",
    "frontier_rows_with_constant_run_vm_hours",
    "frontier_rows_with_constant_total_vm_hours",
    *lc.METADATA_COLUMNS,
]


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _rel(path: Path, results: Path) -> str:
    return "results/" + str(path.relative_to(results))


def _is_clean_vm_record(vm_rec: dict | None) -> bool:
    """True when the job kept its own VMs, so their hours can be charged to it."""
    if not vm_rec or vm_rec.get("total_hours") is None:
        return False
    return not (vm_rec.get("also_ran_on_vms_of") or []) and not (vm_rec.get("its_vms_also_ran") or [])


def _handoff_detail(vm_rec: dict | None) -> str:
    if not vm_rec or vm_rec.get("total_hours") is None:
        return "no VM-hours record in gpu_time.json"
    parts = [f"job_vm_hours={vm_rec['total_hours']} h ({len(vm_rec.get('vms') or [])} VMs created under this job's name)"]
    also = vm_rec.get("also_ran_on_vms_of") or []
    lent = vm_rec.get("its_vms_also_ran") or []
    if also:
        parts.append(f"also ran on VMs of {', '.join(also)} (their hours are under those jobs)")
    if lent:
        parts.append(f"its VMs were later used by {', '.join(lent)} (that time is inside job_vm_hours)")
    return "; ".join(parts)


def _final_cost_step_seconds(folder: Path, cost: dict, results: Path) -> tuple[float, list[str], bool]:
    """GPU seconds of the steps in ``text_search/final_cost.json``, as in ``search/cost_plan.py``.

    A scoring pass split over several GPUs counts the sum of its parts instead of the wall time.
    """
    total = 0.0
    extra_sources: list[str] = []
    used_parts = False
    for step in cost.get("steps") or []:
        sec = step.get("seconds")
        if (step.get("parts") or 0) > 1:
            split_name = step["step"].removeprefix("final scoring ")
            parts_path = folder / "text_search" / "final" / split_name / "split_parts.json"
            parts = (_read_json(parts_path) or {}).get("parts") or []
            if parts and all(p.get("score_seconds") is not None for p in parts):
                sec = sum(float(p["score_seconds"]) for p in parts)
                extra_sources.append(_rel(parts_path, results))
                used_parts = True
        if sec is not None:
            total += float(sec)
    return total, extra_sources, used_parts


def _later_run_vm_step(later_rec: dict, base: str) -> tuple[float | None, str]:
    """Hours and a note for one entry of ``later_runs`` in ``gpu_time.json``."""
    step = later_rec.get(base)
    if not step or step.get("training_rc") != 0:
        return None, "no finished training step in VM queue log"
    scored = step.get("scoring_rc") == 0
    sec = float(step["training_seconds"]) + (float(step["scoring_seconds"]) if scored else 0.0)
    hours = sec / 3600.0
    parts = [f"VM queue steps ({step.get('vm', 'later-run VM')}): training {step['training_seconds']} s"]
    if scored:
        parts.append(f"scoring {step['scoring_seconds']} s")
    else:
        parts.append("scoring step not finished/counted")
    if step.get("training_starts", 1) > 1:
        parts.append(f"{step['training_starts'] - 1} earlier cut-off training start(s) not counted")
    if step.get("not_included"):
        parts.append(f"excludes {step['not_included']}")
    return hours, "; ".join(parts)


def compute_row_costs(member: dict, results: Path | None = None) -> dict:
    """Recorded and VM hours of one member, with notes and sources. None where the records have no figure."""
    base_dir = results or lc.RESULTS
    job = member["job"]
    stage = member["stage"]
    rung = member["rung"]
    kind = member["kind"]
    folder = base_dir / "jobs" / job

    info = _read_json(folder / "job.json") or {}
    nums = info.get("numbers") or {}
    gt_path = folder / "gpu_time.json"
    gt = _read_json(gt_path) or {}
    vm_rec = gt.get("vm_hours")
    later_rec = gt.get("later_runs") or {}
    st_path = folder / "stage_time.json"
    st = _read_json(st_path) or {}

    sources: list[str] = [_rel(folder / "job.json", base_dir)]
    if gt_path.exists():
        sources.append(_rel(gt_path, base_dir))

    run_rec: float | None = None
    tot_rec: float | None = None
    run_vm: float | None = None
    tot_vm: float | None = None
    rec_notes: list[str] = []
    vm_notes: list[str] = []

    if rung == "network_2018":
        tr_s = member["train_seconds"]
        if tr_s is not None:
            run_rec = tr_s / 3600.0
            tot_rec = run_rec
            rec_notes.append(
                f"training clock {tr_s} s (0 search runs); full-test scoring and batch-norm recomputation not separately timed; "
                "shared across the 3 baseline rows (same training run; do not sum across rows)"
            )
        if _is_clean_vm_record(vm_rec):
            run_vm = float(vm_rec["total_hours"])
            tot_vm = run_vm
            vm_notes.append(
                f"1 VM ({run_vm} h, no hand-offs), single-stage job covering training, scoring, and BN rescoring; "
                "shared across the 3 baseline rows (same VM; do not sum across rows)"
            )
        else:
            vm_notes.append(f"run_vm_hours and total_vm_hours unavailable: {_handoff_detail(vm_rec)}")

    elif rung == "agent_networks":
        cands_path = folder / "candidates.jsonl"
        cands = _read_jsonl(cands_path)
        if cands_path.exists():
            sources.append(_rel(cands_path, base_dir))
        c_train_s = sum(float(c["train_seconds"]) for c in cands if c.get("train_seconds") is not None)
        tr_s = member["train_seconds"]
        is_last = stage.endswith("_last")
        base_stage = stage.rsplit("_", 1)[0] if stage.endswith(("_kept", "_last")) else None

        if tr_s is not None:
            run_rec = tr_s / 3600.0

        if stage == "f":
            if tr_s is not None:
                tot_rec = (c_train_s + tr_s) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s (full-test scoring not separately timed); "
                    f"total: {len(cands)} search candidates ({c_train_s:.1f} s) + final ({tr_s} s)"
                )
            vm_notes.append(
                f"run_vm_hours missing (no per-stage VM clock); total_vm_hours left empty because VMs were handed between jobs "
                f"({_handoff_detail(vm_rec)})"
            )

        elif job.endswith("-repeat"):
            if tr_s is not None:
                tot_rec = (c_train_s + tr_s) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s (full-test scoring not separately timed); "
                    f"total: {len(cands)} search candidates ({c_train_s:.1f} s) + final ({tr_s} s)"
                )
            if is_last:
                rec_notes.append(f"shared with {job}/{base_stage}_kept (same training run; do not sum both rows)")
            if _is_clean_vm_record(vm_rec):
                tot_vm = float(vm_rec["total_hours"])
                vm_notes.append(
                    f"run_vm_hours missing (no per-stage VM clock); total_vm_hours={tot_vm} h across "
                    f"{len(vm_rec['vms'])} VMs (no hand-offs, covers 20-candidate search + final)"
                )
            else:
                vm_notes.append(f"run_vm_hours and total_vm_hours unavailable: {_handoff_detail(vm_rec)}")
            if is_last:
                vm_notes.append(f"shared with {job}/{base_stage}_kept (same run; do not sum both rows)")

        elif job.endswith("-dspy"):
            prec_path = folder / "proposer" / "record.json"
            prec = _read_json(prec_path) or {}
            if prec_path.exists():
                sources.append(_rel(prec_path, base_dir))
            prop_run_h = float(prec["gpu_hours_of_those_runs"]) if prec.get("gpu_hours_of_those_runs") is not None else None
            failed_flat_path = folder / "bestval_failed_flat" / "record.json"
            failed_flat = _read_json(failed_flat_path)
            failed_s = 0.0
            if failed_flat and failed_flat.get("train_seconds") is not None:
                failed_s = float(failed_flat["train_seconds"])
                sources.append(_rel(failed_flat_path, base_dir))

            if tr_s is not None and prop_run_h is not None:
                tot_rec = prop_run_h + (c_train_s + failed_s + tr_s) / 3600.0
                flat_text = f" + failed flat final ({failed_s} s)" if failed_s > 0 else ""
                rec_notes.append(
                    f"run: train_seconds {tr_s} s (full-test scoring not separately timed); "
                    f"total: proposer GEPA trials ({prop_run_h} h, {prec.get('calls_reaching_training')} runs) + "
                    f"{len(cands)} search candidates ({c_train_s:.1f} s){flat_text} + final ({tr_s} s)"
                )
            if is_last:
                rec_notes.append(f"shared with {job}/{base_stage}_kept (same training run; do not sum both rows)")

            ledger_path = folder / "proposer" / "trial_vm_uptime_ledger.json"
            ledger = _read_json(ledger_path)
            if _is_clean_vm_record(vm_rec) and ledger and ledger.get("hours") is not None:
                sources.append(_rel(ledger_path, base_dir))
                trial_vm_h = float(ledger["hours"])
                tot_vm = float(vm_rec["total_hours"]) + trial_vm_h
                vm_notes.append(
                    f"run_vm_hours missing (no per-stage VM clock); total_vm_hours={tot_vm:.3f} h = "
                    f"search+final VMs ({vm_rec['total_hours']} h, {len(vm_rec['vms'])} VMs, no hand-offs) + "
                    f"proposer trial VMs ({trial_vm_h} h)"
                )
            elif _is_clean_vm_record(vm_rec):
                vm_notes.append(
                    f"run_vm_hours missing (no per-stage VM clock); total_vm_hours left empty because proposer trial-VM "
                    f"uptime was not recorded (search+final VMs={vm_rec['total_hours']} h across {len(vm_rec['vms'])} VMs, "
                    f"no hand-offs; proposer trial run time={prop_run_h} h)"
                )
            else:
                vm_notes.append(f"run_vm_hours and total_vm_hours unavailable: {_handoff_detail(vm_rec)}")
            if is_last:
                vm_notes.append(f"shared with {job}/{base_stage}_kept (same run; do not sum both rows)")

        else:
            # later runs of cnn-search and tf-search
            assert base_stage is not None
            if tr_s is not None:
                tot_rec = (c_train_s + tr_s) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s (full-test scoring not separately timed in train_seconds; VM queue "
                    f"step clock is in run_vm_hours); total: {len(cands)} search candidates ({c_train_s:.1f} s) + "
                    f"this rerun ({tr_s} s), excluding the superseded first 2-hour final and shared cache builds"
                )
            if is_last:
                rec_notes.append(f"shared with {job}/{base_stage}_kept (same training run; do not sum both rows)")

            run_vm, step_note = _later_run_vm_step(later_rec, base_stage)
            vm_notes.append(
                f"run_vm_hours: {step_note}; total_vm_hours left empty because the prerequisite search's VMs were "
                f"handed between jobs ({_handoff_detail(vm_rec)})"
            )
            if is_last:
                vm_notes.append(f"shared with {job}/{base_stage}_kept (same run; do not sum both rows)")

    elif rung == "vlm_plain_prompt":
        rec_path = folder / "records" / "test_o_full.json"
        rec = _read_json(rec_path) or {}
        if rec_path.exists():
            sources.append(_rel(rec_path, base_dir))
        pred_s = (rec.get("predict") or {}).get("seconds")
        if pred_s is not None:
            run_rec = float(pred_s) / 3600.0
            tot_rec = run_rec
            rec_notes.append(
                f"no training or search; full-test scoring predict.seconds={pred_s} s "
                f"(model load {rec.get('load_seconds')} s excluded, matching cost_plan.csv)"
            )
        vm_notes.append(
            f"run_vm_hours and total_vm_hours left empty: no per-stage VM clock and full-test scoring ran on later VMs "
            f"not in gpu_time.json (original multi-stage job: {_handoff_detail(vm_rec)})"
        )

    elif rung == "vlm_optimised_prompt":
        rec_path = folder / "records" / "test_d_full.json"
        rec = _read_json(rec_path) or {}
        if rec_path.exists():
            sources.append(_rel(rec_path, base_dir))
        if st_path.exists():
            sources.append(_rel(st_path, base_dir))
        pred_s = (rec.get("predict") or {}).get("seconds")
        attempts = (st.get("prompt_optimisation") or {}).get("d") or []
        done = [a for a in attempts if a.get("finished") and a.get("seconds_first_to_last_log_line") is not None]
        unfinished = [a for a in attempts if not a.get("finished") and a.get("seconds_first_to_last_log_line") is not None]
        if pred_s is not None:
            run_rec = float(pred_s) / 3600.0
        if pred_s is not None and done:
            opt_s = float(done[-1]["seconds_first_to_last_log_line"])
            tot_rec = (opt_s + float(pred_s)) / 3600.0
            extra = (
                f"; {len(unfinished)} unfinished earlier attempt(s) totalling "
                f"{sum(a['seconds_first_to_last_log_line'] for a in unfinished)} s not counted"
                if unfinished else ""
            )
            rec_notes.append(
                f"run: full-test scoring predict.seconds={pred_s} s (load {rec.get('load_seconds')} s excluded); "
                f"total: finished DSPy prompt optimisation loop ({opt_s:.0f} s; 300-image val scoring before/after "
                f"and server startup unrecorded in stage_time.json{extra}) + full-test scoring"
            )
        vm_notes.append(
            f"run_vm_hours and total_vm_hours left empty: no per-stage VM clock and full-test scoring ran on later VMs "
            f"not in gpu_time.json (original multi-stage job: {_handoff_detail(vm_rec)})"
        )

    elif rung == "vlm_prompt_program":
        rec_path = folder / "records" / "test_p_full.json"
        rec = _read_json(rec_path) or {}
        if rec_path.exists():
            sources.append(_rel(rec_path, base_dir))
        pcands_path = folder / "program_search" / "candidates.jsonl"
        pcands = _read_jsonl(pcands_path)
        if pcands_path.exists():
            sources.append(_rel(pcands_path, base_dir))
        sec_d = rec.get("seconds") or {}
        score_s = sec_d.get("score_summed_over_parts") if sec_d.get("score_summed_over_parts") is not None else sec_d.get("score")
        if score_s is not None:
            run_rec = float(score_s) / 3600.0
        if score_s is not None and pcands and all(c.get("eval_seconds") is not None for c in pcands):
            cand_s = sum(float(c["eval_seconds"]) for c in pcands)
            tot_rec = (cand_s + float(score_s)) / 3600.0
            parts_text = (
                f"summed over {len(rec.get('split_parts') or [])} GPU parts (wall {sec_d.get('score')} s)"
                if sec_d.get("score_summed_over_parts") is not None
                else "1 GPU part"
            )
            rec_notes.append(
                f"run: full-test scoring {score_s} s ({parts_text}); "
                f"total: {len(pcands)} search candidates eval_seconds ({cand_s:.1f} s, failed candidates included) + "
                f"full-test scoring (excludes 2,000-image test_subset pass)"
            )
        ftc_path = folder / "program_search" / "scored_test" / "full_test_cost.json"
        ftc = _read_json(ftc_path)
        summary_p = _read_json(folder / "program_search" / "summary.json") or {}
        reopened_h = summary_p.get("reopened_pool_vm_hours")
        if ftc and ftc.get("total_vm_hours_both_starts") is not None:
            sources.append(_rel(ftc_path, base_dir))
            run_vm = float(ftc["total_vm_hours_both_starts"])
            vm_notes.append(
                f"run_vm_hours={run_vm} h across both starts of the full-test pass "
                f"(first start {(ftc.get('first_start') or {}).get('total_vm_hours')} h + "
                f"second start {(ftc.get('second_start') or {}).get('vm_hours')} h); "
                "total_vm_hours left empty (full 20-candidate search VM uptime not recorded)"
            )
        else:
            reop = f" (reopened 4 rounds only: {reopened_h} VM-hours in program_search/summary.json)" if reopened_h else ""
            vm_notes.append(
                f"run_vm_hours and total_vm_hours left empty: VM uptime not recorded for program_search or its full-test pass{reop}"
            )

    elif rung == "fine_tuned" and kind == "image_encoder_head":
        cands_path = folder / "candidates.jsonl"
        cands = _read_jsonl(cands_path)
        if cands_path.exists():
            sources.append(_rel(cands_path, base_dir))
        c_train_s = sum(float(c["train_seconds"]) for c in cands if c.get("train_seconds") is not None)
        probe_s = float(nums.get("linear_probe_train_seconds") or 0.0)
        tr_s = member["train_seconds"]
        if stage == "f":
            rec_path = folder / "records" / "test_f_full.json"
            rec = _read_json(rec_path) or {}
            if rec_path.exists():
                sources.append(_rel(rec_path, base_dir))
            pred_s = (rec.get("predict") or {}).get("seconds")
            if tr_s is not None and pred_s is not None:
                run_rec = (tr_s + float(pred_s)) / 3600.0
                tot_rec = (probe_s + c_train_s + tr_s + float(pred_s)) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s + full-test predict.seconds {pred_s} s (load {rec.get('load_seconds')} s excluded); "
                    f"total: frozen-encoder probe ({probe_s} s) + {len(cands)} search candidates ({c_train_s:.1f} s) + final run"
                )
            vm_notes.append(
                f"run_vm_hours missing (no per-stage VM clock); total_vm_hours left empty because VMs were handed between jobs "
                f"({_handoff_detail(vm_rec)})"
            )
        else:
            is_last = stage.endswith("_last")
            base_stage = stage.rsplit("_", 1)[0]
            if tr_s is not None:
                run_rec = tr_s / 3600.0
                tot_rec = (probe_s + c_train_s + tr_s) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s (full-test scoring not separately timed in train_seconds; VM queue "
                    f"step clock is in run_vm_hours); total: frozen-encoder probe ({probe_s} s) + {len(cands)} search "
                    f"candidates ({c_train_s:.1f} s) + this rerun ({tr_s} s), excluding the superseded first 2-hour final"
                )
            if is_last:
                rec_notes.append(f"shared with {job}/{base_stage}_kept (same training run and identical weights; do not sum both rows)")
            run_vm, step_note = _later_run_vm_step(later_rec, base_stage)
            vm_notes.append(
                f"run_vm_hours: {step_note}; total_vm_hours left empty because the prerequisite search's VMs were "
                f"handed between jobs ({_handoff_detail(vm_rec)})"
            )
            if is_last:
                vm_notes.append(f"shared with {job}/{base_stage}_kept (same run and identical weights; do not sum both rows)")

    elif rung == "fine_tuned" and kind == "vlm_head":
        cands_path = folder / "candidates.jsonl"
        cands = _read_jsonl(cands_path)
        if cands_path.exists():
            sources.append(_rel(cands_path, base_dir))
        done_tr = [float(c["train_seconds"]) for c in cands if c.get("train_seconds") is not None]
        n_failed_no_tr = len(cands) - len(done_tr)
        c_train_s = sum(done_tr)
        rec_path = folder / "records" / f"test_{stage}_full.json"
        rec = _read_json(rec_path) or {}
        if rec_path.exists():
            sources.append(_rel(rec_path, base_dir))
        pred_s = (rec.get("predict") or {}).get("seconds")
        tr_s = member["train_seconds"]
        if tr_s is not None and pred_s is not None:
            run_rec = (tr_s + float(pred_s)) / 3600.0
            failed_note = f" ({n_failed_no_tr} failed candidate(s) recorded no train_seconds)" if n_failed_no_tr else ""
            if stage == "f_second_start":
                f1_path = folder / "records" / "test_f_full.json"
                f1_rec = _read_json(f1_path) or {}
                if f1_path.exists():
                    sources.append(_rel(f1_path, base_dir))
                f1_s = float(nums["f_train_seconds"]) + float((f1_rec.get("predict") or {})["seconds"])
                tot_rec = (c_train_s + f1_s + tr_s + float(pred_s)) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s + full-test predict.seconds {pred_s} s (load {rec.get('load_seconds')} s excluded); "
                    f"total: {len(done_tr)}/{len(cands)} candidates with train_seconds ({c_train_s:.1f} s){failed_note} + "
                    f"collapsed first start ({f1_s:.1f} s) + second start ({tr_s + float(pred_s):.1f} s)"
                )
            else:
                tot_rec = (c_train_s + tr_s + float(pred_s)) / 3600.0
                rec_notes.append(
                    f"run: train_seconds {tr_s} s + full-test predict.seconds {pred_s} s (load {rec.get('load_seconds')} s excluded); "
                    f"total: {len(done_tr)}/{len(cands)} candidates with train_seconds ({c_train_s:.1f} s){failed_note} + final run"
                )
        vm_notes.append(
            f"run_vm_hours missing (no per-stage VM clock); total_vm_hours left empty because the job's VMs ran stages "
            f"o, d, search, f, and b together and were handed between jobs ({_handoff_detail(vm_rec)})"
        )

    elif rung == "fine_tuned" and kind == "vlm_adapter_prompt":
        rec_path = folder / "records" / "test_b_full.json"
        rec = _read_json(rec_path) or {}
        if rec_path.exists():
            sources.append(_rel(rec_path, base_dir))
        if st_path.exists():
            sources.append(_rel(st_path, base_dir))
        pred_s = (rec.get("predict") or {}).get("seconds")
        attempts = (st.get("prompt_optimisation") or {}).get("b") or []
        done = [a for a in attempts if a.get("finished") and a.get("seconds_first_to_last_log_line") is not None]
        premature = (st.get("prompt_optimisation") or {}).get("b_premature") or []
        read_s = float((st.get("text_route_reading") or {}).get("seconds") or 0.0)
        tr_s = member["train_seconds"]
        if pred_s is not None:
            run_rec = float(pred_s) / 3600.0
        if pred_s is not None and done and tr_s is not None:
            opt_s = float(done[-1]["seconds_first_to_last_log_line"])
            tot_rec = (tr_s + read_s + opt_s + float(pred_s)) / 3600.0
            prem_text = (
                f"; {len(premature)} premature attempt(s) totalling "
                f"{sum(a.get('seconds_first_to_last_log_line') or 0 for a in premature)} s not counted"
                if premature else ""
            )
            rec_notes.append(
                f"run: full-test scoring predict.seconds={pred_s} s (load {rec.get('load_seconds')} s excluded); "
                f"total: round-{nums.get('b_text_round')} text-route adapter train_seconds ({tr_s} s, shared with the "
                f"vlm_head config search) + val reading ({read_s:.1f} s) + finished stage-b prompt optimisation ({opt_s:.0f} s; "
                f"300-image val scoring before/after unrecorded{prem_text}) + full-test scoring"
            )
        vm_notes.append(
            f"run_vm_hours and total_vm_hours left empty: no per-stage VM clock and full-test scoring ran on later VMs "
            f"not in gpu_time.json (original multi-stage job: {_handoff_detail(vm_rec)})"
        )

    elif rung == "fine_tuned" and kind == "vlm_text_search":
        fc_path = folder / "text_search" / "final_cost.json"
        fc = _read_json(fc_path) or {}
        if fc_path.exists():
            sources.append(_rel(fc_path, base_dir))
        tcands_path = folder / "text_search" / "candidates.jsonl"
        tcands = _read_jsonl(tcands_path)
        if tcands_path.exists():
            sources.append(_rel(tcands_path, base_dir))
        if fc:
            step_s, extra_src, used_parts = _final_cost_step_seconds(folder, fc, base_dir)
            sources.extend(extra_src)
            run_rec = step_s / 3600.0
            if tcands and all(c.get("eval_seconds") is not None for c in tcands):
                cand_s = sum(float(c["eval_seconds"]) for c in tcands)
                tot_rec = (cand_s + step_s) / 3600.0
                parts_note = (
                    f"multi-GPU scoring parts summed via split_parts.json (final_cost.json wall-time sum was "
                    f"{fc.get('gpu_hours_of_steps')} h)"
                    if used_parts else "1 GPU part"
                )
                rec_notes.append(
                    f"run: final steps (recording, 2-hour training, readings, GEPA, and final val/subset/full-test "
                    f"scoring) = {step_s:.1f} s ({parts_note}); total: {len(tcands)} search candidates eval_seconds "
                    f"({cand_s:.1f} s, failed candidates included) + final steps"
                )
            if fc.get("vm_uptime_gpu_hours") is not None:
                run_vm = float(fc["vm_uptime_gpu_hours"])
        fg_path = folder / "text_search" / "first_generation_cost.json"
        fg = _read_json(fg_path)
        summary_t = _read_json(folder / "text_search" / "summary.json") or {}
        extras = []
        if fg and fg.get("pool_vm_hours") is not None:
            extras.append(f"gen 1 only={fg['pool_vm_hours']} VM-hours")
        if summary_t.get("reopened_pool_vm_hours") is not None:
            extras.append(f"reopened rounds={summary_t['reopened_pool_vm_hours']} VM-hours")
        extra_str = f" ({'; '.join(extras)})" if extras else ""
        vm_notes.append(
            f"run_vm_hours={run_vm} h across {fc.get('vms')} VMs (final steps uptime in final_cost.json); "
            f"total_vm_hours left empty because full 20-candidate search VM uptime was not recorded{extra_str}"
        )

    else:
        raise ValueError(f"unhandled (rung, kind): {(rung, kind)!r}")

    dedup_sources = list(dict.fromkeys(sources))
    return {
        "run_recorded_gpu_hours": run_rec,
        "total_recorded_gpu_hours": tot_rec,
        "recorded_gpu_hours_note": "; ".join(rec_notes),
        "run_vm_hours": run_vm,
        "total_vm_hours": tot_vm,
        "vm_hours_note": "; ".join(vm_notes),
        "source": "; ".join(dedup_sources),
    }


def compute_frontier(
    rows: list[dict],
    cost_col: str,
    rmse_col: str = "test_rmse",
    anchor_point: tuple[float, float] | None = None,
) -> dict[tuple[str, str], str]:
    """``{(job, stage): 'yes' | 'no' | ''}``: whether a row is on the cost-RMSE frontier.

    A row is off when another one is at least as cheap and as good, and better in one of the two. Rows without a cost
    get ``''``. ``anchor_point`` is a further (cost, rmse) to beat, such as the constant answer at zero cost.
    """
    valid: list[tuple[float, float]] = [
        (float(r[cost_col]), float(r[rmse_col]))
        for r in rows
        if r.get(cost_col) is not None and r.get(rmse_col) is not None
    ]
    if anchor_point is not None:
        valid.append((float(anchor_point[0]), float(anchor_point[1])))
    out: dict[tuple[str, str], str] = {}
    for r in rows:
        k = (r["job"], r["stage"])
        c_i, r_i = r.get(cost_col), r.get(rmse_col)
        if c_i is None or r_i is None:
            out[k] = ""
            continue
        c_val, r_val = float(c_i), float(r_i)
        dominated = any(
            oc <= c_val and oe <= r_val and (oc < c_val or oe < r_val)
            for oc, oe in valid
        )
        out[k] = "no" if dominated else "yes"
    return out


def _ratio(improvement: float, cost: float | None) -> float | None:
    if cost is None or cost <= 0:
        return None
    return improvement / cost


def _network_2018_representative(members: list[dict]) -> tuple[str, str]:
    reps = [
        rec
        for rec in lc.representatives(members, include_kinds=False)
        if rec["rung"] == "network_2018" and rec["kind"] == lc.WHOLE_RUNG
    ]
    if len(reps) != 1:
        raise AssertionError(f"expected exactly one network_2018 representative, got {len(reps)}")
    return reps[0]["job"], reps[0]["stage"]


def build(labels=None, results: Path | None = None) -> tuple[list[dict], list[dict]]:
    base_dir = results or lc.RESULTS
    lab = lc.load_test_labels() if labels is None else labels
    if lab is None:
        raise RuntimeError("GZ2_DIR is not set; test labels are required to verify predictions and compute constant-answer RMSE")

    members = lc.load_members(base_dir)
    full_members = [m for m in members if not m["is_superseded"] and m["test_rmse"] is not None]
    if not full_members:
        raise AssertionError("no ladder members with full-test RMSE found")

    const_rmse = float(lc.mean_predictor_errors(labels=lab)["rmse"])
    rep_2018_key = _network_2018_representative(members)

    verified_rmse: dict[tuple[str, str], float] = {}
    for m in full_members:
        _, file_rmse = lc.load_verified_predictions(
            m["job"], m["stage"], recorded_rmse=m["test_rmse"], labels=lab, results=base_dir
        )
        verified_rmse[(m["job"], m["stage"])] = float(file_rmse)

    ref_2018_rmse = verified_rmse[rep_2018_key]
    meta = lc.metadata()

    rows: list[dict] = []
    for m in full_members:
        key = (m["job"], m["stage"])
        rmse = verified_rmse[key]
        imp_const = const_rmse - rmse
        imp_2018 = ref_2018_rmse - rmse
        costs = compute_row_costs(m, results=base_dir)

        row = {
            "rung": m["rung"],
            "kind": m["kind"],
            "job": m["job"],
            "model": m["model"],
            "stage": m["stage"],
            "variant": m["variant"],
            "validation_set": m["validation_set"],
            "is_rung_representative": "yes" if m["is_rung_representative"] else "no",
            "is_kind_representative": "yes" if m["is_kind_representative"] else "no",
            "test_rmse": rmse,
            "constant_answer_rmse": const_rmse,
            "improvement_over_constant": imp_const,
            "network_2018_rep_rmse": ref_2018_rmse,
            "improvement_over_2018": imp_2018,
            **costs,
            **meta,
        }
        for col in COST_COLUMNS:
            short = COST_SHORT[col]
            row[f"improvement_over_constant_per_{short}"] = _ratio(imp_const, row[col])
            row[f"improvement_over_2018_per_{short}"] = _ratio(imp_2018, row[col])
        rows.append(row)

    for col in COST_COLUMNS:
        front = compute_frontier(rows, col)
        front_const = compute_frontier(rows, col, anchor_point=(0.0, const_rmse))
        for r in rows:
            k = (r["job"], r["stage"])
            r[f"on_frontier_{col}"] = front[k]
            r[f"on_frontier_with_constant_{col}"] = front_const[k]

    summary_rows = build_summary(rows, full_members, ref_2018_rmse, results=base_dir)
    return rows, summary_rows


def _rung_physical_totals(
    rung: str,
    kind: str,
    group_rows: list[dict],
    results: Path,
) -> tuple[float | None, str, float | None, str]:
    """GPU hours used by a whole group in both readings, each with a note.

    Rows can share a training run (``_kept`` and ``_last``, the baseline checkpoints), a search or an adapter. Shared
    parts are counted once. VM hours stay empty where the records mix several jobs.
    """
    if rung == "network_2018":
        r0 = group_rows[0]
        return (
            r0["total_recorded_gpu_hours"],
            "1 training run of baseline (shared across all 3 rows; full-test scoring and BN rescoring not separately timed)",
            r0["total_vm_hours"],
            "1 VM of baseline (no hand-offs; shared across all 3 rows)",
        )

    if rung == "agent_networks":
        jobs = sorted({r["job"] for r in group_rows})
        total_rec = 0.0
        parts_rec: list[str] = []
        clean_vm_parts: list[str] = []
        dirty_vm_parts: list[str] = []
        later_step_vm = 0.0
        for job in jobs:
            folder = results / "jobs" / job
            cands = _read_jsonl(folder / "candidates.jsonl")
            c_h = sum(float(c["train_seconds"]) for c in cands if c.get("train_seconds") is not None) / 3600.0
            job_rows = [r for r in group_rows if r["job"] == job]
            # _kept and _last come from one run
            seen_runs: set[str] = set()
            runs_h = 0.0
            n_runs = 0
            for r in job_rows:
                st_key = r["stage"].rsplit("_", 1)[0] if r["stage"].endswith(("_kept", "_last")) else r["stage"]
                if st_key in seen_runs:
                    continue
                seen_runs.add(st_key)
                runs_h += float(r["run_recorded_gpu_hours"])
                n_runs += 1
                if r["run_vm_hours"] is not None:
                    later_step_vm += float(r["run_vm_hours"])
            prop_h = 0.0
            failed_h = 0.0
            if job.endswith("-dspy"):
                prec = _read_json(folder / "proposer" / "record.json") or {}
                prop_h = float(prec.get("gpu_hours_of_those_runs") or 0.0)
                ff = _read_json(folder / "bestval_failed_flat" / "record.json")
                if ff and ff.get("train_seconds") is not None:
                    failed_h = float(ff["train_seconds"]) / 3600.0
            job_rec = prop_h + c_h + failed_h + runs_h
            total_rec += job_rec
            parts_rec.append(f"{job} {job_rec:.3f} h ({n_runs} final/rerun{'s' if n_runs != 1 else ''})")

            gt = _read_json(folder / "gpu_time.json") or {}
            vm_rec = gt.get("vm_hours")
            if _is_clean_vm_record(vm_rec):
                ledger = _read_json(folder / "proposer" / "trial_vm_uptime_ledger.json")
                if job.endswith("-dspy") and ledger and ledger.get("hours") is not None:
                    clean_vm_parts.append(f"{job} {float(vm_rec['total_hours']) + float(ledger['hours']):.3f} h")
                elif job.endswith("-dspy"):
                    clean_vm_parts.append(f"{job} {vm_rec['total_hours']} h (proposer trial VM uptime missing)")
                else:
                    clean_vm_parts.append(f"{job} {vm_rec['total_hours']} h")
            elif vm_rec and vm_rec.get("total_hours") is not None:
                dirty_vm_parts.append(f"{job} job_vm_hours={vm_rec['total_hours']} h (borrowed VMs)")

        rec_note = (
            f"deduplicated sum over {len(jobs)} jobs (each search counted once, each _kept/_last pair counted once, "
            f"proposer GEPA trials and failed flat rerun included): " + "; ".join(parts_rec)
        )
        vm_note = (
            "left empty: cnn-search and tf-search borrowed VMs from VLM jobs and cnn-search-dspy has no proposer "
            "trial-VM uptime record; recorded components: "
            + "; ".join(clean_vm_parts + dirty_vm_parts + [f"12 later-run VM queue steps={later_step_vm:.3f} h"])
        )
        return total_rec, rec_note, None, vm_note

    if rung == "vlm_plain_prompt":
        total_rec = sum(float(r["total_recorded_gpu_hours"]) for r in group_rows)
        return (
            total_rec,
            f"sum of full-test predict.seconds across {len(group_rows)} VLMs (model loads and test_subset passes excluded)",
            None,
            "left empty: no per-stage VM uptime recorded for stage o or its full-test scoring VMs",
        )

    if rung == "vlm_optimised_prompt":
        total_rec = sum(float(r["total_recorded_gpu_hours"]) for r in group_rows)
        return (
            total_rec,
            f"sum of finished stage-d prompt optimisation loops + full-test predict.seconds across {len(group_rows)} VLMs "
            "(before/after 300-image val scoring and qwen35-4b's unfinished attempt excluded)",
            None,
            "left empty: no per-stage VM uptime recorded for stage d or its full-test scoring VMs",
        )

    if rung == "vlm_prompt_program":
        total_rec = sum(float(r["total_recorded_gpu_hours"]) for r in group_rows)
        return (
            total_rec,
            f"sum of 9 x 20 search candidates (eval_seconds) + 9 full-test scoring passes (parts summed) across "
            f"{len(group_rows)} VLMs (test_subset passes and gemma4-e2b's superseded pass excluded)",
            None,
            "left empty: full search and scoring VM uptime not recorded (recorded only for qwen35-08b full-test pass "
            "61.561 h and gemma4-e2b reopened 4 rounds 3.243 h)",
        )

    if rung == "fine_tuned" and kind == "image_encoder_head":
        jobs = sorted({r["job"] for r in group_rows})
        total_rec = 0.0
        parts_rec = []
        vm_parts = []
        for job in jobs:
            folder = results / "jobs" / job
            info = _read_json(folder / "job.json") or {}
            nums = info.get("numbers") or {}
            cands = _read_jsonl(folder / "candidates.jsonl")
            probe_h = float(nums.get("linear_probe_train_seconds") or 0.0) / 3600.0
            c_h = sum(float(c["train_seconds"]) for c in cands if c.get("train_seconds") is not None) / 3600.0
            seen_runs: set[str] = set()
            runs_h = 0.0
            for r in (x for x in group_rows if x["job"] == job):
                st_key = r["stage"].rsplit("_", 1)[0] if r["stage"].endswith(("_kept", "_last")) else r["stage"]
                if st_key in seen_runs:
                    continue
                seen_runs.add(st_key)
                runs_h += float(r["run_recorded_gpu_hours"])
            job_rec = probe_h + c_h + runs_h
            total_rec += job_rec
            parts_rec.append(f"{job} {job_rec:.3f} h")
            gt = _read_json(folder / "gpu_time.json") or {}
            vm_rec = gt.get("vm_hours")
            if vm_rec and vm_rec.get("total_hours") is not None:
                vm_parts.append(f"{job} job_vm_hours={vm_rec['total_hours']} h (shared VMs)")
        return (
            total_rec,
            f"deduplicated sum over {len(jobs)} encoder jobs (probe + 20 candidates + each distinct final/rerun once): "
            + "; ".join(parts_rec),
            None,
            "left empty: enc-dinov3 and enc-siglip2 shared VMs with each other and VLM jobs ("
            + "; ".join(vm_parts)
            + "; plus enc-dinov3 later-run VM queue step 2.548 h)",
        )

    if rung == "fine_tuned" and kind == "vlm_head":
        jobs = sorted({r["job"] for r in group_rows})
        total_rec = 0.0
        for job in jobs:
            folder = results / "jobs" / job
            cands = _read_jsonl(folder / "candidates.jsonl")
            c_h = sum(float(c["train_seconds"]) for c in cands if c.get("train_seconds") is not None) / 3600.0
            runs_h = sum(float(r["run_recorded_gpu_hours"]) for r in group_rows if r["job"] == job)
            total_rec += c_h + runs_h
        return (
            total_rec,
            f"sum over {len(jobs)} VLMs: finished search candidates' train_seconds + all {len(group_rows)} finals "
            "(including both starts of qwen35-08b; 5 failed candidates across the 9 searches had no train_seconds)",
            None,
            "left empty: original VLM job VMs ran stages o, d, search, f, and b together and were handed between jobs",
        )

    if rung == "fine_tuned" and kind == "vlm_adapter_prompt":
        total_rec = sum(float(r["total_recorded_gpu_hours"]) for r in group_rows)
        return (
            total_rec,
            f"sum across {len(group_rows)} VLMs of round-1 text-route adapter train_seconds + val reading + "
            "finished stage-b prompt optimisation + full-test predict.seconds (round-1 adapters were run inside "
            "the vlm_head config searches and are deduplicated in fine_tuned/all)",
            None,
            "left empty: no per-stage VM uptime recorded for stage b or its full-test scoring VMs",
        )

    if rung == "fine_tuned" and kind == "vlm_text_search":
        total_rec = sum(float(r["total_recorded_gpu_hours"]) for r in group_rows)
        finals_vm = sum(float(r["run_vm_hours"]) for r in group_rows if r["run_vm_hours"] is not None)
        return (
            total_rec,
            f"sum across {len(group_rows)} VLMs of 20 search candidates (eval_seconds) + final steps "
            "(multi-GPU scoring parts summed via split_parts.json)",
            None,
            f"left empty: full 20-candidate search VM uptime not recorded (the {len(group_rows)} finals' VM uptime "
            f"in final_cost.json sums to {finals_vm:.3f} h)",
        )

    if rung == "fine_tuned" and kind == lc.WHOLE_RUNG:
        kind_totals: dict[str, float] = {}
        for k in lc.FINE_TUNED_KINDS:
            sub = [r for r in group_rows if r["kind"] == k]
            t_rec, _, _, _ = _rung_physical_totals("fine_tuned", k, sub, results)
            assert t_rec is not None
            kind_totals[k] = t_rec
        # the round-1 adapters are already in the searches of vlm_head
        shared_adapter_s = 0.0
        n_shared = 0
        for r in (x for x in group_rows if x["kind"] == "vlm_adapter_prompt"):
            folder = results / "jobs" / r["job"]
            info = _read_json(folder / "job.json") or {}
            b_round = (info.get("numbers") or {}).get("b_text_round")
            cands = _read_jsonl(folder / "candidates.jsonl")
            cand = next((c for c in cands if c.get("round") == b_round), None)
            if cand and cand.get("train_seconds") is not None:
                shared_adapter_s += float(cand["train_seconds"])
                n_shared += 1
        shared_h = shared_adapter_s / 3600.0
        total_rec = sum(kind_totals.values()) - shared_h
        breakdown = "; ".join(f"{k}={kind_totals[k]:.3f} h" for k in lc.FINE_TUNED_KINDS)
        return (
            total_rec,
            f"sum of the four fine_tuned kinds ({breakdown}) minus {shared_h:.3f} h for the {n_shared} shared "
            "round-1 text-route adapters already counted inside vlm_head's config searches",
            None,
            "left empty: none of the four fine_tuned kinds has a complete uncontaminated VM-hours total in results/",
        )

    raise ValueError(f"unhandled summary group: {(rung, kind)!r}")


def build_summary(
    rows: list[dict],
    full_members: list[dict],
    ref_2018_rmse: float,
    results: Path | None = None,
) -> list[dict]:
    """One row per rung and per ``fine_tuned`` kind."""
    base_dir = results or lc.RESULTS
    meta = lc.metadata()
    groups: list[tuple[str, str, str]] = []
    for rung in lc.RUNGS:
        if rung == "fine_tuned":
            for kind in lc.FINE_TUNED_KINDS:
                groups.append((rung, kind, lc.FINE_TUNED_KIND_LABELS[kind]))
        groups.append((rung, lc.WHOLE_RUNG, lc.RUNG_LABELS[rung]))

    out: list[dict] = []
    for rung, kind, label in groups:
        sub = [r for r in rows if r["rung"] == rung and (kind == lc.WHOLE_RUNG or r["kind"] == kind)]
        beaters = [r for r in sub if r["test_rmse"] < ref_2018_rmse]

        tot_rec, tot_rec_note, tot_vm, tot_vm_note = _rung_physical_totals(rung, kind, sub, base_dir)

        rec: dict = {
            "rung": rung,
            "kind": kind,
            "rung_label": label,
            "n_full_test_rows": len(sub),
            "n_beats_2018": len(beaters),
            "rung_total_recorded_gpu_hours": tot_rec,
            "rung_total_recorded_gpu_hours_note": tot_rec_note,
            "rung_total_vm_hours": tot_vm,
            "rung_total_vm_hours_note": tot_vm_note,
        }

        missing_cost_cols: list[str] = []
        for col in COST_COLUMNS:
            cb = [r for r in beaters if r.get(col) is not None]
            if cb:
                best = min(
                    cb,
                    key=lambda r: (
                        float(r[col]),
                        float(r["test_rmse"]),
                        str(r["stage"]).endswith("_last"),
                        r["job"],
                        r["stage"],
                    ),
                )
                rec[f"cheapest_beating_2018_{col}_row"] = f"{best['job']}/{best['stage']}"
                rec[f"cheapest_beating_2018_{col}"] = best[col]
                rec[f"cheapest_beating_2018_{col}_rmse"] = best["test_rmse"]
            else:
                rec[f"cheapest_beating_2018_{col}_row"] = ""
                rec[f"cheapest_beating_2018_{col}"] = None
                rec[f"cheapest_beating_2018_{col}_rmse"] = None
                if beaters:
                    missing_cost_cols.append(col)

            frows = sorted(
                (r for r in sub if r.get(f"on_frontier_{col}") == "yes"),
                key=lambda r: (float(r[col]), float(r["test_rmse"]), r["job"], r["stage"]),
            )
            rec[f"frontier_rows_{col}"] = "; ".join(f"{r['job']}/{r['stage']}" for r in frows)

            frows_const = sorted(
                (r for r in sub if r.get(f"on_frontier_with_constant_{col}") == "yes"),
                key=lambda r: (float(r[col]), float(r["test_rmse"]), r["job"], r["stage"]),
            )
            rec[f"frontier_rows_with_constant_{col}"] = "; ".join(f"{r['job']}/{r['stage']}" for r in frows_const)

        if not beaters:
            if rung == "network_2018":
                rec["cheapest_beating_2018_note"] = (
                    f"this rung holds the 2018 network's representative (baseline/recomputed_bn_best, "
                    f"RMSE {ref_2018_rmse:.6f}); no row strictly beats it"
                )
            else:
                rec["cheapest_beating_2018_note"] = (
                    f"no row in this group beats the 2018 network's representative (RMSE {ref_2018_rmse:.6f}) "
                    "on the full test split"
                )
        elif missing_cost_cols:
            rec["cheapest_beating_2018_note"] = (
                f"{len(beaters)} row(s) beat the 2018 network's representative, but none has a clean recorded figure "
                f"for: {', '.join(missing_cost_cols)}"
            )
        else:
            rec["cheapest_beating_2018_note"] = ""

        rec.update(meta)
        out.append(rec)
    return out


def main() -> int:
    labels = lc.load_test_labels()
    if labels is None:
        print("GZ2_DIR is not set (the test labels are needed): ladder_cost.csv and ladder_cost_summary.csv not rebuilt, existing files left")
        return 0
    rows, summary_rows = build(labels=labels)
    lc.write_csv("ladder_cost.csv", COLUMNS, rows)
    lc.write_csv("ladder_cost_summary.csv", SUMMARY_COLUMNS, summary_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
