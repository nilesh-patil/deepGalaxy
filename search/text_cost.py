"""Measured cost of the first generation of a variant B search. Imports no model or data packages, so the tests of the
cost plan can use it."""

from __future__ import annotations


def first_generation_cost(cost: dict, rows: list[dict]) -> dict:
    """The record kept in ``results/``, with a count of workers in place of their names and the numbers of scored and
    failed candidates."""
    first = [r for r in rows if r.get("generation") == 1]
    workers = cost.get("workers")
    return {"job": cost.get("job"), "candidates": cost.get("candidates"), "pool_vm_hours": cost.get("pool_vm_hours"),
            "gpu_hours_per_candidate": cost.get("gpu_hours_per_candidate"), "seconds": cost.get("seconds"),
            "workers": len(workers) if isinstance(workers, list) else workers,
            "candidates_done": sum(r.get("state") == "done" for r in first),
            "candidates_failed": sum(r.get("state") != "done" for r in first),
            "basis": cost.get("basis")}
