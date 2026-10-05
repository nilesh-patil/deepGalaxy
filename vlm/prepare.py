"""Fetch the dataset at its pinned revision and check the splits and the scorer.

    python -m vlm.prepare fetch                download the parquet files (skipped when GZ2_DIR is set)
    python -m vlm.prepare check                redraw the validation pool, test subset and program pool and compare them
                                               and the scorer with the recorded ones
    python -m vlm.prepare draw-program-pool    write vlm/splits/program_pool_ids.txt, unless a different one exists

``check`` exits with status 1 when anything differs. New numbers would then not be comparable with the recorded ones.
"""

from __future__ import annotations

import json
import sys

from . import data
from .score import scorer_fingerprint

SPLITS_FINGERPRINT = "81f1a89d728db5ab"
SCORER_FINGERPRINT = "fec35226a697c964"
# vlm/splits/program_pool_ids.txt, drawn later and therefore not part of SPLITS_FINGERPRINT
PROGRAM_POOL_SHA256 = "bf699c946fa4162f9851b3b194e925a669401bb3bbd796536c7c4927c8b6830e"


def fetch() -> dict:
    root = data.data_root()
    files = sorted(p.name for p in (root / "data").glob("*.parquet"))
    return {"dataset": data.REPO_ID, "revision": data.REVISION, "folder": str(root), "parquet_files": len(files)}


def draw_program_pool() -> dict:
    train_ids = [str(i) for i in data.load_labels("train")["id_str"]]
    ids = data.draw_program_pool_ids(train_ids, data.read_val_ids())
    text = "\n".join(ids) + "\n"
    path = data.PROGRAM_POOL_IDS_FILE
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} exists and differs from the draw; it is not rewritten")
    path.write_text(text)
    return {"file": str(path.relative_to(path.parent.parent.parent)), "ids": len(ids), "sha256": data.program_pool_sha256()}


def check() -> dict:
    train_ids = [str(i) for i in data.load_labels("train")["id_str"]]
    test_ids = [str(i) for i in data.load_labels("test")["id_str"]]
    val_ids, subset_ids = data.read_val_ids(), data.read_test_subset_ids()
    pool_ids = data.read_program_pool_ids()
    out = {
        "dataset_revision": data.REVISION,
        "official_train": len(train_ids), "official_test": len(test_ids),
        "validation_pool": len(val_ids), "test_subset": len(subset_ids),
        "validation_pool_redrawn_identical": data.draw_val_ids(train_ids) == val_ids,
        "test_subset_redrawn_identical": data.draw_test_subset_ids(test_ids) == subset_ids,
        "validation_pool_in_official_test": len(set(val_ids) & set(test_ids)),
        "test_subset_outside_official_test": len(set(subset_ids) - set(test_ids)),
        "program_pool": len(pool_ids),
        "program_pool_redrawn_identical": data.draw_program_pool_ids(train_ids, val_ids) == pool_ids,
        "program_pool_in_validation_pool": len(set(pool_ids) & set(val_ids)),
        "program_pool_outside_official_train": len(set(pool_ids) - set(train_ids)),
        "program_pool_sha256": data.program_pool_sha256(), "program_pool_sha256_recorded": PROGRAM_POOL_SHA256,
        "splits_fingerprint": data.splits_fingerprint(), "splits_fingerprint_recorded": SPLITS_FINGERPRINT,
        "scorer_fingerprint": scorer_fingerprint(), "scorer_fingerprint_recorded": SCORER_FINGERPRINT,
    }
    out["ok"] = (out["validation_pool_redrawn_identical"] and out["test_subset_redrawn_identical"]
                 and out["validation_pool_in_official_test"] == 0 and out["test_subset_outside_official_test"] == 0
                 and out["splits_fingerprint"] == SPLITS_FINGERPRINT and out["scorer_fingerprint"] == SCORER_FINGERPRINT
                 and out["program_pool_redrawn_identical"] and out["program_pool_in_validation_pool"] == 0
                 and out["program_pool_outside_official_train"] == 0
                 and out["program_pool_sha256"] == PROGRAM_POOL_SHA256)
    return out


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "check"
    if action not in ("fetch", "check", "draw-program-pool"):
        sys.exit("usage: python -m vlm.prepare fetch|check|draw-program-pool")
    result = {"fetch": fetch, "check": check, "draw-program-pool": draw_program_pool}[action]()
    print(json.dumps(result, indent=1))
    sys.exit(0 if result.get("ok", True) else 1)
