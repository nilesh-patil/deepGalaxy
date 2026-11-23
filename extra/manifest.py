"""One split of all rows of the four sets, by galaxy on the sky.

    python -m extra.manifest histogram    pairs per pair of sets by separation (to judge the identity radius)
    python -m extra.manifest build        write extra/splits/manifest.json and the id lists
    python -m extra.manifest check        build again and compare, exit status 1 and a diff if anything differs

The published splits of the four campaigns were drawn separately. Here every row goes to ``train``, ``eval``, ``test``
or ``dropped`` so that a held-out galaxy is not trained on under another id. The Galaxy Zoo 2 lists (``vlm/splits``)
are frozen, so a conflict moves the other row.

Two rows are the same galaxy within 3.0 arcsec if at least one image is ground-based (gz2, gz_desi), within 0.5 arcsec
if both are Hubble images (gz_hubble, gz_candels). Chains count (``extra/groups.py``). Ground-based positions of one
galaxy differ by a few arcsec, but the Hubble catalogues list separate objects one arcsec apart, which a radius of 3.0
would chain into "galaxies" of up to 18 rows.

Every other row, first rule that applies:

1. its group holds a gz2 test galaxy: ``test``
2. its group holds a gz2 validation galaxy: ``eval``
3. published test split: ``dropped`` if its group holds a gz2 training galaxy, else ``test``
4. published train split: ``dropped`` if its group holds a ``test`` row of rule 3, or if it is within ``BUFFER_ARCSEC``
   of a held-out gz2 galaxy, which its picture could show. Then ``eval`` if the draw picks its group, else ``train``

Rows without a position are ``dropped``. For each set in ``EXTRA`` the draw ranks the groups that have a row in it,
are all ``train`` and hold no gz2 row by ``sha256(SALT + "\\t" + group_key)`` and takes the first ``EVAL_GROUPS``.
Nothing in this project reads the eval and test rows of the other campaigns.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import coords, crossmatch, groups

IDENTITY_ARCSEC = 3.0         # a pair with at least one ground-based row
IDENTITY_SPACE_ARCSEC = 0.5   # a pair of two Hubble rows (None: use the radius above for these too)
BEYOND_ARCSEC = 10.0          # ground-based pairs from the identity radius up to here are counted, not joined
SPACE_SETS = ("gz_hubble", "gz_candels")
BUFFER_ARCSEC = 60.0
MARGIN_ARCSEC = 0.001
assert crossmatch.BAND_ARCSEC >= 2 * MARGIN_ARCSEC   # pairs just outside a radius must be candidates too
EVAL_GROUPS = 2000
SALT = "galaxy eval draw, first and only"
EXTRA = ("gz_desi", "gz_hubble", "gz_candels")
BINS = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 60.0)
SPLITS = Path(__file__).resolve().parent / "splits"
LISTED = ("eval", "test", "dropped")   # train is the complement
GZ2_FINGERPRINT = "81f1a89d728db5ab"
GZ2_COUNTS = {"train": 170_377, "val": 2_000, "test": 18_797}


def sort_rows(rows: dict) -> dict:
    """Rows in the byte order of their keys. A repeated key is an error."""
    order = sorted(range(len(rows["key"])), key=lambda n: rows["key"][n].encode("utf-8"))
    out = {name: [values[n] for n in order] if isinstance(values, list) else np.asarray(values)[order] for name, values in rows.items()}
    if any(a == b for a, b in zip(out["key"], out["key"][1:])):
        raise ValueError("a key appears twice")
    return out


def separation_histogram(rows: dict) -> dict:
    """Pairs closer than the last bin edge, per pair of sets and bin of separation."""
    located = np.flatnonzero(~coords.missing(rows["ra"], rows["dec"]))
    points = coords.unit(rows["ra"][located], rows["dec"][located])
    i, j, sep, _ = crossmatch.pairs_within(points, None, BINS[-1])
    names = np.array(rows["set"], dtype=object)[located]
    which = np.digitize(sep, BINS[1:], right=True)   # bin b is BINS[b] < separation <= BINS[b + 1], 0 is in the first
    out: dict = {}
    for a, b, w in zip(names[i].tolist(), names[j].tolist(), which.tolist()):
        pair = "|".join(sorted((a, b)))
        out.setdefault(pair, [0] * (len(BINS) - 1))[w] += 1
    labels = [f"{BINS[n]:g}-{BINS[n + 1]:g}" for n in range(len(BINS) - 1)]
    return {pair: dict(zip(labels, counts)) for pair, counts in sorted(out.items())}


def identity_pairs(points: np.ndarray, sets_: list) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pairs of rows that are the same galaxy (row numbers into ``points``), and the margin of each radius."""
    if IDENTITY_SPACE_ARCSEC is None:
        i, j, _, margin = crossmatch.pairs_within(points, None, IDENTITY_ARCSEC)
        return i, j, {"identity": margin}
    space = np.array([s in SPACE_SETS for s in sets_], dtype=bool)
    g, s = np.flatnonzero(~space), np.flatnonzero(space)
    gi, gj, _, m1 = crossmatch.pairs_within(points[g], None, IDENTITY_ARCSEC)          # both ground-based
    ci, cj, _, m2 = crossmatch.pairs_within(points[g], points[s], IDENTITY_ARCSEC)     # one of each
    si, sj, _, m3 = crossmatch.pairs_within(points[s], None, IDENTITY_SPACE_ARCSEC)    # both Hubble
    i, j = np.concatenate([g[gi], g[ci], s[si]]), np.concatenate([g[gj], s[cj], s[sj]])
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    order = np.lexsort((hi, lo))
    return lo[order], hi[order], {"identity": min(m1, m2), "identity_space": m3}


def assign(rows: dict) -> tuple[dict, dict]:
    """The rows with split, note and group key, and what was measured on the way.

    ``rows``: ``key``, ``set``, ``published`` ("train" / "test"), ``ra``, ``dec`` and ``gz2`` (the frozen list of a
    gz2 row, "train" / "val" / "test", else ""), in any order."""
    rows = sort_rows(rows)
    n = len(rows["key"])
    keys, sets_, published, frozen = rows["key"], rows["set"], rows["published"], rows["gz2"]
    lost = coords.missing(rows["ra"], rows["dec"])
    if any(lost[k] and frozen[k] for k in range(n)):
        raise ValueError("a Galaxy Zoo 2 row has no position")
    located = np.flatnonzero(~lost)
    points = coords.unit(rows["ra"][located], rows["dec"][located])

    i, j, margins = identity_pairs(points, [sets_[k] for k in located])
    group = groups.group_keys(keys, located[i], located[j])
    large = groups.too_large(group, keys)
    if large:
        raise ValueError(f"{len(large)} groups have more than {groups.MAX_GROUP} rows: {json.dumps(large)[:2000]}")
    members: dict[str, list[int]] = {}
    for k, g in enumerate(group):
        members.setdefault(g, []).append(k)
    holds = {g: {frozen[k] for k in m if frozen[k]} for g, m in members.items()}

    held_out = np.array([k for k in range(n) if frozen[k] in ("val", "test")], dtype=np.int64)
    extra_train = np.array([k for k in range(n) if not frozen[k] and published[k] == "train" and not lost[k]], dtype=np.int64)
    position = np.full(n, -1, np.int64)
    position[located] = np.arange(len(located))
    near, _, _, buffer_margin = crossmatch.pairs_within(points[position[extra_train]], points[position[held_out]], BUFFER_ARCSEC)
    in_buffer = set(extra_train[np.unique(near)].tolist())
    margins["buffer"] = buffer_margin
    for name, margin in margins.items():
        if margin < MARGIN_ARCSEC:
            raise ValueError(f"a pair lies {margin:.2e} arcsec from the {name} radius; the build refuses to decide it")

    split, note = [""] * n, [""] * n
    for k in range(n):   # the frozen lists, and rules 1 to 3
        if frozen[k]:
            split[k], note[k] = {"train": "train", "val": "eval", "test": "test"}[frozen[k]], f"gz2_{frozen[k]}"
        elif lost[k]:
            split[k], note[k] = "dropped", "no usable position"
        elif "test" in holds[group[k]]:
            split[k], note[k] = "test", "twin_of_gz2_test"
        elif "val" in holds[group[k]]:
            split[k], note[k] = "eval", "twin_of_gz2_val"
        elif published[k] == "test":
            if "train" in holds[group[k]]:
                split[k], note[k] = "dropped", "twin of a gz2 training galaxy in a published test split"
            else:
                split[k], note[k] = "test", "published test split"
    by_rule_3 = {g for g, m in members.items() if any(note[k] == "published test split" for k in m)}
    for k in range(n):   # rule 4, before the eval draw
        if split[k]:
            continue
        if group[k] in by_rule_3:
            split[k], note[k] = "dropped", "same galaxy in a test split"
        elif k in in_buffer:
            split[k], note[k] = "dropped", f"within {BUFFER_ARCSEC:g} arcsec of a held-out gz2 galaxy"
        else:
            split[k], note[k] = "train", "published train split"
    for name in EXTRA:   # the eval draw
        free = [g for g, m in members.items() if not holds[g] and all(split[k] == "train" for k in m) and any(sets_[k] == name for k in m)]
        free.sort(key=lambda g: (hashlib.sha256((SALT + "\t" + g).encode("utf-8")).hexdigest(), g.encode("utf-8")))
        for g in free[:EVAL_GROUPS]:
            for k in members[g]:
                split[k], note[k] = "eval", f"eval draw of {name}"

    sizes = groups.size_histogram(group)
    measured = {"margin_arcsec": margins,
                "group_sizes": sizes, "largest_group_rows": max(int(s) for s in sizes),
                "identity_pairs": int(len(i)), "rows_without_position": int(lost.sum())}
    return dict(rows, split=split, note=note, group=group), measured


def exact_duplicates(rows: dict) -> list[dict]:
    """Rows of one set at identical coordinates: per set, the pairs and how many straddle the published splits."""
    places: dict = {}
    for name, split, ra, dec in zip(rows["set"], rows["published"], rows["ra"].tolist(), rows["dec"].tolist()):
        if ra == ra and dec == dec:
            places.setdefault((name, ra, dec), []).append(split)
    out: dict = {}
    for (name, _, _), splits in places.items():
        if len(splits) > 1:
            train, test = splits.count("train"), splits.count("test")
            entry = out.setdefault(name, {"set": name, "pairs": 0, "pairs_across_published_train_and_test": 0, "rows": 0})
            entry["pairs"] += len(splits) * (len(splits) - 1) // 2
            entry["pairs_across_published_train_and_test"] += train * test
            entry["rows"] += len(splits)
    return [out[name] for name in sorted(out)]


def ground_pairs_beyond(done: dict) -> list[dict]:
    """Pairs of a gz2 and a gz_desi row between the identity radius and ``BEYOND_ARCSEC``, by separation and split.

    Often one large galaxy centred differently. They are not joined, but the buffer drops a training row next to a
    held-out galaxy."""
    names = np.array(done["set"], dtype=object)
    a, b = np.flatnonzero(names == "gz2"), np.flatnonzero(names == "gz_desi")
    b = b[~coords.missing(done["ra"][b], done["dec"][b])]
    i, j, sep, _ = crossmatch.pairs_within(coords.unit(done["ra"][a], done["dec"][a]), coords.unit(done["ra"][b], done["dec"][b]), BEYOND_ARCSEC)
    count: Counter = Counter()
    for x, y, s in zip(a[i].tolist(), b[j].tolist(), sep.tolist()):
        if s > IDENTITY_ARCSEC:
            band = f"{IDENTITY_ARCSEC:g}-5" if s <= 5.0 else f"5-{BEYOND_ARCSEC:g}"
            count[(band, done["note"][x], done["published"][y], done["split"][y], done["note"][y])] += 1
    return [{"separation_arcsec": k[0], "gz2_row": k[1], "gz_desi_published": k[2], "gz_desi_split": k[3], "gz_desi_note": k[4], "pairs": n}
            for k, n in sorted(count.items())]


def fingerprint(lines) -> str:
    return hashlib.sha256("".join(sorted(lines, key=lambda s: s.encode("utf-8"))).encode("utf-8")).hexdigest()


def fingerprints(done: dict) -> dict:
    lines = [f"{k}\t{s}\t{g}\n" for k, s, g in zip(done["key"], done["split"], done["group"])]
    out = {"all": fingerprint(lines), "split": {}, "set": {}}
    for name in ("train",) + LISTED:
        out["split"][name] = fingerprint(l for l, s in zip(lines, done["split"]) if s == name)
    for name in sorted(set(done["set"])):
        out["set"][name] = fingerprint(l for l, s in zip(lines, done["set"]) if s == name)
    return out


def counts(done: dict) -> dict:
    """Rows per set, split and note, and how the sets overlap."""
    table = Counter(zip(done["set"], done["published"], done["split"], done["note"]))
    members: dict[str, list[int]] = {}
    for k, g in enumerate(done["group"]):
        members.setdefault(g, []).append(k)
    twins: Counter = Counter()        # galaxies of each gz2 list that have a row in another set
    for g, m in members.items():
        lists = {done["gz2"][k] for k in m if done["gz2"][k]}
        places = {(done["set"][k], done["published"][k]) for k in m if not done["gz2"][k]}
        for l in lists:
            for s, p in places:
                twins[(l, s, p)] += sum(done["gz2"][k] == l for k in m)
    return {"rows": [{"set": s, "published": p, "split": x, "note": r, "rows": c} for (s, p, x, r), c in sorted(table.items())],
            "gz2_galaxies_with_a_twin": [{"gz2_list": l, "set": s, "published": p, "galaxies": c} for (l, s, p), c in sorted(twins.items())],
            "split_totals": dict(sorted(Counter(done["split"]).items())),
            "train_rows_per_set": dict(sorted(Counter(s for s, x in zip(done["set"], done["split"]) if x == "train").items()))}


def catalogue() -> tuple[dict, dict]:
    """Every row of the four sets, both published splits, from the files on disk, and the pins of those files."""
    from vlm import data

    from . import sets

    if data.splits_fingerprint() != GZ2_FINGERPRINT:
        raise RuntimeError("the Galaxy Zoo 2 split files are not the recorded ones")
    pool = set(data.read_val_ids())
    rows = {"key": [], "set": [], "published": [], "gz2": [], "ra": [], "dec": []}
    for name in sets.ALL:
        for split in ("train", "test"):
            keys, ra, dec = coords.read(name, split, sets.parquet_files(name, split))
            rows["key"] += keys
            rows["set"] += [name] * len(keys)
            rows["published"] += [split] * len(keys)
            if name == "gz2":
                rows["gz2"] += ["test" if split == "test" else ("val" if k[len("gz2:"):] in pool else "train") for k in keys]
            else:
                rows["gz2"] += [""] * len(keys)
            rows["ra"].append(ra); rows["dec"].append(dec)
    rows["ra"], rows["dec"] = np.concatenate(rows["ra"]), np.concatenate(rows["dec"])
    got = Counter(r for r in rows["gz2"] if r)
    if dict(got) != GZ2_COUNTS:
        raise RuntimeError(f"Galaxy Zoo 2 lists have {dict(got)}, expected {GZ2_COUNTS}")
    return rows, {name: sets.pins(name) for name in sets.ALL}


def build() -> tuple[dict, dict[str, list[str]]]:
    rows, pins = catalogue()
    done, measured = assign(rows)
    manifest = {"identity_arcsec": IDENTITY_ARCSEC, "identity_space_arcsec": IDENTITY_SPACE_ARCSEC, "space_sets": list(SPACE_SETS),
                "buffer_arcsec": BUFFER_ARCSEC, "margin_arcsec_required": MARGIN_ARCSEC,
                "eval_groups_per_set": EVAL_GROUPS, "eval_salt": SALT, "gz2_splits_fingerprint": GZ2_FINGERPRINT,
                "sets": pins, "rows": len(done["key"]), **measured, "counts": counts(done),
                "rows_at_exactly_the_same_coordinates": exact_duplicates(rows),
                "gz2_gz_desi_pairs_beyond_the_identity_radius": ground_pairs_beyond(done),
                "pairs_by_separation_arcsec": separation_histogram(rows), "fingerprints": fingerprints(done)}
    lists = {name: [f"{k}\t{r}\n" for k, s, r in zip(done["key"], done["split"], done["note"]) if s == name] for name in LISTED}
    return manifest, lists


def listed(name: str) -> dict[str, str]:
    """key -> note of one of the written lists (eval, test, dropped)."""
    return dict(line.rstrip("\n").split("\t") for line in (SPLITS / f"{name}.txt").read_text(encoding="utf-8").splitlines() if line)


def recorded() -> dict:
    return json.loads((SPLITS / "manifest.json").read_text())


def train_ids(set_name: str, published_ids: list[str]) -> list[str]:
    """The ids of a set's published train split that the manifest leaves in ``train``, in the order given."""
    out_of_train = set()
    for name in LISTED:
        out_of_train |= {k for k in listed(name) if k.startswith(set_name + ":")}
    return [i for i in published_ids if coords.key_of(set_name, i) not in out_of_train]


def main(argv: list[str]) -> int:
    action = argv[0] if argv else "check"
    if action == "histogram":
        rows, _ = catalogue()
        print(json.dumps(separation_histogram(rows), indent=1))
        return 0
    manifest, lists = build()
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    if action == "build":
        SPLITS.mkdir(exist_ok=True)
        (SPLITS / "manifest.json").write_text(text)
        for name, lines in lists.items():
            (SPLITS / f"{name}.txt").write_text("".join(lines), encoding="utf-8")
        print(json.dumps({"written": str(SPLITS.relative_to(SPLITS.parent.parent)), "fingerprint": manifest["fingerprints"]["all"],
                          "splits": manifest["counts"]["split_totals"], "list_bytes": sum(len("".join(l).encode()) for l in lists.values())}))
        return 0
    if action != "check":
        print("usage: python -m extra.manifest histogram | build | check")
        return 2
    import difflib

    problems = []
    old = (SPLITS / "manifest.json").read_text() if (SPLITS / "manifest.json").exists() else ""
    if old != text:
        problems += list(difflib.unified_diff(old.splitlines(), text.splitlines(), "recorded manifest.json", "built now", lineterm="", n=1))[:80]
    for name, lines in lists.items():
        path = SPLITS / f"{name}.txt"
        before = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
        if before != lines:
            problems += list(difflib.unified_diff(before, lines, f"recorded {name}.txt", "built now", lineterm="", n=0))[:40]
    print("\n".join(problems) if problems else json.dumps({"ok": True, "fingerprint": manifest["fingerprints"]["all"]}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
