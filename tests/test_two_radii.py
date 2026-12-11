"""Tests of the smaller identity radius for pairs of two Hubble rows (extra/manifest.py)."""

import numpy as np
import pytest

from extra import manifest

ARCSEC = 1.0 / 3600.0


def catalogue(entries):
    """entries: (key, published, gz2 list or "", ra offset in arcsec from 150 deg), all at dec = 0."""
    return {"key": [e[0] for e in entries], "set": [e[0].split(":")[0] for e in entries], "published": [e[1] for e in entries],
            "gz2": [e[2] for e in entries], "ra": np.array([150.0 + e[3] * ARCSEC for e in entries]), "dec": np.zeros(len(entries))}


@pytest.fixture
def two_radii(monkeypatch):
    monkeypatch.setattr(manifest, "IDENTITY_SPACE_ARCSEC", 0.5)
    monkeypatch.setattr(manifest, "EVAL_GROUPS", 0)


def groups_of(entries):
    done, measured = manifest.assign(catalogue(entries))
    return dict(zip(done["key"], done["group"])), measured, dict(zip(done["key"], done["split"]))


def test_space_rows_one_arcsec_apart_are_two_galaxies(two_radii):
    group, measured, _ = groups_of([("gz_candels:a", "train", "", 0.0), ("gz_candels:b", "train", "", 1.2),
                                    ("gz_hubble:c", "train", "", 5000.0), ("gz_hubble:d", "train", "", 5001.2)])
    assert len(set(group.values())) == 4
    assert set(measured["margin_arcsec"]) == {"identity", "identity_space", "buffer"}


def test_space_rows_closer_than_the_space_radius_are_one_galaxy(two_radii):
    group, _, _ = groups_of([("gz_candels:a", "train", "", 0.0), ("gz_hubble:b", "train", "", 0.2),
                             ("gz_hubble:c", "train", "", 900.0), ("gz_hubble:c2", "train", "", 900.0)])
    assert group["gz_hubble:b"] == "gz_candels:a" and group["gz_hubble:c2"] == "gz_hubble:c"


def test_a_ground_row_still_pairs_at_the_ground_radius(two_radii):
    group, _, _ = groups_of([("gz_desi:a", "train", "", 0.0), ("gz_hubble:b", "train", "", 2.0),
                             ("gz2:t", "train", "train", 700.0), ("gz_desi:u", "train", "", 702.5),
                             ("gz_desi:x", "train", "", 1500.0), ("gz_hubble:y", "train", "", 1503.5)])
    assert group["gz_hubble:b"] == "gz_desi:a" and group["gz_desi:u"] == "gz2:t"
    assert group["gz_hubble:y"] != group["gz_desi:x"]


def test_two_space_neighbours_are_chained_only_through_a_ground_row(two_radii):
    # two Hubble rows 2 arcsec apart, then with a ground-based row between them that is within 3 arcsec of both
    group, _, _ = groups_of([("gz_candels:a", "train", "", 0.0), ("gz_candels:b", "train", "", 2.0)])
    assert len(set(group.values())) == 2
    group, _, _ = groups_of([("gz_candels:a", "train", "", 0.0), ("gz_candels:b", "train", "", 2.0), ("gz_desi:m", "train", "", 1.0)])
    assert len(set(group.values())) == 1


def test_margin_of_the_space_radius_is_enforced(two_radii):
    with pytest.raises(ValueError):
        manifest.assign(catalogue([("gz_candels:a", "train", "", 0.0), ("gz_hubble:b", "train", "", 0.5 + 2e-4)]))
    with pytest.raises(ValueError):
        manifest.assign(catalogue([("gz_candels:a", "train", "", 0.0), ("gz_hubble:b", "train", "", 0.5 - 2e-4)]))
    # the ground radius does not apply to two Hubble rows
    manifest.assign(catalogue([("gz_candels:a", "train", "", 0.0), ("gz_hubble:b", "train", "", 3.0 + 2e-4)]))


def test_one_radius_when_the_space_radius_is_unset(monkeypatch):
    monkeypatch.setattr(manifest, "IDENTITY_SPACE_ARCSEC", None)
    monkeypatch.setattr(manifest, "EVAL_GROUPS", 0)
    group, measured, _ = groups_of([("gz_candels:a", "train", "", 0.0), ("gz_candels:b", "train", "", 1.2)])
    assert len(set(group.values())) == 1 and set(measured["margin_arcsec"]) == {"identity", "buffer"}


def test_row_order_does_not_matter_with_two_radii(two_radii):
    entries = [("gz_candels:a", "train", "", 0.0), ("gz_hubble:b", "test", "", 0.2), ("gz_desi:c", "train", "", 2.0),
               ("gz2:v", "train", "val", 400.0), ("gz_desi:w", "train", "", 400.5), ("gz_hubble:z", "train", "", 430.0),
               ("gz_candels:q", "train", "", 3000.0), ("gz_candels:r", "train", "", 3001.5)]
    first = manifest.assign(catalogue(entries))[0]
    again = manifest.assign(catalogue(entries[::-1]))[0]
    assert first["key"] == again["key"] and first["split"] == again["split"] and first["group"] == again["group"]
    assert manifest.fingerprints(first) == manifest.fingerprints(again)
    split = dict(zip(first["key"], first["split"]))
    assert split["gz_desi:w"] == "eval" and split["gz_hubble:z"] == "dropped" and split["gz_candels:a"] == "dropped"


def test_rows_at_exactly_the_same_coordinates_are_counted_per_set():
    rows = {"set": ["gz_hubble"] * 5 + ["gz_desi"] * 2 + ["gz_candels"] * 2,
            "published": ["train", "test", "train", "train", "test", "train", "train", "train", "test"],
            "ra": np.array([10.0, 10.0, 20.0, 20.0, 30.0, 40.0, 40.0, 50.0, float("nan")]),
            "dec": np.array([1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0])}
    out = {e["set"]: e for e in manifest.exact_duplicates(rows)}
    assert out["gz_hubble"] == {"set": "gz_hubble", "pairs": 2, "pairs_across_published_train_and_test": 1, "rows": 4}
    assert out["gz_desi"] == {"set": "gz_desi", "pairs": 1, "pairs_across_published_train_and_test": 0, "rows": 2}
    assert "gz_candels" not in out


def test_three_rows_at_one_place_are_three_pairs():
    rows = {"set": ["gz_hubble"] * 3, "published": ["train", "train", "test"],
            "ra": np.array([10.0, 10.0, 10.0]), "dec": np.array([1.0, 1.0, 1.0])}
    assert manifest.exact_duplicates(rows) == [{"set": "gz_hubble", "pairs": 3, "pairs_across_published_train_and_test": 2, "rows": 3}]


def test_ground_pairs_beyond_the_radius_are_counted_and_not_joined(monkeypatch):
    monkeypatch.setattr(manifest, "IDENTITY_SPACE_ARCSEC", 0.5)
    monkeypatch.setattr(manifest, "EVAL_GROUPS", 0)
    step = 1.0 / 3600.0
    # 4" from a test galaxy (dropped by the buffer), 8" (stays a published test row), 4.5" from a training galaxy
    # (trains), 2" (the same galaxy, not counted) and 12" (beyond the count)
    rows = [("gz2:t", "test", "test", 10.0, 0.0), ("gz_desi:a", "train", "", 10.0, 4.0 * step),
            ("gz2:u", "test", "test", 50.0, 0.0), ("gz_desi:b", "test", "", 50.0, 8.0 * step),
            ("gz2:v", "train", "train", 90.0, 0.0), ("gz_desi:c", "train", "", 90.0, 4.5 * step),
            ("gz2:w", "test", "test", 130.0, 0.0), ("gz_desi:d", "train", "", 130.0, 2.0 * step),
            ("gz2:x", "test", "test", 170.0, 0.0), ("gz_desi:e", "train", "", 170.0, 12.0 * step)]
    cat = {"key": [r[0] for r in rows], "set": [r[0].split(":")[0] for r in rows], "published": [r[1] for r in rows],
           "gz2": [r[2] for r in rows], "ra": np.array([r[3] for r in rows]), "dec": np.array([r[4] for r in rows])}
    done, _ = manifest.assign(cat)
    got = {(e["separation_arcsec"], e["gz2_row"], e["gz_desi_published"], e["gz_desi_split"]): e["pairs"]
           for e in manifest.ground_pairs_beyond(done)}
    assert got == {("3-5", "gz2_test", "train", "dropped"): 1, ("5-10", "gz2_test", "test", "test"): 1, ("3-5", "gz2_train", "train", "train"): 1}
    where = dict(zip(done["key"], zip(done["split"], done["note"])))
    assert where["gz_desi:a"][1].startswith("within 60") and where["gz_desi:b"] == ("test", "published test split")
    assert where["gz_desi:d"] == ("test", "twin_of_gz2_test") and where["gz_desi:e"][0] == "dropped"
