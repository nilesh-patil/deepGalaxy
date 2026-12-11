"""Tests of the sky-position split of the extra catalogues (extra/coords, crossmatch, groups, manifest).

The catalogues are made up. Separations are laid out along a meridian or the equator, where they equal the difference in
dec or ra, and the groups of a test are tens of degrees apart.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from extra import coords, crossmatch, groups, manifest

ARCSEC_RAD = math.pi / (180.0 * 3600.0)
SALT = "galaxy eval draw, first and only"


# helpers


def catalogue(rows):
    """rows: (key, published, gz2, ra, dec) -> the column dict assign() takes."""
    return {"key": [r[0] for r in rows], "set": [r[0].split(":", 1)[0] for r in rows],
            "published": [r[1] for r in rows], "gz2": [r[2] for r in rows],
            "ra": np.array([r[3] for r in rows], np.float64), "dec": np.array([r[4] for r in rows], np.float64)}


def north(ra, dec, arcsec):
    return ra, dec + arcsec / 3600.0


@pytest.fixture
def run(monkeypatch):
    """assign() with a given number of eval groups per set, as key -> (split, note, group)."""
    def go(rows, eval_groups=0, full=False):
        monkeypatch.setattr(manifest, "EVAL_GROUPS", eval_groups)
        done, measured = manifest.assign(catalogue(rows))
        out = {k: (s, n, g) for k, s, n, g in zip(done["key"], done["split"], done["note"], done["group"])}
        return (out, done, measured) if full else out
    return go


def my_unit(ra, dec):
    ra, dec = np.radians(np.asarray(ra, np.float64)), np.radians(np.asarray(dec, np.float64))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def great_circle_arcsec(a, b):
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    return np.arctan2(cross, np.sum(a * b, axis=-1)) / ARCSEC_RAD


def my_fingerprint(lines):
    return hashlib.sha256("".join(sorted(lines)).encode("utf-8")).hexdigest()


# keys


def test_key_is_set_colon_stripped_nfc_id():
    assert coords.key_of("gz_desi", "  123 ") == "gz_desi:123"
    assert coords.key_of("gz_desi", 123) == "gz_desi:123"
    decomposed = "éx"            # e + combining acute
    assert coords.key_of("gz_hubble", decomposed) == "gz_hubble:éx"
    assert coords.key_of("gz_hubble", decomposed) == coords.key_of("gz_hubble", "éx")


@pytest.mark.parametrize("bad", ["a\tb", "a\nb", "\t", "\n", "x\ty\nz"])
def test_key_with_tab_or_newline_raises(bad):
    with pytest.raises(ValueError):
        coords.key_of("gz_desi", bad)


def test_same_id_in_two_sets_are_two_rows(run):
    rows = [("gz2:7", "train", "test", 10.0, 10.0),
            ("gz_desi:7", "train", "", 60.0, 10.0),
            ("gz_hubble:7", "test", "", 110.0, 10.0),
            ("gz_candels:7", "train", "", 160.0, 10.0)]
    out, done, _ = run(rows, full=True)
    assert len(done["key"]) == 4 and len(set(done["key"])) == 4
    assert {k: v[2] for k, v in out.items()} == {k: k for k in out}
    assert out["gz2:7"][0] == "test"
    assert out["gz_desi:7"][0] == "train"       # not a twin of gz2:7
    assert out["gz_hubble:7"][0] == "test"
    assert out["gz_candels:7"][0] == "train"
    fp = manifest.fingerprints(done)
    assert len(set(fp["set"].values())) == 4


# missing positions


@pytest.mark.parametrize("ra,dec", [(float("nan"), 10.0), (10.0, float("nan")), (0.0, 0.0), (-0.0, 0.0), (0.0, -0.0)])
def test_missing_position_is_unusable(run, ra, dec):
    gz2_ra, gz2_dec = (0.0, 0.0001) if (ra == 0.0 and dec == 0.0) else (10.0, 10.0001)  # 0.36" away
    rows = [("gz2:1", "test", "test", gz2_ra, gz2_dec),
            ("gz_desi:lost", "train", "", ra, dec),
            ("gz_desi:lost2", "test", "", ra, dec),
            ("gz_hubble:lost", "train", "", ra, dec)]
    out = run(rows, eval_groups=100)
    for k in ("gz_desi:lost", "gz_desi:lost2", "gz_hubble:lost"):
        split, _, group = out[k]
        assert split not in ("train", "eval", "test"), (k, out[k])
        assert group == k
    assert out["gz2:1"][2] == "gz2:1"


def test_ra_zero_alone_is_not_missing(run):
    rows = [("gz2:1", "test", "test", 0.0, 5.0), ("gz_desi:1", "train", "", 0.0, 5.0 + 1 / 3600)]
    out = run(rows)
    assert out["gz_desi:1"][:2] == ("test", "twin_of_gz2_test")


# identity groups


def test_chain_is_one_group_named_by_smallest_key(run):
    ra, dec = 40.0, -20.0
    # B, ground-based, so both links use the 3.0" radius
    rows = [("gz_desi:z", "train", "", *north(ra, dec, 2.5)),
            ("gz_hubble:b", "train", "", ra, dec),                     # A
            ("gz_candels:a", "train", "", *north(ra, dec, 5.0))]      # C, 5" from A and 2.5" from B
    out = run(rows)
    assert {v[2] for v in out.values()} == {"gz_candels:a"}


def test_group_key_is_smallest_key_not_row_number(run):
    ra, dec = 40.0, -20.0
    rows = [("gz_hubble:9", "train", "", ra, dec), ("gz_desi:99", "train", "", *north(ra, dec, 1.0)),
            ("gz_candels:999", "train", "", *north(ra, dec, 2.0))]
    for perm in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
        out = run([rows[p] for p in perm])
        assert {v[2] for v in out.values()} == {"gz_candels:999"}


@pytest.mark.parametrize("sep,same", [(2.9, True), (3.1, False), (0.0, True)])
def test_identity_radius(run, sep, same):
    rows = [("gz_desi:1", "train", "", 100.0, 30.0), ("gz_hubble:1", "train", "", *north(100.0, 30.0, sep))]
    out = run(rows)
    assert (out["gz_desi:1"][2] == out["gz_hubble:1"][2]) is same


def test_pairs_inside_one_set_and_across_published_splits(run):
    # pairs inside one set: both train, test and train, inside gz2
    rows = [("gz_desi:a", "train", "", 10.0, 0.5), ("gz_desi:b", "train", "", *north(10.0, 0.5, 1.0)),
            ("gz_desi:c", "test", "", 60.0, 0.5), ("gz_desi:d", "train", "", *north(60.0, 0.5, 1.0)),
            ("gz2:t", "train", "train", 110.0, 0.5), ("gz2:u", "test", "test", *north(110.0, 0.5, 1.0))]
    out = run(rows)
    assert out["gz_desi:a"][2] == out["gz_desi:b"][2] == "gz_desi:a"
    assert out["gz_desi:c"][2] == out["gz_desi:d"][2] == "gz_desi:c"
    assert out["gz_desi:c"][0] == "test" and out["gz_desi:d"][0] == "dropped"
    assert out["gz2:t"][2] == out["gz2:u"][2] == "gz2:t"
    assert out["gz2:t"][0] == "train" and out["gz2:u"][0] == "test"   # gz2 lists stay frozen inside one group


# large groups


def test_group_of_eight_is_allowed(run):
    rows = [(f"gz_desi:{n}", "train", "", *north(200.0, 10.0, 0.1 * n)) for n in range(8)]
    out = run(rows)
    assert {v[2] for v in out.values()} == {"gz_desi:0"}


def test_group_of_nine_stops_the_build_and_names_it(run):
    rows = [(f"gz_desi:{n}", "train", "", *north(200.0, 10.0, 0.1 * n)) for n in range(9)]
    rows.append(("gz_hubble:x", "train", "", 20.0, 10.0))
    with pytest.raises(Exception) as e:
        run(rows)
    assert "gz_desi:0" in str(e.value)


def test_chain_of_nine_stops_the_build(run):
    # links of 2", ends 16" apart
    rows = [(f"gz_desi:{n}", "train", "", *north(200.0, 10.0, 2.0 * n)) for n in range(9)]
    with pytest.raises(Exception) as e:
        run(rows)
    assert "gz_desi:0" in str(e.value)


def test_nine_hubble_rows_two_arcsec_apart_are_nine_galaxies(run):
    # two Hubble rows pair within 0.5"
    rows = [(f"gz_hubble:{n}", "train", "", *north(200.0, 10.0, 2.0 * n)) for n in range(9)]
    assert len({v[2] for v in run(rows).values()}) == 9
    close = [(f"gz_candels:{n}", "train", "", *north(200.0, 10.0, 0.4 * n)) for n in range(9)]
    with pytest.raises(Exception) as e:
        run(close)
    assert "gz_candels:0" in str(e.value)


# buffer


@pytest.mark.parametrize("held", ["val", "test"])
def test_buffer_drops_extra_train_near_held_out(run, held):
    ra, dec = 150.0, 20.0
    rows = [("gz2:h", "train" if held == "val" else "test", held, ra, dec),
            ("gz_desi:in", "train", "", *north(ra, dec, 59.0)),
            ("gz_desi:out", "train", "", *north(ra, dec, -61.0))]
    out = run(rows)
    assert out["gz_desi:in"][0] == "dropped"
    assert "60" in out["gz_desi:in"][1]
    assert out["gz_desi:out"][0] == "train"


def test_buffer_ignores_gz2_train(run):
    rows = [("gz2:r", "train", "train", 150.0, 20.0), ("gz_desi:in", "train", "", *north(150.0, 20.0, 30.0))]
    assert run(rows)["gz_desi:in"][0] == "train"


def test_buffer_does_not_chain(run):
    ra, dec = 150.0, 20.0
    rows = [("gz2:v", "train", "val", ra, dec),
            ("gz_desi:a", "train", "", *north(ra, dec, 50.0)),
            ("gz_hubble:b", "train", "", *north(ra, dec, 100.0))]   # 50" from a, 100" from the held-out galaxy
    out = run(rows)
    assert out["gz_desi:a"][0] == "dropped"
    assert out["gz_hubble:b"][0] == "train"


def test_buffer_is_one_way(run):
    ra, dec = 150.0, 20.0
    rows = [("gz2:v", "train", "val", ra, dec),
            ("gz2:t", "test", "test", *north(ra, dec, 30.0)),         # gz2 test 30" from gz2 val
            ("gz2:r", "train", "train", *north(ra, dec, -30.0)),       # gz2 train 30" from gz2 val
            ("gz_hubble:p", "test", "", *north(ra, dec, 15.0))]        # published test row near both
    out = run(rows)
    assert out["gz2:v"][0] == "eval" and out["gz2:t"][0] == "test" and out["gz2:r"][0] == "train"
    assert out["gz_hubble:p"][0] == "test"


def test_buffer_never_moves_a_row(run):
    rows = [("gz2:v", "train", "val", 150.0, 20.0), ("gz2:t", "test", "test", 150.0, 40.0),
            ("gz_desi:a", "train", "", *north(150.0, 20.0, 40.0)), ("gz_desi:b", "train", "", *north(150.0, 40.0, 40.0))]
    out = run(rows, eval_groups=100)
    assert out["gz_desi:a"][0] == "dropped" and out["gz_desi:b"][0] == "dropped"


# frozen gz2 lists


def test_gz2_lists_are_frozen_whatever_is_near(run):
    ra, dec = 250.0, -10.0
    # an extra row 1" from a gz2 row of each list, and a gz2 training row 20" from the validation row
    rows = [("gz2:r", "train", "train", ra, dec), ("gz_desi:p", "test", "", *north(ra, dec, 1.0)),
            ("gz2:v", "train", "val", 250.0, 30.0), ("gz_hubble:p", "test", "", *north(250.0, 30.0, 1.0)),
            ("gz2:t", "test", "test", 250.0, 60.0), ("gz_candels:q", "train", "", *north(250.0, 60.0, 1.0)),
            ("gz2:r2", "train", "train", *north(250.0, 30.0, 20.0))]
    out = run(rows, eval_groups=100)
    assert out["gz2:r"][0] == "train" and out["gz2:v"][0] == "eval" and out["gz2:t"][0] == "test"
    assert out["gz2:r2"][0] == "train"


# rules 1 to 4 for the extra rows


def test_rule1_twin_of_gz2_test(run):
    ra, dec = 30.0, 10.0
    rows = [("gz2:t", "test", "test", ra, dec),
            ("gz_desi:tr", "train", "", *north(ra, dec, 1.0)), ("gz_hubble:te", "test", "", *north(ra, dec, -1.0))]
    out = run(rows)
    assert out["gz_desi:tr"][:2] == ("test", "twin_of_gz2_test")
    assert out["gz_hubble:te"][:2] == ("test", "twin_of_gz2_test")


def test_rule1_before_rule2(run):
    ra, dec = 30.0, 10.0
    rows = [("gz2:t", "test", "test", ra, dec), ("gz2:v", "train", "val", *north(ra, dec, 1.0)),
            ("gz_desi:tr", "train", "", *north(ra, dec, 2.0)), ("gz_hubble:te", "test", "", *north(ra, dec, -0.5))]
    out = run(rows)
    assert out["gz_desi:tr"][:2] == ("test", "twin_of_gz2_test")
    assert out["gz_hubble:te"][:2] == ("test", "twin_of_gz2_test")
    assert out["gz2:v"][0] == "eval" and out["gz2:t"][0] == "test"


def test_rule2_twin_of_gz2_val(run):
    ra, dec = 30.0, 10.0
    rows = [("gz2:v", "train", "val", ra, dec),
            ("gz_desi:tr", "train", "", *north(ra, dec, 1.0)), ("gz_hubble:te", "test", "", *north(ra, dec, -1.0))]
    out = run(rows)
    assert out["gz_desi:tr"][:2] == ("eval", "twin_of_gz2_val")
    assert out["gz_hubble:te"][:2] == ("eval", "twin_of_gz2_val")   # rule 2 comes before the published test split


def test_rule3_published_test(run):
    rows = [("gz_hubble:te", "test", "", 30.0, 10.0)]
    assert run(rows)["gz_hubble:te"][0] == "test"


def test_rule3_published_test_twin_of_gz2_train_is_dropped(run):
    ra, dec = 30.0, 10.0
    rows = [("gz2:r", "train", "train", ra, dec),
            ("gz_hubble:te", "test", "", *north(ra, dec, 1.0)),
            ("gz_desi:tr", "train", "", *north(ra, dec, -1.0))]    # published train of another set, same group
    out = run(rows, eval_groups=100)
    assert out["gz_hubble:te"][:2] == ("dropped", "twin of a gz2 training galaxy in a published test split")
    assert out["gz2:r"][0] == "train"
    # no test row in its group and no held-out galaxy nearby, so train. The dropped row keeps the group out of the draw
    assert out["gz_desi:tr"][0] == "train"


def test_rule4_same_galaxy_as_a_test_row_is_dropped(run):
    ra, dec = 30.0, 10.0
    rows = [("gz_hubble:te", "test", "", ra, dec), ("gz_desi:tr", "train", "", *north(ra, dec, 1.0))]
    out = run(rows, eval_groups=100)
    assert out["gz_hubble:te"][0] == "test"
    assert out["gz_desi:tr"][:2] == ("dropped", "same galaxy in a test split")


def test_rule4_test_twin_before_buffer(run):
    ra, dec = 30.0, 10.0
    rows = [("gz2:v", "train", "val", ra, dec),
            ("gz_hubble:te", "test", "", *north(ra, dec, 40.0)), ("gz_desi:tr", "train", "", *north(ra, dec, 41.0))]
    out = run(rows)
    assert out["gz_hubble:te"][0] == "test"
    assert out["gz_desi:tr"][:2] == ("dropped", "same galaxy in a test split")


def test_rule4_buffer_before_draw_and_draw_before_train(run):
    ra, dec = 30.0, 10.0
    rows = [("gz2:v", "train", "val", ra, dec), ("gz_desi:near", "train", "", *north(ra, dec, 30.0)),
            ("gz_desi:far", "train", "", 90.0, 10.0)]
    out = run(rows, eval_groups=100)
    assert out["gz_desi:near"][0] == "dropped"
    assert out["gz_desi:far"][0] == "eval"
    out = run(rows, eval_groups=0)
    assert out["gz_desi:far"][0] == "train"


def test_rule4_group_with_dropped_row_is_not_drawn(run):
    # one galaxy, two train rows: one inside the buffer, its twin 1" further out
    ra, dec = 30.0, 10.0
    rows = [("gz2:v", "train", "val", ra, dec), ("gz_desi:in", "train", "", *north(ra, dec, 59.5)),
            ("gz_hubble:out", "train", "", *north(ra, dec, 60.5))]
    out = run(rows, eval_groups=100)
    assert out["gz_desi:in"][0] == "dropped"
    assert out["gz_hubble:out"][0] == "train"


def test_every_extra_row_gets_one_of_four_splits(run):
    rows = [("gz_desi:1", "train", "", 10.0, 0.0), ("gz_hubble:1", "test", "", 50.0, 0.0),
            ("gz_candels:1", "train", "", float("nan"), 0.0), ("gz2:1", "train", "train", 90.0, 0.0)]
    out = run(rows, eval_groups=1)
    assert {v[0] for v in out.values()} <= {"train", "eval", "test", "dropped"}


# eval draw


def test_salt_is_the_recorded_one():
    assert manifest.SALT == SALT
    assert manifest.EXTRA == ("gz_desi", "gz_hubble", "gz_candels")


def test_eval_draw_matches_hand_computed_keys(run):
    # sha256(SALT + "\t" + group_key), computed separately, first two per set:
    #   gz_desi:    d4 0518..., d3 18e3...     (then dx 4908..., gz2:g1 5419...)
    #   gz_hubble:  h3 1ed9..., dx 4908...     (the group of gz_desi:dx and gz_hubble:hx)
    #   gz_candels: c3 2a30..., c1 4b60...     (then cz f799...)
    singles = ([f"gz_desi:d{i}" for i in range(1, 7)] + [f"gz_hubble:h{i}" for i in range(1, 5)]
               + [f"gz_candels:c{i}" for i in range(1, 4)])
    rows = [(k, "train", "", 10.0 + 20.0 * n, 15.0) for n, k in enumerate(singles)]
    rows += [("gz_desi:dx", "train", "", 5.0, -40.0), ("gz_hubble:hx", "train", "", *north(5.0, -40.0, 1.0)),
             ("gz2:g1", "train", "train", 65.0, -40.0), ("gz_desi:dy", "train", "", *north(65.0, -40.0, 1.0)),
             # cz and hz are both Hubble rows, so within the 0.5" radius
             ("gz_candels:cz", "train", "", 125.0, -40.0), ("gz_hubble:hz", "train", "", *north(125.0, -40.0, 0.3))]
    out = run(rows, eval_groups=2)
    expected_eval = {"gz_desi:d4", "gz_desi:d3", "gz_hubble:h3", "gz_desi:dx", "gz_hubble:hx",
                     "gz_candels:c3", "gz_candels:c1"}
    assert {k for k, v in out.items() if v[0] == "eval"} == expected_eval
    assert {k for k, v in out.items() if v[0] == "train"} == set(out) - expected_eval


def test_eval_draw_never_moves_gz2_train(run):
    rows = []
    for n in range(10):
        rows += [(f"gz2:{n}", "train", "train", 10.0 + 30.0 * n, 0.0),
                 (f"gz_desi:{n}", "train", "", *north(10.0 + 30.0 * n, 0.0, 1.0))]
    out = run(rows, eval_groups=1000)
    assert all(out[f"gz2:{n}"][0] == "train" for n in range(10))
    # the twin must not be drawn either, or one galaxy would be in train and in eval
    assert all(out[f"gz_desi:{n}"][0] == "train" for n in range(10))


def test_eval_draw_never_takes_test_or_dropped(run):
    rows = [("gz_hubble:te", "test", "", 10.0, 0.0), ("gz_desi:tw", "train", "", *north(10.0, 0.0, 1.0)),
            ("gz_desi:nan", "train", "", float("nan"), 0.0)]
    out = run(rows, eval_groups=1000)
    assert out["gz_hubble:te"][0] == "test" and out["gz_desi:tw"][0] == "dropped" and out["gz_desi:nan"][0] == "dropped"


# margin


def _identity_pair(sep):
    return [("gz_desi:1", "train", "", 150.0, 20.0), ("gz_hubble:1", "train", "", *north(150.0, 20.0, sep))]


def _buffer_pair(sep):
    return [("gz2:v", "train", "val", 150.0, 20.0), ("gz_desi:1", "train", "", *north(150.0, 20.0, sep))]


@pytest.mark.parametrize("sign", [+1, -1])
def test_margin_trips_at_identity_radius(run, sign):
    with pytest.raises(Exception):
        run(_identity_pair(3.0 + sign * 1e-9))


@pytest.mark.parametrize("sign", [+1, -1])
def test_margin_trips_at_buffer_radius(run, sign):
    with pytest.raises(Exception):
        run(_buffer_pair(60.0 + sign * 1e-9))


def test_margin_comfortable_pairs_pass_and_are_recorded(run):
    out, _, measured = run(_identity_pair(2.0) + [("gz2:v", "train", "val", 30.0, 20.0),
                                                ("gz_candels:1", "train", "", *north(30.0, 20.0, 59.0))], full=True)
    assert out["gz_desi:1"][2] == out["gz_hubble:1"][2]
    assert out["gz_candels:1"][0] == "dropped"
    assert measured["margin_arcsec"]["identity"] == pytest.approx(1.0, abs=1e-6)
    assert measured["margin_arcsec"]["buffer"] == pytest.approx(1.0, abs=1e-6)


# Pairs on the equator just outside a radius, placed near ra = 90 so that the x components of their unit vectors
# straddle a whole grid cell (edge = chord of the radius). The separation is the difference of the two ra values.
ADVERSARIAL = [
    pytest.param("identity", 3.0, 90.00000000000001, 89.99916666666613, id="identity+2e-9"),
    pytest.param("identity", 3.0, 90.000000000001, 89.9991665277745, id="identity+5e-4"),
    pytest.param("buffer", 60.0, 90.000000000001, 89.98333319444117, id="buffer+5e-4"),
]


@pytest.mark.parametrize("radius_name,radius,ra_a,ra_b", ADVERSARIAL)
def test_margin_trips_for_pair_just_outside_radius_in_far_cells(run, radius_name, radius, ra_a, ra_b):
    excess = float((Fraction(ra_a) - Fraction(ra_b)) * 3600) - radius
    assert 0.0 < excess < manifest.MARGIN_ARCSEC
    if radius_name == "identity":
        rows = [("gz_desi:1", "train", "", ra_a, 0.0), ("gz_hubble:1", "train", "", ra_b, 0.0)]
    else:
        rows = [("gz2:v", "train", "val", ra_a, 0.0), ("gz_desi:1", "train", "", ra_b, 0.0)]
    with pytest.raises(Exception):
        run(rows)


# row order and fingerprints


def _random_catalogue(seed=7, n_groups=120):
    rnd = random.Random(seed)
    rows, n = [], 0
    names = ["gz2", "gz_desi", "gz_hubble", "gz_candels"]
    for g in range(n_groups):
        ra, dec = rnd.uniform(0, 360), rnd.uniform(-60, 60)
        for _ in range(rnd.choice([1, 1, 1, 2, 2, 3])):
            name = rnd.choice(names)
            published = rnd.choice(["train", "train", "test"])
            gz2 = ""
            if name == "gz2":
                gz2 = "test" if published == "test" else rnd.choice(["train", "train", "val"])
            dra, ddec = rnd.uniform(-1.0, 1.0), rnd.uniform(-1.0, 1.0)           # arcsec, inside the group
            if rnd.random() < 0.15:
                dra, ddec = rnd.uniform(10, 50), rnd.uniform(-10, 10)            # a neighbour inside a buffer
            rows.append((f"{name}:{n:04d}", published, gz2, ra + dra / 3600 / math.cos(math.radians(dec)), dec + ddec / 3600))
            n += 1
    rows.append(("gz_desi:nan", "train", "", float("nan"), 3.0))
    rows.append(("gz_hubble:zero", "test", "", 0.0, 0.0))
    return rows


def test_shuffled_input_gives_identical_output(run):
    rows = _random_catalogue()
    out0, done0, m0 = run(rows, eval_groups=5, full=True)
    assert {v[0] for v in out0.values()} == {"train", "eval", "test", "dropped"}
    fp0 = manifest.fingerprints(done0)
    for seed in (1, 2, 3):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        out, done, m = run(shuffled, eval_groups=5, full=True)
        assert out == out0
        assert manifest.fingerprints(done) == fp0
        assert m == m0


def test_fingerprints_match_own_computation(run):
    rows = _random_catalogue(seed=11, n_groups=40)
    out, done, _ = run(rows, eval_groups=3, full=True)
    lines = {k: f"{k}\t{s}\t{g}\n" for k, (s, _, g) in out.items()}
    fp = manifest.fingerprints(done)
    assert fp["all"] == my_fingerprint(lines.values())
    for split in ("train", "eval", "test", "dropped"):
        assert fp["split"][split] == my_fingerprint(l for k, l in lines.items() if out[k][0] == split)
    sets = {k.split(":", 1)[0] for k in out}
    assert set(fp["set"]) == sets
    for name in sets:
        assert fp["set"][name] == my_fingerprint(l for k, l in lines.items() if k.startswith(name + ":"))


def test_fingerprint_of_a_tiny_manifest_by_hand(run):
    rows = [("gz_desi:b", "train", "", 10.0, 0.0), ("gz_desi:a", "train", "", *north(10.0, 0.0, 1.0))]
    _, done, _ = run(rows, full=True)
    text = "gz_desi:a\ttrain\tgz_desi:a\ngz_desi:b\ttrain\tgz_desi:a\n"
    assert manifest.fingerprints(done)["all"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


# geometry


def test_pair_across_ra_wrap(run):
    rows = [("gz_desi:w1", "train", "", 359.9997, 10.0), ("gz_hubble:w2", "train", "", 0.0003, 10.0)]
    out = run(rows)
    assert out["gz_desi:w1"][2] == out["gz_hubble:w2"][2]   # 2.16" * cos(10) apart
    i, j, s, _ = crossmatch.pairs_within(my_unit([359.9997, 0.0003], [10.0, 10.0]), None, 3.0)
    assert list(i) == [0] and list(j) == [1]
    assert s[0] == pytest.approx(0.0006 * 3600 * math.cos(math.radians(10.0)), abs=1e-6)


@pytest.mark.parametrize("pole", [90.0, -90.0])
def test_pairs_at_and_around_poles(pole):
    sgn = 1.0 if pole > 0 else -1.0
    ra = np.array([0.0, 180.0, 90.0, 270.0, 123.0, 45.0, 10.0])
    dec = np.array([pole - sgn * 0.0003, pole - sgn * 0.0003, pole - sgn * 0.0003, pole - sgn * 0.0003,
                    pole, pole, pole - sgn * 0.02])   # four points 1.08" from the pole, two at it, one 72" away
    pts = my_unit(ra, dec)
    for radius in (3.0, 60.0):
        i, j, s, _ = crossmatch.pairs_within(pts, None, radius)
        brute = great_circle_arcsec(pts[:, None, :], pts[None, :, :])
        want = {(a, b) for a in range(len(ra)) for b in range(a + 1, len(ra)) if brute[a, b] <= radius}
        assert set(zip(i.tolist(), j.tolist())) == want
        assert (0, 1) in want and (4, 5) in want          # 2.16" across the pole, and two points at the pole
        if radius == 3.0:
            assert all(6 not in p for p in want)


def test_pole_rows_group_in_assign(run):
    rows = [("gz2:p", "test", "test", 0.0, 89.9997), ("gz_desi:q", "train", "", 180.0, 89.9997),
            # the second pair is 0.36" apart, inside 0.5"
            ("gz_hubble:r", "train", "", 77.0, -90.0), ("gz_candels:s", "train", "", 300.0, -89.9999)]
    out = run(rows)
    assert out["gz_desi:q"][:2] == ("test", "twin_of_gz2_test")
    assert out["gz_hubble:r"][2] == out["gz_candels:s"][2] == "gz_candels:s"


def test_pair_at_separation_zero():
    pts = my_unit([33.0, 33.0, 33.0], [-5.0, -5.0, -5.0])
    i, j, s, margin = crossmatch.pairs_within(pts, None, 3.0)
    assert list(zip(i.tolist(), j.tolist())) == [(0, 1), (0, 2), (1, 2)]
    assert np.all(s == 0.0)
    assert margin == pytest.approx(3.0)
    i, j, s, _ = crossmatch.pairs_within(pts[:1], pts, 3.0)
    assert list(zip(i.tolist(), j.tolist())) == [(0, 0), (0, 1), (0, 2)]


def test_empty_inputs():
    pts = my_unit([1.0], [2.0])
    i, j, s, margin = crossmatch.pairs_within(pts, np.zeros((0, 3)), 60.0)
    assert len(i) == len(j) == len(s) == 0 and margin == float("inf")


def _clustered(rnd, n, centres, spread_arcsec):
    out = []
    for _ in range(n):
        c = centres[rnd.randrange(len(centres))]
        v = np.array(c) + np.array([rnd.gauss(0, 1) for _ in range(3)]) * spread_arcsec * ARCSEC_RAD
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def _centres(rnd):
    radec = [(0.0, 20.0), (359.9995, -40.0), (12.0, 89.99), (200.0, -89.995), (0.0, 90.0), (180.0, 0.0)]
    radec += [(rnd.uniform(0, 360), math.degrees(math.asin(rnd.uniform(-1, 1)))) for _ in range(6)]
    return [tuple(my_unit(r, d)) for r, d in radec]


@pytest.mark.parametrize("radius", [3.0, 60.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pairs_within_matches_brute_force(radius, seed):
    rnd = random.Random(seed)
    centres = _centres(rnd)
    a = _clustered(rnd, 500, centres, 1.2 * radius)
    b = _clustered(rnd, 400, centres, 1.2 * radius)
    for first, second in ((a, None), (a, b)):
        other = first if second is None else second
        brute = great_circle_arcsec(first[:, None, :], other[None, :, :])
        if second is None:
            brute = np.where(np.triu(np.ones_like(brute, bool), 1), brute, np.inf)
        assert np.min(np.abs(brute - radius)) > 1e-6, "seed gives a pair too close to the radius to compare"
        want = set(zip(*[x.tolist() for x in np.nonzero(brute <= radius)]))
        assert len(want) > 50
        i, j, s, margin = crossmatch.pairs_within(first, second, radius)
        got = list(zip(i.tolist(), j.tolist()))
        assert got == sorted(got) and len(got) == len(set(got))
        assert set(got) == want
        np.testing.assert_allclose(s, brute[i, j], rtol=0, atol=1e-6)
        if second is None:
            assert np.all(i < j)
        # the margin covers candidate pairs, so all pairs within the radius and possibly some outside
        finite = brute[np.isfinite(brute)]
        assert margin <= np.min(np.abs(brute[i, j] - radius)) + 1e-6
        assert margin >= np.min(np.abs(finite - radius)) - 1e-6


# counts


def test_counts_by_hand(run):
    rows = [("gz2:v", "train", "val", 10.0, 0.0), ("gz_desi:1", "train", "", *north(10.0, 0.0, 1.0)),
            ("gz2:t", "test", "test", 50.0, 0.0), ("gz_hubble:1", "test", "", *north(50.0, 0.0, 1.0)),
            ("gz_hubble:2", "train", "", *north(50.0, 0.0, -1.0)),
            ("gz2:r", "train", "train", 90.0, 0.0), ("gz_candels:1", "test", "", *north(90.0, 0.0, 1.0)),
            ("gz_desi:2", "train", "", 130.0, 0.0),
            ("gz2:r2", "train", "train", 170.0, 0.0),
            ("gz2:t2", "test", "test", 210.0, 0.0), ("gz_desi:3", "train", "", *north(210.0, 0.0, 1.0)),
            ("gz_desi:4", "train", "", *north(210.0, 0.0, -1.0))]
    _, done, _ = run(rows, full=True)
    c = manifest.counts(done)
    assert c["split_totals"] == {"dropped": 1, "eval": 2, "test": 6, "train": 3}
    assert c["train_rows_per_set"] == {"gz2": 2, "gz_desi": 1}
    assert sum(r["rows"] for r in c["rows"]) == 12
    by_place = Counter()
    for r in c["rows"]:
        by_place[(r["set"], r["published"], r["split"])] += r["rows"]
    assert by_place == Counter({("gz2", "train", "eval"): 1, ("gz2", "test", "test"): 2, ("gz2", "train", "train"): 2,
                                ("gz_desi", "train", "eval"): 1, ("gz_desi", "train", "train"): 1,
                                ("gz_desi", "train", "test"): 2, ("gz_hubble", "test", "test"): 1,
                                ("gz_hubble", "train", "test"): 1, ("gz_candels", "test", "dropped"): 1})
    twins = {(t["gz2_list"], t["set"], t["published"]): t["galaxies"] for t in c["gz2_galaxies_with_a_twin"]}
    # galaxies, not rows: gz_desi:3 and gz_desi:4 are twins of the same one
    assert twins == {("val", "gz_desi", "train"): 1, ("test", "gz_hubble", "test"): 1,
                     ("test", "gz_hubble", "train"): 1, ("train", "gz_candels", "test"): 1,
                     ("test", "gz_desi", "train"): 1}
