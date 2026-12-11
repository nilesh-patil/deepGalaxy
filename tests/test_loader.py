"""The shared loader on a tiny cache: rows per step, masks, augmentation, and independence of threads and history."""

import json

import numpy as np
import pytest

from extra import loader

H = W = 4


def tiny(tmp_path, sizes=(30, 10, 6)):
    """Three sets whose images carry their row number, and targets for three heads."""
    images, row = [], 0
    for k, n in enumerate(sizes):
        path = tmp_path / f"set{k}.u8"
        m = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, H, W, 3))
        for i in range(n):
            m[i] = np.arange(H * W * 3, dtype=np.uint8).reshape(H, W, 3) + row
            row += 1
        m.flush()
        images.append(np.memmap(path, dtype=np.uint8, mode="r", shape=(n, H, W, 3)))
    total = sum(sizes)
    targets = np.full((total, 7), np.nan, np.float32)
    targets[: sizes[0], :3] = 0.5
    targets[2, 1] = np.nan                                  # a question without votes
    targets[sizes[0]:sizes[0] + sizes[1], 3:5] = 0.25
    targets[sizes[0] + sizes[1]:, 5:] = 0.125
    return images, targets


def test_rows_of_a_step_are_pieces_of_a_permutation_per_pass(tmp_path):
    images, targets = tiny(tmp_path)
    s = loader.Sampler(images, targets, 4, 7, "none")
    main = np.random.default_rng([7, loader.MAIN, 0]).permutation(30)
    other = np.random.default_rng([7, loader.OTHER, 0]).permutation(16)
    for step in range(8):                                   # 16 // 2 = 8 steps per pass of the other pool
        assert s.rows(step).tolist() == main[2 * step:2 * step + 2].tolist() + (30 + other[2 * step:2 * step + 2]).tolist()
    second = np.random.default_rng([7, loader.MAIN, 1]).permutation(30)
    assert s.rows(15)[:2].tolist() == second[:2].tolist()   # 30 // 2 = 15 steps per pass of the main pool
    assert s.rows(0).tolist() == [25, 27, 35, 40]           # pinned, to notice a change of the random generator
    assert s.rows(15).tolist() == [2, 17, 38, 37]


def test_remainder_of_a_pass_is_dropped_and_no_row_repeats_within_it(tmp_path):
    images, targets = tiny(tmp_path, sizes=(31, 11, 6))
    s = loader.Sampler(images, targets, 4, 0, "none")
    main = np.concatenate([s.rows(k)[:2] for k in range(15)])
    assert len(set(main.tolist())) == 30 and main.max() < 31
    other = np.concatenate([s.rows(k)[2:] for k in range(8)])
    assert len(set(other.tolist())) == 16 and other.min() >= 31


def test_half_main_half_other_and_other_sets_in_proportion(tmp_path):
    images, targets = tiny(tmp_path)
    s = loader.Sampler(images, targets, 8, 3, "none")
    counts = sum(s.per_set(k) for k in range(4))            # one pass of the other pool, 4 rows per step
    assert counts.tolist() == [16, 10, 6]
    for k in range(4):
        rows = s.rows(k)
        assert (rows[:4] < 30).all() and (rows[4:] >= 30).all()


def test_control_is_all_main_rows(tmp_path):
    images, targets = tiny(tmp_path)
    s = loader.Sampler(images[:1], targets[:30, :3], 4, 7, "none")
    assert s.rows(0).tolist() == [25, 27, 0, 6] and s.per_set(0).tolist() == [4]
    x, y, mask = s.batch(0)
    assert x.shape == (4, H, W, 3) and y.shape == (4, 3)
    assert [int(v) for v in x[:, 0, 0, 0]] == [25, 27, 0, 6]   # each image belongs to its row


def test_mask_marks_exactly_the_cells_that_count(tmp_path):
    images, targets = tiny(tmp_path)
    s = loader.Sampler(images, targets, 4, 7, "none")
    for step in range(20):
        rows = s.rows(step)
        x, y, mask = s.batch(step)
        assert mask.dtype == np.float32 and y.dtype == np.float32
        assert np.array_equal(mask == 1, np.isfinite(y)) and np.array_equal(mask, np.isfinite(targets[rows]).astype(np.float32))
        assert not mask[:2, 3:].any() and not mask[2:, :3].any()   # each row counts only in the heads of its set
        assert [int(v) for v in x[:, 0, 0, 0]] == rows.tolist()
    assert any(2 in s.rows(k)[:2] for k in range(15))
    step = next(k for k in range(15) if 2 in s.rows(k)[:2])
    where = s.rows(step).tolist().index(2)
    assert s.batch(step)[2][where].tolist() == [1, 0, 1, 0, 0, 0, 0]


def test_a_step_does_not_depend_on_history_or_threads(tmp_path):
    images, targets = tiny(tmp_path)
    a = loader.Sampler(images, targets, 4, 1, "dihedral")
    b = loader.Sampler(images, targets, 4, 1, "dihedral")
    for step in (40, 3, 17, 3):
        a.batch(step)
    one = loader.Feed(b, ["a", "b", "c"], None, None, workers=1, ahead=1)
    many = loader.Feed(loader.Sampler(images, targets, 4, 1, "dihedral"), ["a", "b", "c"], None, None, workers=5, ahead=9)
    for step in range(30):
        u, v, w = next(one), next(many), a.batch(step)
        for k in range(3):
            assert np.array_equal(u[k], v[k], equal_nan=True) and np.array_equal(u[k], w[k], equal_nan=True)
    assert one.summary()["images_per_set"] == many.summary()["images_per_set"]
    assert sum(one.summary()["images_per_set"].values()) == 30 * 4
    one.close()
    many.close()


def test_another_seed_gives_other_rows_and_other_draws(tmp_path):
    images, targets = tiny(tmp_path)
    assert loader.Sampler(images, targets, 4, 0, "none").rows(0).tolist() != loader.Sampler(images, targets, 4, 1, "none").rows(0).tolist()


def test_dihedral_is_the_eight_symmetries():
    rng = np.random.default_rng(0)
    one = rng.integers(0, 255, (5, 5, 3), dtype=np.uint8)
    out = loader.dihedral(np.repeat(one[None], 8, axis=0), np.arange(8))
    expected = [np.rot90(one, k) for k in range(4)] + [np.rot90(one, k)[:, ::-1] for k in range(4)]
    assert all(np.array_equal(out[k], expected[k]) for k in range(8))
    assert len({out[k].tobytes() for k in range(8)}) == 8


def test_dihedral_draws_are_those_of_seed_and_step(tmp_path):
    images, targets = tiny(tmp_path)
    s = loader.Sampler(images, targets, 4, 7, "dihedral")
    plain = loader.Sampler(images, targets, 4, 7, "none").batch(3)[0]
    which = np.random.default_rng([7, loader.DRAWS, 3]).integers(0, 8, size=4)
    assert which.tolist() == [0, 5, 3, 4]
    assert np.array_equal(s.batch(3)[0], loader.dihedral(plain, which))


def test_turn_is_a_cyclic_shift_and_a_reversal_of_the_angle_axis():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 255, (6, 3, 10, 3), dtype=np.uint8)
    shifts, flips = np.array([0, 3, 9, 0, 4, 9]), np.array([False, False, False, True, True, True])
    out = loader.turn(x, shifts, flips)
    for b in range(6):
        for a in range(10):
            source = (shifts[b] - a) % 10 if flips[b] else (shifts[b] + a) % 10
            assert np.array_equal(out[b][:, a], x[b][:, source])


def test_an_odd_batch_with_other_rows_is_refused(tmp_path):
    images, targets = tiny(tmp_path)
    with pytest.raises(ValueError):
        loader.Sampler(images, targets, 5, 0, "none")
    with pytest.raises(ValueError):
        loader.Sampler(images, targets, 4, 0, "something else")


def test_open_cache_reads_ids_and_shape(tmp_path):
    m = np.memmap(tmp_path / "gz2.u8", dtype=np.uint8, mode="w+", shape=(3, H, W, 3))
    m[:] = 9
    m.flush()
    (tmp_path / "gz2.ids.txt").write_text("a\nb\nc\n", encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({"view": "test", "shape": [H, W, 3], "sets": {}}))
    images, ids, meta = loader.open_cache(tmp_path, "gz2")
    assert ids == ["a", "b", "c"] and images.shape == (3, H, W, 3) and int(images[2][0, 0, 0]) == 9 and meta["view"] == "test"


def test_rows_gives_the_bytes_of_the_file_however_it_is_asked(tmp_path):
    rng = np.random.default_rng(5)
    m = np.memmap(tmp_path / "gz2.u8", dtype=np.uint8, mode="w+", shape=(37, H, W, 3))
    m[:] = rng.integers(0, 256, m.shape, dtype=np.uint8)
    m.flush()
    rows = loader.Rows(tmp_path / "gz2.u8", (37, H, W, 3))
    assert len(rows) == 37 and rows.shape == (37, H, W, 3)
    assert np.array_equal(rows[0], m[0]) and np.array_equal(rows[36], m[36]) and np.array_equal(rows[-1], m[36])
    assert np.array_equal(rows[5:21], m[5:21]) and np.array_equal(rows[:], m[:]) and rows[9:9].shape == (0, H, W, 3)
    picks = np.array([36, 0, 7, 7, 20])
    assert np.array_equal(rows[picks], m[picks]) and rows[picks].dtype == np.uint8
    with pytest.raises(IndexError):
        rows[37]
    with pytest.raises(ValueError):
        loader.Rows(tmp_path / "gz2.u8", (38, H, W, 3))


def test_a_sampler_over_rows_gives_the_batches_of_a_sampler_over_memory_maps(tmp_path):
    images, targets = tiny(tmp_path)
    files = [loader.Rows(tmp_path / f"set{k}.u8", a.shape) for k, a in enumerate(images)]
    a, b = loader.Sampler(images, targets, 4, 2, "dihedral"), loader.Sampler(files, targets, 4, 2, "dihedral")
    for step in range(25):
        assert all(np.array_equal(u, v, equal_nan=True) for u, v in zip(a.batch(step), b.batch(step)))


def test_py_dataset_item_is_the_batch_of_that_step(tmp_path):
    pytest.importorskip("keras")
    images, targets = tiny(tmp_path)
    s = loader.Sampler(images, targets, 4, 7, "dihedral")
    ds = loader.py_dataset(s, 100)
    assert len(ds) == 100
    for step in (0, 9):
        got, want = ds[step], s.batch(step)
        assert all(np.array_equal(g, w, equal_nan=True) for g, w in zip(got, want))
