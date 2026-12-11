"""Stored predictions (search/predictions.py): bit-exact round trips, reproducible files, misaligned files refused."""

import numpy as np
import pytest

from search import predictions


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(predictions, "PRED", tmp_path)
    monkeypatch.setattr(predictions, "_IDS", {})
    ids = {"test": [f"g{i:03d}" for i in range(12)], "test_subset": ["g007", "g002", "g010"]}
    for split, v in ids.items():
        predictions._write(tmp_path / "ids" / f"{split}.npz", predictions._npz_bytes({"ids": np.array([s.encode("ascii") for s in v])}))
    return tmp_path, ids


def put(store, job, stage, split, **arrays):
    root, ids = store
    base = {"split": split, "ids_sha256": predictions.ids_sha(ids[split]), "source_kind": "npy"}
    predictions._write(root / predictions.name(job, stage, split), predictions._npz_bytes(dict(base, **arrays)))


def test_a_float32_array_comes_back_bit_for_bit(store):
    rng = np.random.default_rng(0)
    pred = rng.random((12, 30), dtype=np.float32)
    put(store, "job", "f", "test", pred=pred)
    back = predictions.load("job", "f", "test")
    assert back.dtype == np.float32 and back.tobytes() == pred.tobytes()
    assert predictions.ids("test")[3] == "g003" and predictions.have("job", "f", "test") and not predictions.have("job", "f", "val")


def test_four_decimal_text_values_come_back_bit_for_bit_with_nan_where_there_was_none(store):
    rng = np.random.default_rng(1)
    pred = np.array([[float(f"{v:.4f}") for v in row] for row in rng.random((12, 30))])   # as json.loads reads them
    pred[0, 0], pred[1, 1], pred[2, 2], pred[3, 3] = 0.0, 1.0, np.nan, 0.0001
    e4 = predictions._encode_e4(pred)
    assert e4.dtype == np.int16 and e4[2, 2] == predictions.MISSING_E4
    put(store, "job", "d", "test", pred_e4=e4)
    back = predictions.load("job", "d", "test")
    assert back.dtype == np.float64 and np.array_equal(back, pred, equal_nan=True)
    assert back[~np.isnan(back)].tobytes() == pred[~np.isnan(pred)].tobytes()


def test_byte_shuffled_arrays_come_back_bit_for_bit(store):
    rng = np.random.default_rng(3)
    pred = rng.random((12, 30), dtype=np.float32)
    pred[0, 0], pred[1, 1], pred[2, 2] = np.float32(-0.0), np.float32(1e-30), np.float32(np.nan)
    packed = predictions._packed("pred", pred)
    assert list(packed) == ["pred_bytes"] and packed["pred_bytes"].dtype == np.uint8 and packed["pred_bytes"].shape == (4, 360)
    assert packed["pred_bytes"][3].tobytes() == pred.view(np.uint8).reshape(-1, 4)[:, 3].tobytes()   # the highest bytes
    put(store, "job", "f", "test", **packed)
    back = predictions.load("job", "f", "test")
    assert back.dtype == np.float32 and back.tobytes() == pred.tobytes()
    e4 = rng.integers(-32768, 32767, (12, 30)).astype(np.int16)
    packed = predictions._packed("pred_e4", e4)
    assert packed["pred_e4_bytes"].shape == (2, 360)
    assert predictions._unshuffle(packed["pred_e4_bytes"], "<i2").tobytes() == e4.tobytes()
    text = np.where(e4 == predictions.MISSING_E4, 0, e4) / 10000.0
    put(store, "job", "d", "test", **predictions._packed("pred_e4", predictions._encode_e4(np.clip(text, -3.2, 3.2).round(4))))
    assert np.array_equal(predictions.load("job", "d", "test"), np.clip(text, -3.2, 3.2).round(4))


def test_values_that_are_not_four_decimal_numbers_are_refused():
    with pytest.raises(AssertionError):
        predictions._encode_e4(np.full((2, 30), 0.12345))
    with pytest.raises(AssertionError):
        predictions._encode_e4(np.full((2, 30), 4.0))   # too large for int16


def test_rows_of_another_file_and_the_same_weights_under_another_name(store):
    rng = np.random.default_rng(2)
    pred = rng.random((12, 30), dtype=np.float32)
    put(store, "job", "x_kept", "test", pred=pred)
    put(store, "job", "x_kept", "test_subset", rows_of="job/x_kept.test.npz", rows=np.array([7, 2, 10], dtype=np.int32))
    put(store, "job", "x_last", "test_subset", same_as="job/x_kept.test_subset.npz")
    assert predictions.load("job", "x_kept", "test_subset").tobytes() == pred[[7, 2, 10]].tobytes()
    assert predictions.load("job", "x_last", "test_subset").tobytes() == pred[[7, 2, 10]].tobytes()


def test_the_same_arrays_give_the_same_bytes_and_carry_no_clock_time():
    a = predictions._npz_bytes({"pred": np.arange(60, dtype=np.float32).reshape(2, 30), "split": "test"})
    b = predictions._npz_bytes({"pred": np.arange(60, dtype=np.float32).reshape(2, 30), "split": "test"})
    assert a == b
    import io
    import zipfile

    assert {i.date_time for i in zipfile.ZipFile(io.BytesIO(a)).infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_a_file_of_other_ids_or_another_shape_is_refused(store):
    root, ids = store
    pred = np.zeros((12, 30), np.float32)
    predictions._write(root / predictions.name("job", "f", "test"), predictions._npz_bytes(
        {"split": "test", "ids_sha256": predictions.ids_sha(ids["test"][::-1]), "source_kind": "npy", "pred": pred}))
    with pytest.raises(AssertionError):
        predictions.load("job", "f", "test")
    put(store, "job", "g", "test", pred=pred[:5])
    with pytest.raises(AssertionError):
        predictions.load("job", "g", "test")


def test_a_file_over_the_size_limit_is_not_written(tmp_path, monkeypatch):
    monkeypatch.setattr(predictions, "MAX_FILE_BYTES", 1000)
    predictions._write(tmp_path / "small.npz", b"x" * 1000)
    with pytest.raises(ValueError):
        predictions._write(tmp_path / "large.npz", b"x" * 1001)
    assert (tmp_path / "small.npz").exists() and not (tmp_path / "large.npz").exists()
    monkeypatch.undo()
    assert predictions.MAX_FILE_BYTES == 20_000_000


def test_no_stored_file_is_over_the_size_limit():
    from pathlib import Path

    folder = Path(__file__).resolve().parent.parent / "results" / "predictions"
    files = [p for p in folder.rglob("*") if p.is_file()]
    if not files:
        pytest.skip("no results/predictions in this checkout")
    assert not [(p.name, p.stat().st_size) for p in files if p.stat().st_size > predictions.MAX_FILE_BYTES]


def test_stored_search_candidates_read_back():
    """Each scored candidate of the program searches has a file with its predictions on the 300."""
    import hashlib

    rows = predictions.candidates_manifest()
    if not rows:
        pytest.skip("no search candidates in this checkout")
    for r in rows:
        data = (predictions.PRED / r["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["sha256"]
        assert predictions.load_candidate(r["job"], r["variant"], int(r["round"])).shape == (300, 30)
    for job in {r["job"] for r in rows}:
        for variant in ("A", "B"):
            want = {int(c["round"]) for c in predictions.scored_candidates(job, variant)}
            assert want == {int(r["round"]) for r in rows if r["job"] == job and r["variant"] == variant}
