"""The parameter note of the image-encoder jobs (search/tables.py)."""

import json

from search import tables


def test_encoder_count_note(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "RESULTS", tmp_path)
    final = tmp_path / "jobs" / "enc-a" / "final"
    final.mkdir(parents=True)
    (final / "record.json").write_text(json.dumps(
        {"encoder_params": 900, "head_params": 50, "params_total": 1144, "trainable_params": 240,
         "encoder_training": "lora", "config": {"image_size": 192}}))
    note = tables.encoder_count_note("enc-a", 1000)
    assert "encoder 900 + head 50 + LoRA 190 + 4 integer index entries = 1,144, of which 240 trainable" in note
    assert "differs from the 1,000 above" in note
    (final / "record.json").write_text(json.dumps(
        {"encoder_params": 1000, "head_params": 50, "params_total": 1050, "trainable_params": 1050,
         "encoder_training": "full", "config": {"image_size": 224}}))
    note = tables.encoder_count_note("enc-a", 1000)
    assert "fine-tuned in full) counts encoder 1,000 + head 50 = 1,050, of which 1,050 trainable" in note
    assert "differs" not in note
    assert tables.encoder_count_note("no-such-job", 1000) == ""
    row = tables.model_row("enc-a", {"model": "m", "encoder_params": 1000})
    assert row["parameters"] == 1000 and row["parameters_source"].startswith("counted when the encoder was loaded")
