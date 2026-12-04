"""TP-17 tests for metric reconciliation, alignment and diagnostic review."""

from copy import deepcopy

import numpy as np
import pytest
import tensorflow as tf

from src.rps import validation_diagnostics as diagnostics
from src.rps.artifacts import validation_inputs
from src.rps.dataset import sha256_file, write_csv
from src.rps.evaluate import collect_validation, independent_metrics
from src.rps.validation_analysis import (
    PREDICTION_COLUMNS, _verified_scores, reconcile_metrics,
)


def test_collect_keeps_original_score_order_and_partial_batch():
    calls = []

    def model(inputs, training):
        assert training is False
        calls.append(len(inputs))
        return tf.constant(inputs)

    labels = [0, 1, 2, 1]
    scores = np.array([[0.5, 0.25, 0.25], [0.125, 0.75, 0.125],
                       [0.5, 0.125, 0.375], [0.25, 0.625, 0.125]], dtype=np.float32)
    metrics, observed = collect_validation(model, [(scores[:3], labels[:3]), (scores[3:], labels[3:])], labels)
    assert calls == [3, 1]
    np.testing.assert_array_equal(observed, scores)
    independent = independent_metrics(labels, observed)
    result = reconcile_metrics(metrics, independent, deepcopy(independent))
    assert result["independent_passed"]
    assert result["colab_macro_f1_passed"]
    assert result["colab_confusion_matches"]
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1"] == pytest.approx(5 / 9, abs=1e-12, rel=0)


def test_reconciliation_reports_macro_agreement_and_changed_confusion_separately():
    labels = [0, 1, 2]
    scores = np.eye(3)
    local = independent_metrics(labels, scores[[1, 2, 0]])
    colab = independent_metrics(labels, scores[[2, 0, 1]])
    result = reconcile_metrics(local, local, colab)
    assert result["colab_macro_f1_abs_delta"] == 0
    assert result["colab_macro_f1_passed"]
    assert result["colab_count_matches"]
    assert not result["colab_confusion_matches"]

    changed = colab | {"macro_f1": 2e-6}
    assert not reconcile_metrics(local, local, changed)["colab_macro_f1_passed"]


def test_saved_scores_require_manifest_order_and_full_file_hash(tmp_path):
    path = tmp_path / "predictions.csv"
    rows = [{"image_id": "001", "label": "rock"}, {"image_id": "002", "label": "paper"}]
    records = [
        {"image_id": row["image_id"], "true_class": row["label"], "predicted_class": "rock",
         "score_rock": 0.5000001192092896, "score_paper": 0.25, "score_scissors": 0.24999988079071045}
        for row in rows
    ]
    write_csv(path, records, PREDICTION_COLUMNS)
    checksum = sha256_file(path)
    assert _verified_scores(path, checksum, rows)["001"] == [0.5000001192092896, 0.25, 0.24999988079071045]
    with pytest.raises(ValueError, match="manifest order"):
        _verified_scores(path, checksum, rows[::-1])
    write_csv(path, records[:1], PREDICTION_COLUMNS)
    with pytest.raises(ValueError, match="prediction file differs"):
        _verified_scores(path, checksum, rows)


def test_unapproved_export_is_rejected_before_starting_replay(tmp_path):
    archive = tmp_path / "substitution.zip"
    archive.write_bytes(b"substitution")
    with pytest.raises(ValueError, match="ZIP checksum mismatch"):
        with validation_inputs(archive, tmp_path / "unused.zip"):
            pytest.fail("An unapproved export reached the replay")


def test_probes_mask_outer_rows_and_shift_with_edge_extension():
    sample = np.broadcast_to(np.linspace(0, 1, 16, dtype=np.float32)[None, :, None], (12, 16, 3)).copy()
    original = sample.copy()
    masked = diagnostics.transform(sample, "border_mask")
    assert np.all(masked[:5] == np.float32(128 / 255))
    assert np.all(masked[-5:] == np.float32(128 / 255))
    np.testing.assert_array_equal(masked[5:-5], sample[5:-5])
    left = diagnostics.transform(sample, "shift_left")
    right = diagnostics.transform(sample, "shift_right")
    np.testing.assert_array_equal(left[:, :-6], sample[:, 6:])
    np.testing.assert_array_equal(right[:, 6:], sample[:, :-6])
    assert np.all(left[:, -6:] == sample[:, -1:])
    assert np.all(right[:, :6] == sample[:, :1])
    np.testing.assert_array_equal(sample, original)


def test_diagnostic_freeze_requires_complete_review_and_preserves_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_preview", lambda *args: b"fixture preview")
    rows = [
        {"image_id": f"{label}-{index:02d}", "relative_path": f"{label}/{index:02d}.png",
         "file_sha256": "a" * 64, "split": "validation", "label": label}
        for label in diagnostics.CLASSES for index in range(13)
    ]
    contract = {"class_mapping": dict(diagnostics.CLASS_MAPPING)}
    output = tmp_path / "evidence"
    plan = diagnostics.prepare_diagnostics(rows, tmp_path, contract, output, {"checkpoint": "b" * 64})
    assert len(plan["selected"]) == 36
    assert len(plan["cases"]) == 108
    checksum = sha256_file(output / "diagnostics-plan.json")
    with pytest.raises(ValueError, match="reviewed SHA-256"):
        diagnostics.freeze_diagnostics(output, "0" * 64)
    with pytest.raises(ValueError, match="include or exclude"):
        diagnostics.freeze_diagnostics(output, checksum)
    review = output / "diagnostics-review.csv"
    records = [case | {"decision": "include", "reason": ""} for case in plan["cases"]]
    records[0]["decision"] = "exclude"
    write_csv(review, records, diagnostics.REVIEW_FIELDS)
    with pytest.raises(ValueError, match="reason for every exclusion"):
        diagnostics.freeze_diagnostics(output, checksum)
    records[0]["reason"] = "Overlap with the gesture"
    write_csv(review, records, diagnostics.REVIEW_FIELDS)
    frozen_sha = diagnostics.freeze_diagnostics(output, checksum)
    assert frozen_sha == sha256_file(output / "diagnostics-frozen.json")
    records[0]["reason"] = "Revised after freeze"
    write_csv(review, records, diagnostics.REVIEW_FIELDS)
    with pytest.raises(ValueError, match="Existing diagnostics-frozen.json differs"):
        diagnostics.freeze_diagnostics(output, checksum)
