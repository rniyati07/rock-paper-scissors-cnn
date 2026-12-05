"""TP-15 checks using hand-counted validation predictions."""

import math

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

from src.rps import experiments as model_comparison
from src.rps.artifacts import PROVISIONAL_TARGETS, digest, json_bytes, load_json, load_pretest_approval, sha256_file, validation_inputs
from src.rps.dataset import write_csv
from src.rps.evaluate import PREDICTION_COLUMNS, collect_validation, independent_metrics, read_prediction_scores, reconcile_metrics
from src.rps.experiments import _probe_summary, gradual_mask, history_gaps, rank_runs, require_panel_alignment
from src.rps.model import TRANSLATION_SETTINGS, build_experiment_model, build_model, effective_config, experiment_spec, translation_approval

import numpy as np
import pytest
import tensorflow as tf

from src.rps.evaluate import best_epoch, evaluate_validation


LABELS = np.array([0, 0, 1, 2, 2], dtype=np.int32)
SCORES = np.array([
    [0.625, 0.25, 0.125],
    [0.25, 0.625, 0.125],
    [0.125, 0.75, 0.125],
    [0.5, 0.375, 0.125],
    [0.25, 0.75, 0.0],
], dtype=np.float32)
CONFUSION = [[1, 1, 0], [0, 1, 0], [1, 1, 0]]
METRIC_TOLERANCE = {"abs": 1e-12, "rel": 0}


@pytest.fixture
def probability_model():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(3,), dtype="float32"),
        tf.keras.layers.Activation("linear", dtype="float32"),
    ])


@pytest.mark.parametrize("groups", [
    [[0, 1, 2], [3, 4]],
    [[0, 1], [2, 3], [4]],
    [[3, 4], [0, 1, 2]],
])
def test_tp15_metrics_match_whole_split_reference_for_unequal_or_reordered_batches(probability_model, groups):
    batches = [(SCORES[group], LABELS[group]) for group in groups]
    order = [index for group in groups for index in group]
    result = evaluate_validation(probability_model, batches, LABELS[order])

    assert result["count"] == 5
    assert result["confusion_matrix"] == CONFUSION
    assert result["accuracy"] == pytest.approx(2 / 5, **METRIC_TOLERANCE)
    assert result["macro_precision"] == pytest.approx(5 / 18, **METRIC_TOLERANCE)
    assert result["macro_recall"] == pytest.approx(1 / 2, **METRIC_TOLERANCE)
    assert result["macro_f1"] == pytest.approx(1 / 3, **METRIC_TOLERANCE)
    expected_loss = -sum(math.log(p) for p in (0.625, 0.25, 0.75, 0.125, tf.keras.backend.epsilon())) / 5
    assert result["loss"] == pytest.approx(expected_loss, **METRIC_TOLERANCE)

    assert list(result["per_class"]) == ["rock", "paper", "scissors"]
    assert [metrics["support"] for metrics in result["per_class"].values()] == [2, 1, 2]
    assert result["per_class"]["rock"] == pytest.approx(
        {"precision": 1 / 2, "recall": 1 / 2, "f1": 1 / 2, "support": 2}, **METRIC_TOLERANCE,
    )
    assert result["per_class"]["paper"] == pytest.approx(
        {"precision": 1 / 3, "recall": 1, "f1": 1 / 2, "support": 1}, **METRIC_TOLERANCE,
    )
    assert result["per_class"]["scissors"] == {"precision": 0, "recall": 0, "f1": 0, "support": 2}


@pytest.mark.parametrize(("labels", "message"), [
    (LABELS[:-1], "count"),
    (LABELS[[0, 2, 1, 3, 4]], "order"),
    (np.array([0, 0, 1, 2, 3], dtype=np.int32), "class IDs"),
])
def test_tp15_rejects_manifest_mismatch(probability_model, labels, message):
    with pytest.raises(ValueError, match=message):
        evaluate_validation(probability_model, [(SCORES, labels)], LABELS)


def test_tp15_rejects_missing_samples_in_an_aligned_batch(probability_model):
    with pytest.raises(ValueError, match="count"):
        evaluate_validation(probability_model, [(SCORES[:-1], LABELS[:-1])], LABELS)


def test_tp15_rejects_nonfinite_scores(probability_model):
    scores = SCORES.copy()
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="scores"):
        evaluate_validation(probability_model, [(scores, LABELS)], LABELS)


def test_tp15_rejects_empty_validation(probability_model):
    with pytest.raises(ValueError, match="empty"):
        evaluate_validation(probability_model, [], [])


def test_tp15_checkpoint_uses_highest_full_split_macro_f1():
    lower = {"epoch": 1, "validation": {"macro_f1": 1 / 3, "confusion_matrix": CONFUSION}}
    higher = {"epoch": 2, "validation": {
        "macro_f1": 5 / 9, "confusion_matrix": [[2, 0, 0], [0, 1, 0], [2, 0, 0]],
    }}
    assert best_epoch([lower, higher]) is higher


def test_tp15_checkpoint_uses_earliest_epoch_for_exact_f1_tie():
    early = {"epoch": 2, "validation": {"macro_f1": 1 / 3, "confusion_matrix": CONFUSION}}
    late = {"epoch": 3, "validation": {
        "macro_f1": 1 / 3, "confusion_matrix": [[2, 0, 0], [0, 0, 1], [0, 2, 0]],
    }}
    assert best_epoch([late, early]) is early


def test_tp15_checkpoint_distinguishes_scores_with_the_same_float_representation():
    count = 10**17
    almost_perfect = {"epoch": 1, "validation": {
        "macro_f1": 1.0, "confusion_matrix": [[count - 1, 1, 0], [0, count, 0], [0, 0, count]],
    }}
    perfect = {"epoch": 2, "validation": {
        "macro_f1": 1.0, "confusion_matrix": [[count, 0, 0], [0, count, 0], [0, 0, count]],
    }}
    assert best_epoch([almost_perfect, perfect]) is perfect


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
    assert read_prediction_scores(path, rows, expected_sha256=checksum)[0].tolist() == [0.5000001192092896, 0.25, 0.24999988079071045]
    with pytest.raises(ValueError, match="manifest order"):
        read_prediction_scores(path, rows[::-1], expected_sha256=checksum)
    write_csv(path, records[:1], PREDICTION_COLUMNS)
    with pytest.raises(ValueError, match="prediction file differs"):
        read_prediction_scores(path, rows, expected_sha256=checksum)


def test_unapproved_export_is_rejected_before_starting_replay(tmp_path):
    archive = tmp_path / "substitution.zip"
    archive.write_bytes(b"substitution")
    with pytest.raises(ValueError, match="ZIP checksum mismatch"):
        with validation_inputs(archive, tmp_path / "unused.zip"):
            pytest.fail("An unapproved export reached the replay")


def test_probes_mask_outer_rows_and_shift_with_edge_extension():
    sample = np.broadcast_to(np.linspace(0, 1, 16, dtype=np.float32)[None, :, None], (12, 16, 3)).copy()
    original = sample.copy()
    masked = model_comparison.transform(sample, "border_mask")
    assert np.all(masked[:5] == np.float32(128 / 255))
    assert np.all(masked[-5:] == np.float32(128 / 255))
    np.testing.assert_array_equal(masked[5:-5], sample[5:-5])
    left = model_comparison.transform(sample, "shift_left")
    right = model_comparison.transform(sample, "shift_right")
    np.testing.assert_array_equal(left[:, :-6], sample[:, 6:])
    np.testing.assert_array_equal(right[:, 6:], sample[:, :-6])
    assert np.all(left[:, -6:] == sample[:, -1:])
    assert np.all(right[:, :6] == sample[:, :1])
    np.testing.assert_array_equal(sample, original)




ROOT = Path(__file__).resolve().parents[1]
GAP = {"experiment_id": "gap-001", "factor": "pooling", "value": "global_average"}
TRANSLATE = {"experiment_id": "translate-001", "factor": "translation_fraction", "value": 0.04}


def test_registered_factors_preserve_baseline_settings():
    baseline = load_json(ROOT / "configs/training/baseline.json")
    original = deepcopy(baseline)
    gap = effective_config(baseline, experiment_spec(GAP))
    translation = effective_config(baseline, experiment_spec(TRANSLATE))
    assert baseline == original
    assert gap == original | {
        "architecture": original["architecture"] | {"pooling": "global_average", "trainable_parameters": 11739},
    }
    assert translation == original | {
        "training": original["training"] | {"augmentation": True, "augmentation_settings": TRANSLATION_SETTINGS},
    }
    with pytest.raises(ValueError):
        experiment_spec(TRANSLATE | {"value": 0.05})
    with pytest.raises(ValueError):
        experiment_spec(GAP | {"epochs": 5})


def test_gap_preserves_seeded_convolutions_and_model_signatures():
    baseline = load_json(ROOT / "configs/training/baseline.json")
    reference = build_model(baseline)
    candidate = build_experiment_model(baseline, GAP)
    assert reference.input_shape == candidate.input_shape == (None, 96, 144, 3)
    assert reference.output_shape == candidate.output_shape == (None, 3)
    assert candidate.count_params() == 11739
    for name in ("conv_1", "conv_2", "conv_3"):
        for original, current in zip(reference.get_layer(name).get_weights(),
                                     candidate.get_layer(name).get_weights(), strict=True):
            np.testing.assert_array_equal(original, current)


def test_translation_approval_is_bound_to_frozen_stage_and_sole_transform():
    baseline = load_json(ROOT / "configs/training/baseline.json")
    with pytest.raises(ValueError):
        translation_approval({}, baseline)
    approval = {
        "schema_version": 1, "experiment_id": "translate-001", "preview_sha256": "a" * 64,
        "stage_sha256": baseline["stage_archive_sha256"], "contract_sha256": baseline["contract_sha256"],
        "split_sha256": baseline["split_sha256"], "settings": TRANSLATION_SETTINGS,
        "approval_ref": "owner review",
    }
    assert translation_approval(approval, baseline) == approval
    with pytest.raises(ValueError):
        translation_approval(approval | {"stage_sha256": "b" * 64}, baseline)
    with pytest.raises(ValueError):
        translation_approval(approval | {"settings": TRANSLATION_SETTINGS | {"zoom_fraction": 0.05}}, baseline)


def test_gradual_mask_keeps_exact_rows_and_symmetric_edges():
    image = np.zeros((96, 144, 3), dtype=np.float32)
    variant = gradual_mask(image)
    expected = np.asarray([1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float32) * np.float32(128 / 255)
    np.testing.assert_allclose(variant[:5, 0, 0], expected)
    np.testing.assert_allclose(variant[-5:, 0, 0], expected[::-1])
    assert np.all(variant[5:-5] == 0)
    assert np.all(image == 0)


def test_panel_rejects_missing_reordered_or_relabelled_cases():
    cases = [
        {"case_id": "i:shift_left", "image_id": "i", "label": "rock", "diagnostic": "shift_left"},
        {"case_id": "j:border_gradual", "image_id": "j", "label": "paper", "diagnostic": "border_gradual"},
    ]
    require_panel_alignment(cases, [row | {"true_score_delta": 0.0} for row in cases])
    for wrong in (cases[:1], cases[::-1], [cases[0], cases[1] | {"label": "scissors"}]):
        with pytest.raises(ValueError, match="frozen"):
            require_panel_alignment(cases, wrong)


def test_robustness_summary_keeps_exclusions_and_a_matched_border_intersection():
    cases = [
        {"image_id": "a", "label": "paper", "diagnostic": "border_mask"},
        {"image_id": "b", "label": "paper", "diagnostic": "border_mask"},
        {"image_id": "c", "label": "paper", "diagnostic": "border_mask"},
        {"image_id": "a", "label": "paper", "diagnostic": "border_gradual"},
        {"image_id": "b", "label": "paper", "diagnostic": "border_gradual"},
    ]
    changes = [
        {"prediction_flip": True, "original_predicted_label": "paper", "variant_predicted_label": "rock",
         "true_score_delta": -0.9},
        {"prediction_flip": False, "original_predicted_label": "paper", "variant_predicted_label": "paper",
         "true_score_delta": -0.1},
        {"prediction_flip": False, "original_predicted_label": "paper", "variant_predicted_label": "paper",
         "true_score_delta": -0.25},
    ]
    scored = [row | delta for row, delta in zip((cases[0], cases[1], cases[3]), changes, strict=True)]
    result = _probe_summary(cases, scored)
    assert result["border_mask"]["overall"]["excluded"] == 1
    assert result["border_gradual"]["overall"]["excluded"] == 1
    paper = result["border_intersection"]["paper"]
    assert paper["hard"]["eligible"] == paper["gradual"]["eligible"] == 1
    assert paper["hard"]["flip_directions"] == {"paper->rock": 1}
    assert paper["gradual"]["flip_count"] == 0
    assert paper["mean_delta_difference"] == pytest.approx(0.65)
    assert result["border_intersection"]["rock"]["mean_delta_difference"] is None


def test_epoch_gaps_preserve_sign_and_matched_epoch():
    history = [{"epoch": 12, "train_accuracy": 1.0, "val_accuracy": 0.98,
                "train_loss": 0.01, "val_loss": 0.08}]
    gap = history_gaps(history)[0]
    assert gap["epoch"] == 12
    assert gap["accuracy_gap"] == pytest.approx(0.02)
    assert gap["loss_gap"] == pytest.approx(0.07)


def test_cross_run_ranking_falls_back_to_baseline_then_uses_size_and_id():
    matrix = [[109, 0, 0], [2, 105, 0], [1, 1, 111]]
    worse = [[108, 1, 0], [2, 105, 0], [1, 1, 111]]
    baseline = {"run_id": "baseline-001", "parameters": 176859, "confusion_matrix": matrix}
    gap = {"run_id": "gap-001", "parameters": 11739, "confusion_matrix": worse}
    assert [item["run_id"] for item in rank_runs([gap, baseline])] == ["baseline-001", "gap-001"]
    tie = gap | {"confusion_matrix": matrix}
    tied_second = tie | {"run_id": "other"}
    assert [item["run_id"] for item in rank_runs([tied_second, baseline, tie])] == [
        "gap-001", "other", "baseline-001",
    ]


def test_failed_local_candidate_preserves_evidence_and_blocks_baseline_only_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(model_comparison, "verified_panel", lambda *args: {"hashes": {}})
    monkeypatch.setattr(model_comparison, "development_images", lambda *args: [])
    monkeypatch.setattr(model_comparison, "validation_inputs", lambda *args: nullcontext((None,) * 7))
    monkeypatch.setattr(model_comparison, "_baseline_verification", lambda *args: {})
    baseline = {"run_id": "baseline-001", "parameters": 176859,
                "confusion_matrix": [[109, 0, 0], [2, 105, 0], [1, 1, 111]]}
    monkeypatch.setattr(model_comparison, "_measure", lambda *args, **kwargs: (baseline, []))
    monkeypatch.setattr(model_comparison, "_plot_comparison", lambda *args: None)
    monkeypatch.setattr(model_comparison, "_write_summary", lambda *args: None)

    def incompatible_candidate(*args):
        raise ValueError("CPU reference disagrees")

    monkeypatch.setattr(model_comparison, "verified_experiment_inputs", incompatible_candidate)
    failed_run = tmp_path / "run.json"
    failed_run.write_bytes(json_bytes({"run_id": "translate-001", "status": "failed"}))
    output = tmp_path / "comparison"
    result = model_comparison.compare(
        tmp_path / "baseline.zip", tmp_path / "stage.zip", tmp_path / "phase7", tmp_path / "border",
        tmp_path / "input", [("gap-001", tmp_path / "gap.zip", "a" * 64)], [("translate-001", failed_run)], output,
    )
    assert result["status"] == "blocked"
    assert load_json(output / "gap_001_local_failure.json")["error"] == "CPU reference disagrees"
    comparison = load_json(output / "comparison.json")
    assert comparison["runs"][0]["macro_f1_millionths"] == 987804
    assert (output / "translate_001_attempt.json").read_bytes() == failed_run.read_bytes()
    assert not (output / "selection.json").exists()


def test_pretest_loader_rejects_absent_selection_approval(tmp_path):
    with pytest.raises(ValueError, match="approval"):
        load_pretest_approval(tmp_path / "missing.json", tmp_path / "selection.json", {})


def test_pretest_loader_rejects_changed_selection_or_observed_identities(tmp_path):
    selection_path = tmp_path / "selection.json"
    approval_path = tmp_path / "approval.json"
    winner = {
        "export_sha256": "b" * 64, "checkpoint_sha256": "c" * 64, "split_sha256": "d" * 64,
        "contract_sha256": "e" * 64, "class_mapping": {"rock": 0, "paper": 1, "scissors": 2},
    }
    selection = {"schema_version": 1, "status": "provisional", "winner": winner,
                 "provisional_targets": PROVISIONAL_TARGETS}
    selection_raw = json_bytes(selection)
    selection_path.write_bytes(selection_raw)
    record = {"schema_version": 1, "status": "approved", "selection_sha256": digest(selection_raw),
              "approval_ref": "owner approved this selection", "approved_at": "2026-12-02T00:00:00+00:00",
              "identities": winner, "targets": selection["provisional_targets"]}
    approval_path.write_bytes(json_bytes(record))
    assert load_pretest_approval(approval_path, selection_path, winner) == record
    with pytest.raises(ValueError, match="identities"):
        load_pretest_approval(approval_path, selection_path, winner | {"checkpoint_sha256": "f" * 64})
    selection_path.write_bytes(json_bytes(selection | {"provisional_targets": {"accuracy_min": 0.98}}))
    with pytest.raises(ValueError, match="selection"):
        load_pretest_approval(approval_path, selection_path, winner)


def test_legacy_and_current_approval_paths_do_not_affect_shared_source_identity():
    common = {"src/rps/model.py": "frozen-source"}
    gap = {"git_revision": "revision", "source_files": common | {"configs/experiment.json": "gap"}}
    for filename in ("configs/translation-preview-approval.json", "configs/translation_preview_approval.json"):
        translation = {"git_revision": "revision", "source_files": common | {
            "configs/experiment.json": "translation", filename: "approved",
        }}
        assert model_comparison._candidate_source_identity(translation) == model_comparison._candidate_source_identity(gap)
