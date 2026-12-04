"""Phase 8 experiment controls and release-gate regressions."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from src.rps import phase8
from src.rps.experiments import (
    TRANSLATION_SETTINGS, build_experiment_model, effective_config, experiment_spec,
    translation_approval,
)
from src.rps.model import build_model
from src.rps.phase4 import digest, json_bytes, load_json
from src.rps.phase8 import (
    PROVISIONAL_TARGETS, _probe_summary, history_gaps, load_pretest_approval, rank_runs, require_panel_alignment,
)
from src.rps.phase8_probes import gradual_mask


ROOT = Path(__file__).resolve().parents[1]
GAP = {"experiment_id": "gap-001", "factor": "pooling", "value": "global_average"}
TRANSLATE = {"experiment_id": "translate-001", "factor": "translation_fraction", "value": 0.04}


def test_registered_factors_preserve_baseline_settings():
    baseline = load_json(ROOT / "configs/baseline.json")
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
    baseline = load_json(ROOT / "configs/baseline.json")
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
    baseline = load_json(ROOT / "configs/baseline.json")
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
    monkeypatch.setattr(phase8, "verified_panel", lambda *args: {"hashes": {}})
    monkeypatch.setattr(phase8, "development_images", lambda *args: [])
    monkeypatch.setattr(phase8, "validation_inputs", lambda *args: nullcontext((None,) * 7))
    monkeypatch.setattr(phase8, "_baseline_verification", lambda *args: {})
    baseline = {"run_id": "baseline-001", "parameters": 176859,
                "confusion_matrix": [[109, 0, 0], [2, 105, 0], [1, 1, 111]]}
    monkeypatch.setattr(phase8, "_measure", lambda *args, **kwargs: (baseline, []))
    monkeypatch.setattr(phase8, "_plot_comparison", lambda *args: None)
    monkeypatch.setattr(phase8, "_write_summary", lambda *args: None)

    def incompatible_candidate(*args):
        raise ValueError("CPU reference disagrees")

    monkeypatch.setattr(phase8, "verified_experiment_inputs", incompatible_candidate)
    failed_run = tmp_path / "run.json"
    failed_run.write_bytes(json_bytes({"run_id": "translate-001", "status": "failed"}))
    output = tmp_path / "comparison"
    result = phase8.compare(
        tmp_path / "baseline.zip", tmp_path / "stage.zip", tmp_path / "phase7", tmp_path / "border",
        tmp_path / "input", [("gap-001", tmp_path / "gap.zip", "a" * 64)], [("translate-001", failed_run)], output,
    )
    assert result["status"] == "blocked"
    assert load_json(output / "gap-001-local-failure.json")["error"] == "CPU reference disagrees"
    comparison = load_json(output / "comparison.json")
    assert comparison["runs"][0]["macro_f1_millionths"] == 987804
    assert (output / "translate-001-attempt.json").read_bytes() == failed_run.read_bytes()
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
