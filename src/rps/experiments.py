"""Replay frozen development probes, compare registered runs, and approve the selected model."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import tensorflow as tf

from .artifacts import (
    BASELINE_CONFIG, BASELINE_EXPORT_SHA256, BASELINE_MODEL_SHA256, CPU,
    LEGACY_APPROVAL_SOURCE, PROVISIONAL_TARGETS, REPOSITORY, VALIDATION_STAGE_SHA256,
    _object, _publish_immutable, _selection_identities, _verified_local_runtime, comparison_member,
    digest, is_sha256, json_bytes, load_json, model_export,
    record_name, validation_inputs, verified_experiment_inputs,
)
from .data_staging import development_images
from .dataset import CLASSES, filesystem_path, sha256_file, write_csv
from .evaluate import (
    BATCH_SIZE, PREDICTION_COLUMNS, benchmark_development, collect_validation, evaluate_validation,
    exact_macro_f1, history_gaps, independent_metrics, plot_comparison as _plot_comparison, prediction_rows, read_history, read_prediction_scores, reconcile_metrics,
)
from .model import (
    APPROVAL_SOURCE, CLASS_MAPPING, EXPERIMENT_SOURCE, GAP_ID, TOLERANCE, TRANSLATION_ID,
    checked_scores,
)
from .preprocessing import make_dataset, preprocess


BORDER_ROWS = 5
BORDER_GRAY = 128
SHIFT_PIXELS = 6
DIAGNOSTICS = ("border_mask", "shift_left", "shift_right")
SETTINGS = {
    "border_mask": {"top_rows": BORDER_ROWS, "bottom_rows": BORDER_ROWS, "gray_rgb": BORDER_GRAY,
                    "scale_divisor": 255},
    "shift_left": {"horizontal_pixels": -SHIFT_PIXELS, "fill": "nearest_edge"},
    "shift_right": {"horizontal_pixels": SHIFT_PIXELS, "fill": "nearest_edge"},
}
CASE_FIELDS = ("case_id", "image_id", "label", "diagnostic")
SCORE_FIELDS = (
    *CASE_FIELDS, "original_predicted_label", "variant_predicted_label", "prediction_flip",
    "original_true_score", "variant_true_score", "true_score_delta",
    *(f"{prefix}_score_{label}" for prefix in ("original", "variant") for label in CLASSES),
)
VALIDATION_HASHES = {
    "validation-summary.json": "796b30ee18fc31c2cd056c34bf671a1619d31200a67e877c0784c55bc0c7ddc9",
    "diagnostics-plan.json": "590b99c913d9a7c0436d9e5041c320ea2d4cc69545dc5fc911898e3518c80900",
    "diagnostics-frozen.json": "8ef47267d1b6aca744b038677539ad7ad67b972358bde1e33fc83fb58698a031",
    "predictions.csv": "5a0159092d64d81d3affae2b03765051a9ebad686a0da1084c3e46d3e55ff9c5",
    "diagnostics.csv": "8dc6f5d83b37c18baa96f9f7f96e9a6c5527a6434a3c6ceadb202a1d6034e510",
}
BORDER_PLAN = "border_plan.json"
BORDER_FROZEN = "border_frozen.json"
BORDER_PAIRS = "border_pairs.csv"
BORDER_SUMMARY = "border_summary.json"
GRADUAL = "border_gradual"
BORDER_SETTINGS = SETTINGS["border_mask"] | {"outer_to_inner_alpha": [1, 0.8, 0.6, 0.4, 0.2]}
ROW_FIELDS = ("image_id", "label", "relative_path", "file_sha256")


EXPERIMENT_IDS = (GAP_ID, TRANSLATION_ID)
PROBES = (*DIAGNOSTICS, "border_gradual")
RANKING_RULE = "Highest whole-validation macro F1 at six decimals, then fewer parameters, then run ID"


def transform(image, diagnostic):
    """Apply one fixed probe to a copy of a normalized H x W x 3 image."""
    if diagnostic not in DIAGNOSTICS:
        raise ValueError(f"Unknown validation diagnostic: {diagnostic!r}")
    pixels = np.asarray(image)
    if (pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.float32
            or pixels.shape[0] <= 2 * BORDER_ROWS or pixels.shape[1] <= SHIFT_PIXELS
            or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1):
        raise ValueError("Expected a normalized float32 RGB tensor large enough for both probes")
    if diagnostic == "border_mask":
        masked = pixels.copy()
        masked[:BORDER_ROWS] = masked[-BORDER_ROWS:] = np.float32(BORDER_GRAY / 255)
        return masked
    offset = SETTINGS[diagnostic]["horizontal_pixels"]
    source_columns = np.clip(np.arange(pixels.shape[1]) - offset, 0, pixels.shape[1] - 1)
    return pixels[:, source_columns, :]


def gradual_mask(image):
    """Blend only the outer five RGB rows at each vertical edge toward 128/255 gray."""
    # Reuse the hard probe's input validation and guarantee identical geometry and gray.
    hard = transform(image, "border_mask")
    source = np.asarray(image)
    rows = BORDER_ROWS
    alpha = np.asarray(BORDER_SETTINGS["outer_to_inner_alpha"], dtype=np.float32)[:, None, None]
    result = source.copy()
    for region, opacity in ((slice(0, rows), alpha), (slice(-rows, None), alpha[::-1])):
        result[region] = (1 - opacity) * source[region] + opacity * hard[region]
    return result


def _read_pixels(image_root, row, contract):
    relative = Path(row["relative_path"])
    source = (image_root / relative).resolve()
    if relative.is_absolute() or not source.is_relative_to(image_root):
        raise ValueError(f"Image path must stay within the verified validation root: {relative}")
    raw = filesystem_path(source).read_bytes()
    if digest(raw) != row["file_sha256"]:
        raise ValueError(f"Validation image checksum mismatch: {row['image_id']}")
    return preprocess(io.BytesIO(raw), contract).numpy()


def _read_csv(content, fields, name):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != fields:
        raise ValueError(f"Unexpected CSV columns in {name}")
    rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed row in {name}")
    return rows


def _score_vector(row, prefix):
    return [float(row[f"{prefix}{label}"]) for label in CLASSES]


def _paired_scores(content, planned, originals, name):
    rows = _read_csv(content, SCORE_FIELDS, name)
    observed = [{key: row[key] for key in CASE_FIELDS} for row in rows]
    if observed != planned:
        raise ValueError(f"Scored cases in {name} differ from the frozen eligibility order")
    results = {}
    variants = _original_score_rows(
        {row["case_id"]: _score_vector(row, "variant_score_") for row in rows},
        [{"image_id": row["case_id"]} for row in rows],
    )
    for row in rows:
        case_id = row["case_id"]
        original, variant = originals[row["image_id"]], variants[case_id]
        derived = _paired_row(row, original, variant)
        for key in SCORE_FIELDS:
            expected = derived[key]
            actual = float(row[key]) if isinstance(expected, float) else row[key]
            if actual != (str(expected) if isinstance(expected, bool) else expected):
                raise ValueError(f"Inconsistent paired score {key} for {case_id} in {name}")
        results[case_id] = {"original": original.tolist(), "variant": variant.tolist()}
    return results


def _original_score_rows(original_scores, eligible):
    scores = {}
    for image_id in dict.fromkeys(case["image_id"] for case in eligible):
        if image_id not in original_scores:
            raise ValueError(f"Missing original validation scores for {image_id}")
        values = np.asarray(original_scores[image_id], dtype=np.float64)
        if (values.shape != (len(CLASSES),) or not np.isfinite(values).all()
                or values.min() < 0 or values.max() > 1 or abs(values.sum() - 1) > TOLERANCE):
            raise ValueError(f"Invalid original validation scores for {image_id}")
        scores[image_id] = values
    return scores


def _paired_row(case, original, variant):
    row = {key: case[key] for key in CASE_FIELDS}
    class_id = CLASS_MAPPING[row["label"]]
    before, after = int(original.argmax()), int(variant.argmax())
    row.update({
        "original_predicted_label": CLASSES[before],
        "variant_predicted_label": CLASSES[after],
        "prediction_flip": before != after,
        "original_true_score": float(original[class_id]),
        "variant_true_score": float(variant[class_id]),
        "true_score_delta": float(variant[class_id]) - float(original[class_id]),
    })
    for prefix, scores in (("original", original), ("variant", variant)):
        row.update({f"{prefix}_score_{label}": float(scores[i]) for i, label in enumerate(CLASSES)})
    return row


def _group_stats(planned, scored):
    count = len(scored)
    flips = sum(row["prediction_flip"] for row in scored)
    return {
        "planned": len(planned), "eligible": count, "excluded": len(planned) - count,
        "flip_count": flips, "flip_rate": flips / count if count else None,
        "mean_true_score_delta": sum(row["true_score_delta"] for row in scored) / count if count else None,
    }


def _flip_directions(rows):
    return dict(Counter(f"{row['original_predicted_label']}->{row['variant_predicted_label']}"
                        for row in rows if row["prediction_flip"]))


def _group_by_probe(planned, scored, probes, summarize):
    groups = {}
    for probe in probes:
        cases = [row for row in planned if row["diagnostic"] == probe]
        items = [row for row in scored if row["diagnostic"] == probe]
        groups[probe] = {
            "overall": summarize(cases, items),
            "by_class": {label: summarize([row for row in cases if row["label"] == label],
                                          [row for row in items if row["label"] == label]) for label in CLASSES},
        }
    return groups


def _record(directory, name, expected=None):
    content = filesystem_path(directory / name).read_bytes()
    checksum = digest(content)
    if expected is not None and checksum != expected:
        raise ValueError(f"Checksum mismatch for {name}")
    return _object(content, name), checksum


def _archived_validation(directory):
    directory = Path(directory)
    content = {}
    for name, expected in VALIDATION_HASHES.items():
        raw = filesystem_path(directory / record_name(name)).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Archived Phase 7 file differs from its approved SHA-256: {name}")
        content[name] = raw
    summary = _object(content["validation-summary.json"], "validation_summary.json")
    plan = _object(content["diagnostics-plan.json"], "diagnostics_plan.json")
    frozen = _object(content["diagnostics-frozen.json"], "diagnostics_frozen.json")
    if (summary["diagnostic_plan_sha256"] != VALIDATION_HASHES["diagnostics-plan.json"]
            or frozen["plan_sha256"] != VALIDATION_HASHES["diagnostics-plan.json"]
            or summary["predictions_sha256"] != VALIDATION_HASHES["predictions.csv"]
            or plan["identity"] != summary["identity"] | {"predictions_sha256": summary["predictions_sha256"]}
            or plan["settings"] != SETTINGS
            or plan["diagnostics_source_sha256"] != "2b1e1a47ca059f002c1253820883cb09e362962add17d2339b5937d85ce00355"):
        raise ValueError("Archived Phase 7 decisions, identity or diagnostic implementation differs")
    cases = [{key: case[key] for key in CASE_FIELDS} for case in frozen["decisions"]
             if case["decision"] == "include"]
    if Counter(case["diagnostic"] for case in cases) != {"border_mask": 30, "shift_left": 34, "shift_right": 34}:
        raise ValueError("Archived Phase 7 eligibility differs from its approved panel")
    clean = _read_csv(content["predictions.csv"], PREDICTION_COLUMNS, "predictions.csv")
    original = _original_score_rows(
        {row["image_id"]: _score_vector(row, "score_") for row in clean}, clean,
    )
    clean_labels = {row["image_id"]: row["true_class"] for row in clean}
    if (len(clean) != len(original) or len(original) != 329
            or any(clean_labels[case["image_id"]] != case["label"] for case in cases)
            or any(CLASSES[int(original[row["image_id"]].argmax())] != row["predicted_class"] for row in clean)):
        raise ValueError("Archived clean scores differ from the frozen validation labels")
    pairs = _paired_scores(content["diagnostics.csv"], cases, original, "diagnostics.csv")
    return plan, cases, original, pairs, clean_labels, summary


def _border_plan(phase7_plan, cases):
    gradual_cases = [case | {"case_id": f"{case['image_id']}:{GRADUAL}", "diagnostic": GRADUAL}
                     for case in cases if case["diagnostic"] == "border_mask"]
    return {
        "schema_version": 1, "split": "validation", "identity": phase7_plan["identity"],
        "phase7_sha256": VALIDATION_HASHES, "settings": BORDER_SETTINGS,
        "probe_source_sha256": "56cbac5fb714590d65a57161abb8c49923413029cc29ae7be6cb855282d5724b", "cases": gradual_cases,
    }


def _border_cases(directory, expected_frozen_sha256, phase7_plan, cases):
    frozen, frozen_sha256 = _record(directory, BORDER_FROZEN, expected_frozen_sha256)
    plan, plan_sha256 = _record(directory, BORDER_PLAN, frozen["plan_sha256"])
    if any(plan.get(key) != value for key, value in _border_plan(phase7_plan, cases).items()):
        raise ValueError("Frozen border plan differs from the archived Phase 7 panel or approved settings")
    preview_names = {f"border_preview_{label}.png" for label in CLASSES}
    previews = {record_name(name): checksum for name, checksum in plan["preview_files"].items()}
    if previews.keys() != preview_names or any(sha256_file(directory / name) != checksum for name, checksum in previews.items()):
        raise ValueError("Frozen border preview checksum mismatch")
    if sha256_file(directory / "border_review.csv") != frozen["review_sha256"]:
        raise ValueError("Border review differs from the frozen decisions")
    decisions = frozen["decisions"]
    planned = [{key: case[key] for key in CASE_FIELDS} for case in decisions]
    if (frozen["schema_version"] != 1 or not is_sha256(frozen["review_sha256"]) or planned != plan["cases"]
            or any(row["decision"] not in {"include", "exclude"}
                   or not isinstance(row["reason"], str)
                   or (row["decision"] == "exclude" and not row["reason"].strip()) for row in decisions)):
        raise ValueError("Frozen border decisions differ from the reviewed plan")
    eligible = [case for case, decision in zip(planned, decisions, strict=True) if decision["decision"] == "include"]
    return plan, eligible, frozen_sha256, plan_sha256


def _verify_validation_rows(rows, phase7_plan, clean_labels):
    validation = {row["image_id"]: {key: row[key] for key in ROW_FIELDS} for row in rows}
    if (any(row["split"] != "validation" for row in rows) or len(validation) != len(rows)
            or {row["image_id"]: row["label"] for row in rows} != clean_labels
            or digest(json_bytes(validation)) != phase7_plan["validation_assignments_sha256"]
            or any(validation[row["image_id"]] != row for row in phase7_plan["selected"])):
        raise ValueError("Verified staged validation assignments differ from the archived Phase 7 panel")
    return validation


def _separate_evidence(phase7, output):
    if Path(output).resolve().is_relative_to(Path(phase7).resolve()):
        raise ValueError("Choose a Phase 8 output directory outside the archived Phase 7 evidence")


def _intersection_hard(eligible, cases):
    image_ids = {case["image_id"] for case in eligible}
    return [case for case in cases if case["diagnostic"] == "border_mask" and case["image_id"] in image_ids]


def _border_statistics(plan, rows):
    def stats(planned, paired):
        return _group_stats(planned, paired) | {
            "flip_directions": _flip_directions(paired),
            "correct_to_incorrect": sum(row["original_predicted_label"] == row["label"]
                                        and row["variant_predicted_label"] != row["label"] for row in paired),
            "incorrect_to_correct": sum(row["original_predicted_label"] != row["label"]
                                        and row["variant_predicted_label"] == row["label"] for row in paired),
        }

    groups = {}
    for label in (None, *CLASSES):
        planned = [case for case in plan["cases"] if label is None or case["label"] == label]
        hard = stats(planned, [row for row in rows if row["diagnostic"] == "border_mask"
                               and (label is None or row["label"] == label)])
        gradual = stats(planned, [row for row in rows if row["diagnostic"] == GRADUAL
                                  and (label is None or row["label"] == label)])
        groups[label] = {
            "hard": hard, "gradual": gradual,
            "gradual_minus_hard_flip_rate": (gradual["flip_rate"] - hard["flip_rate"]
                                            if gradual["eligible"] else None),
            "gradual_minus_hard_mean_true_score_delta": (
                gradual["mean_true_score_delta"] - hard["mean_true_score_delta"]
                if gradual["eligible"] else None
            ),
        }
    return {"overall": groups[None], "by_class": {label: groups[label] for label in CLASSES}}


def _score_cases(model, cases, staged, image_root, contract, original_scores):
    images = {image_id: _read_pixels(image_root.resolve(), staged[image_id], contract)
              for image_id in dict.fromkeys(case["image_id"] for case in cases)}
    scored = []
    for offset in range(0, len(cases), BATCH_SIZE):
        batch = cases[offset:offset + BATCH_SIZE]
        pixels = [images[case["image_id"]] for case in batch]
        inputs = np.stack([gradual_mask(image) if case["diagnostic"] == GRADUAL
                           else transform(image, case["diagnostic"]) for case, image in zip(batch, pixels, strict=True)])
        for case, variant in zip(batch, checked_scores(model, inputs), strict=True):
            scored.append(_paired_row(case, original_scores[case["image_id"]], variant))
    return scored


def score_frozen_diagnostics(baseline, stage, archive, output):
    """Replay the reviewed baseline cases without editing their frozen decisions."""
    _separate_evidence(archive, output)
    output = filesystem_path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh diagnostic output directory")
    plan, cases, original_scores, _, labels, _ = _archived_validation(archive)
    with tf.device(CPU), validation_inputs(baseline, stage) as inputs:
        model, rows, root, contract, _, _, _ = inputs
        staged = _verify_validation_rows(rows, plan, labels)
        scored = _score_cases(model, cases, staged, root, contract, original_scores)
    require_panel_alignment(cases, scored)
    output.mkdir(parents=True)
    write_csv(output / "diagnostics.csv", scored, SCORE_FIELDS)
    summary = {"case_count": len(scored), "by_diagnostic": _group_by_probe(plan["cases"], scored, DIAGNOSTICS, _group_stats)}
    (output / "diagnostics_summary.json").write_bytes(json_bytes(summary))
    return summary


def verified_panel(phase7, border_dir, expected_frozen_sha256=None):
    """Read the original immutable Phase 7 cases and the reviewed gradual baseline pairs."""
    _separate_evidence(phase7, border_dir)
    directory = Path(border_dir)
    phase7_plan, cases, originals, baseline_pairs, _, phase7_summary = _archived_validation(phase7)
    plan, gradual, frozen_sha256, plan_sha256 = _border_cases(directory, expected_frozen_sha256, phase7_plan, cases)
    summary, summary_sha256 = _record(directory, BORDER_SUMMARY)
    score_content = filesystem_path(directory / BORDER_PAIRS).read_bytes()
    score_sha256 = digest(score_content)
    if (summary["identity"] != plan["identity"] or summary["phase7_sha256"] != VALIDATION_HASHES
            or summary["plan_sha256"] != plan_sha256 or summary["frozen_sha256"] != frozen_sha256
            or summary["scores_sha256"] != score_sha256):
        raise ValueError("Saved border scores differ from the frozen Phase 8 review")
    hard = _intersection_hard(gradual, cases)
    scored = _paired_scores(score_content, [*hard, *gradual], originals, BORDER_PAIRS)
    if any(scored[case["case_id"]] != baseline_pairs[case["case_id"]] for case in hard):
        raise ValueError("Border comparison hard scores differ from the archived Phase 7 pairs")
    rows = [_paired_row(case, originals[case["image_id"]],
                                   np.asarray(scored[case["case_id"]]["variant"]))
            for case in (*hard, *gradual)]
    if summary["intersection"] != _border_statistics(plan, rows):
        raise ValueError("Border summary differs from the saved paired scores")
    return {
        "cases": [*cases, *gradual],
        "planned_cases": [*phase7_plan["cases"], *plan["cases"]],
        "baseline_scores": baseline_pairs | {case["case_id"]: scored[case["case_id"]] for case in gradual},
        "clean_scores": {image_id: scores.tolist() for image_id, scores in originals.items()},
        "clean_metrics": phase7_summary["metrics"],
        "selected": {row["image_id"]: row for row in phase7_plan["selected"]},
        "validation_assignments_sha256": phase7_plan["validation_assignments_sha256"],
        "hashes": VALIDATION_HASHES | {BORDER_PLAN: plan_sha256, BORDER_FROZEN: frozen_sha256,
                                 BORDER_SUMMARY: summary_sha256, BORDER_PAIRS: score_sha256},
    }
def rank_runs(runs):
    """Sort by rounded full-validation F1, size, and stable run ID."""
    return sorted(runs, key=lambda run: (
        -_f1_millionths(run),
        run["parameters"], run["run_id"],
    ))


def _f1_millionths(run):
    return round(exact_macro_f1(run["confusion_matrix"]) * 1_000_000)


def require_panel_alignment(cases, scored):
    expected = [tuple(case[key] for key in CASE_FIELDS) for case in cases]
    observed = [tuple(row[key] for key in CASE_FIELDS) for row in scored]
    if expected != observed or len({case[0] for case in expected}) != len(expected):
        raise ValueError("Scored cases differ from the ordered frozen diagnostic panel")


def _score_panel(model, validation, image_root, contract, original_scores, panel, baseline):
    selected = panel["selected"]
    staged = {row["image_id"]: row for row in validation}
    if any(image_id not in staged or any(staged[image_id].get(key) != value for key, value in row.items())
           for image_id, row in selected.items()):
        raise ValueError("Frozen diagnostic assignments do not match staged validation")
    cases = panel["cases"]
    if {case["image_id"] for case in cases} - set(original_scores):
        raise ValueError("Frozen panel contains IDs outside the validation replay")
    if baseline:
        scored = [
            _paired_row(case, np.asarray(panel["baseline_scores"][case["case_id"]]["original"]),
                        np.asarray(panel["baseline_scores"][case["case_id"]]["variant"]))
            for case in cases
        ]
    else:
        scored = _score_cases(model, cases, selected, image_root, contract, original_scores)
    require_panel_alignment(cases, scored)
    return scored


def _probe_summary(planned, scored):
    def summarize(cases, items):
        return _group_stats(cases, items) | {
            "flip_directions": dict(Counter(
                f"{row['original_predicted_label']}->{row['variant_predicted_label']}"
                for row in items if row["prediction_flip"]
            )),
        }

    summaries = {}
    for probe in PROBES:
        cases = [row for row in planned if row["diagnostic"] == probe]
        items = [row for row in scored if row["diagnostic"] == probe]
        summaries[probe] = {
            "overall": summarize(cases, items),
            "by_class": {label: summarize([row for row in cases if row["label"] == label],
                                          [row for row in items if row["label"] == label]) for label in CLASSES},
        }
    gradual = {row["image_id"]: row for row in scored if row["diagnostic"] == "border_gradual"}
    hard = {row["image_id"]: row for row in scored if row["diagnostic"] == "border_mask"}
    intersection = {}
    for label in ("overall", *CLASSES):
        ids = [image_id for image_id, row in gradual.items() if label == "overall" or row["label"] == label]
        hard_stats = summarize(ids, [hard[image_id] for image_id in ids])
        gradual_stats = summarize(ids, [gradual[image_id] for image_id in ids])
        intersection[label] = {"hard": hard_stats, "gradual": gradual_stats, "mean_delta_difference": (
            gradual_stats["mean_true_score_delta"] - hard_stats["mean_true_score_delta"] if ids else None
        )}
    summaries["border_intersection"] = intersection
    return summaries


def _write_json(path, record):
    path.write_bytes(json_bytes(record))


def _measure(inputs, bundle, train_rows, train_root, panel, work, baseline=False):
    model, validation, image_root, contract, run, history_path, curves_path, verification = inputs
    run_id = run["run_id"]
    destination = work / record_name(run_id)
    destination.mkdir()
    (destination / "history.csv").write_bytes(history_path.read_bytes())
    (destination / "learning_curves.png").write_bytes(curves_path.read_bytes())
    _write_json(destination / "local_verification.json", verification)
    case_ids = [row["image_id"] for row in validation]
    labels = [contract["class_mapping"][row["label"]] for row in validation]
    with tf.device(CPU):
        if baseline:
            if set(case_ids) != set(panel["clean_scores"]):
                raise ValueError("Frozen baseline scores do not cover the validation manifest")
            vectors = np.asarray([panel["clean_scores"][image_id] for image_id in case_ids])
            metrics = verification["archived_validation_metrics"]
        else:
            batches = make_dataset(validation, image_root, contract, "validation")
            metrics, vectors = collect_validation(model, batches, labels)
        independent = independent_metrics(labels, vectors)
        reconciliation = reconcile_metrics(metrics, independent, run["best_validation"])
        measurement = {
            "validation": metrics, "independent_validation": independent, "reconciliation": reconciliation,
            "recorded_colab_validation": run["best_validation"],
        }
        write_csv(destination / "predictions.csv", prediction_rows(validation, vectors), PREDICTION_COLUMNS)
        if not all(reconciliation[key] for key in (
            "independent_passed", "colab_macro_f1_passed", "colab_count_matches", "colab_confusion_matches",
        )):
            _write_json(destination / "metrics.json", measurement)
            raise ValueError(f"{run_id} validation replay discrepancy. See {run_id}/metrics.json")
        train_labels = [contract["class_mapping"][row["label"]] for row in train_rows]
        clean_training = evaluate_validation(
            model, _clean_training_batches(train_rows, train_labels, train_root, contract), train_labels,
        )
        original_scores = dict(zip(case_ids, vectors, strict=True))
        scored = _score_panel(model, validation, image_root, contract, original_scores, panel, baseline)
        timing = benchmark_development(model, validation, image_root, contract, PROVISIONAL_TARGETS["latency"])
    history = read_history(history_path)
    write_csv(destination / "diagnostics.csv", scored, SCORE_FIELDS)
    _write_json(destination / "benchmark.json", timing)
    probe_results = _probe_summary(panel["planned_cases"], scored)
    _write_json(destination / "robustness.json", probe_results)
    clean_gap = {
        "accuracy_gap": clean_training["accuracy"] - metrics["accuracy"],
        "loss_gap": metrics["loss"] - clean_training["loss"],
    }
    _write_json(destination / "metrics.json", measurement | {
        "clean_training": clean_training,
        "clean_gap": clean_gap, "epoch_gaps": history_gaps(history),
    })
    entry = {
        "run_id": run_id, "best_epoch": run["best_epoch"],
        "parameters": verification["trainable_parameters"], "model_bytes": verification["model_bytes"],
        "export_path": str(Path(bundle).resolve()), "export_sha256": verification["bundle_sha256"],
        "checkpoint_sha256": verification["model_sha256"], "split_sha256": run["split_sha256"],
        "contract_sha256": run["contract_sha256"], "class_mapping": contract["class_mapping"],
        "config_sha256": run.get("effective_config_sha256", run["config_sha256"]),
        "source_archive_sha256": run["source_archive_sha256"], "git_revision": run["git_revision"],
        "source_files": run["source_files"], "stage_archive_sha256": run["stage_archive_sha256"],
        "development_manifest_sha256": run["development_manifest_sha256"],
        "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
        "confusion_matrix": metrics["confusion_matrix"], "per_class": metrics["per_class"],
        "clean_gap": clean_gap, "median_ms": timing["median_ms"], "p95_ms": timing["p95_ms"],
        "processor": timing["processor"], "repeated_class_matches": timing["repeated_class_matches"],
        "repeated_max_score_delta": timing["repeated_max_score_delta"], "robustness": probe_results,
    }
    return entry, history


def _clean_training_batches(rows, labels, root, contract):
    """Measure the selected checkpoint on the clean training population in manifest order."""
    for start in range(0, len(rows), 32):
        stop = start + 32
        images = tf.stack([preprocess(root / row["relative_path"], contract) for row in rows[start:stop]])
        yield images, labels[start:stop]


def _release_checks(run):
    targets = PROVISIONAL_TARGETS
    latency = targets["latency"]
    return {
        "development_macro_f1": run["macro_f1"] >= targets["macro_f1_min"],
        "development_accuracy": run["accuracy"] >= targets["accuracy_min"],
        "development_recall": all(run["per_class"][label]["recall"] >= targets["per_class_recall_min"]
                                  for label in CLASSES),
        "benchmark_device": "i5-1335u" in run["processor"].lower(),
        "benchmark_median": run["median_ms"] <= latency["median_ms_max"],
        "benchmark_p95": run["p95_ms"] <= latency["p95_ms_max"],
        "local_repeatability": (run["repeated_class_matches"]
                                and run["repeated_max_score_delta"] <= targets["tolerances"]["repeat_local_scores"]),
    }


def _write_summary(work, ranked, failures, checks, comparable):
    lines = ["# Development comparison", "", RANKING_RULE + ".", ""]
    lines.append(f"Provisional selection {ranked[0]['run_id']}." if comparable else
                 "No candidate passed local verification. TP-18 requires a comparable candidate.")
    lines.extend(["", "| Run | Epoch | Validation F1 | Accuracy | Parameters | Median ms | P95 ms |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for run in ranked:
        lines.append(f"| {run['run_id']} | {run['best_epoch']} | {run['macro_f1_millionths'] / 1_000_000:.6f} | "
                     f"{run['accuracy']:.6f} | {run['parameters']} | {run['median_ms']:.3f} | {run['p95_ms']:.3f} |")
    lines += ["", "[Learning curves](learning_curves.png) ? [Generalization gaps](generalization_gaps.png).",
              "", "The JSON report records clean gaps, per-class metrics, all paired probes and release checks.",
              "Results use one seed and the reviewed development sample."]
    for failure in failures:
        lines.append(f"- {failure['run_id']} was excluded. [Attempt record]({failure['file']})")
    misses = [key for key, value in checks.items() if not value]
    if misses:
        lines.append("Development checks requiring review: " + ", ".join(misses) + ".")
    (work / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _baseline_verification(bundle, phase7, run):
    evidence = load_json(filesystem_path(Path(bundle).with_name("local_verification.json")))
    summary = load_json(filesystem_path(Path(phase7) / "validation_summary.json"))
    check = summary["metric_check"]
    if (evidence["status"] != "passed" or evidence["model_sha256"] != BASELINE_MODEL_SHA256
            or evidence["bundle_sha256"] != BASELINE_EXPORT_SHA256 or evidence["run_id"] != run["run_id"]
            or evidence["split_sha256"] != run["split_sha256"] or evidence["contract_sha256"] != run["contract_sha256"]
            or not 0 <= evidence["max_abs_score_difference"] <= 1e-5
            or not all(check[key] for key in ("independent_passed", "colab_macro_f1_passed",
                                             "colab_count_matches", "colab_confusion_matches"))
            or not check["fixed_reference"]["class_matches"] or not check["fixed_reference"]["scores_within_tolerance"]):
        raise ValueError("The saved baseline parity or validation record does not match the verified export")
    with ZipFile(filesystem_path(bundle)) as archive:
        model_bytes = archive.getinfo("best.keras").file_size
    return evidence | {
        "trainable_parameters": 176859, "model_bytes": model_bytes,
        "archived_validation_metrics": summary["metrics"],
    }


def _candidate_source_identity(run):
    return run["git_revision"], {
        path: checksum for path, checksum in run["source_files"].items()
        if path not in (EXPERIMENT_SOURCE, APPROVAL_SOURCE, LEGACY_APPROVAL_SOURCE)
    }


def compare(baseline, stage, phase7, border_dir, input_dir, candidates, failed_attempts, output,
            expected_frozen_sha256=None):
    """Build a provisional ranking from the frozen reference and verified candidate exports."""
    ids = [run_id for run_id, _, _ in candidates] + [run_id for run_id, _ in failed_attempts]
    if sorted(ids) != sorted(EXPERIMENT_IDS) or not candidates:
        raise ValueError("Record each registered attempt once and provide at least one completed candidate")
    if Path(output).resolve().is_relative_to(Path(phase7).resolve()):
        raise ValueError("Choose a Phase 8 output directory outside the archived Phase 7 evidence")
    output = filesystem_path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Comparison output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    panel = verified_panel(phase7, border_dir, expected_frozen_sha256)
    with TemporaryDirectory(dir=output.parent) as temp:
        scratch = Path(temp)
        work = scratch / "comparison"
        work.mkdir()
        failures = []
        for run_id, path in failed_attempts:
            content = filesystem_path(path).read_bytes()
            record = _object(content, str(path))
            if record.get("run_id") != run_id or record.get("status") not in {"failed", "interrupted", "running"}:
                raise ValueError(f"Expected an incomplete run record for {run_id}")
            filename = f"{record_name(run_id)}_attempt.json"
            failures.append({"run_id": run_id, "status": record["status"], "record_sha256": digest(content),
                             "file": filename})
            (work / filename).write_bytes(content)
        train_root = scratch / "training"
        train_rows = development_images(stage, train_root, "train")
        with validation_inputs(baseline, stage) as inputs:
            verification = _baseline_verification(baseline, phase7, inputs[4])
            entry, history = _measure((*inputs, verification), baseline, train_rows, train_root, panel, work,
                                      baseline=True)
        runs = [entry]
        histories = {entry["run_id"]: history}
        shared_source = None
        for run_id, bundle, expected in sorted(candidates):
            audit_path = Path(input_dir) / record_name(run_id) / "input_audit.json"
            try:
                with verified_experiment_inputs(bundle, expected, stage, audit_path, run_id) as inputs:
                    run = inputs[4]
                    if sha256_file(audit_path.with_name("source.zip")) != run["source_archive_sha256"]:
                        raise ValueError(f"{run_id} source archive differs from the run record")
                    candidate_source = _candidate_source_identity(run)
                    if shared_source is not None and candidate_source != shared_source:
                        raise ValueError("Registered candidates used different common training source")
                    entry, history = _measure(inputs, bundle, train_rows, train_root, panel, work)
            except (OSError, ValueError, KeyError, BadZipFile, tf.errors.OpError) as error:
                filename = f"{record_name(run_id)}_local_failure.json"
                record = {
                    "run_id": run_id, "status": "local_verification_failed", "error": str(error),
                    "export_path": str(Path(bundle).resolve()), "expected_export_sha256": expected,
                }
                _write_json(work / filename, record)
                failures.append(record | {"file": filename, "record_sha256": sha256_file(work / filename)})
                continue
            shared_source = candidate_source
            runs.append(entry)
            histories[run_id] = history
        comparable = len(runs) > 1
        ranked = [run | {"macro_f1_millionths": _f1_millionths(run)} for run in rank_runs(runs)]
        checks = _release_checks(ranked[0]) if comparable else {}
        _plot_comparison(work, ranked, histories)
        _write_summary(work, ranked, failures, checks, comparable)
        comparison = {
            "schema_version": 1, "status": "provisional" if comparable else "blocked", "ranking_rule": RANKING_RULE,
            "rounding": "six decimal places, ties to even", "runs": ranked, "failed_attempts": failures,
            "diagnostic_panel_hashes": panel["hashes"], "development_release_checks": checks,
            "provisional_targets": PROVISIONAL_TARGETS,
        }
        _write_json(work / "comparison.json", comparison)
        if not comparable:
            work.rename(output)
            return {"status": "blocked", "path": str(output / "comparison.json"),
                    "reason": "TP-18 requires at least one locally verified candidate"}
        evidence = {path.relative_to(work).as_posix(): sha256_file(path)
                    for path in sorted(work.rglob("*")) if path.is_file()}
        _write_json(work / "selection.json", {
            "schema_version": 1, "status": "provisional", "winner": ranked[0],
            "ranking_rule": RANKING_RULE, "provisional_targets": PROVISIONAL_TARGETS,
            "development_release_checks": checks, "evidence_sha256": evidence,
        })
        work.rename(output)
    return {"status": "provisional", "winner": ranked[0]["run_id"], "development_release_checks": checks,
            "path": str(output / "selection.json"), "sha256": sha256_file(output / "selection.json")}


def _freeze(selection_path, expected, approval_ref, output):
    selection_path = filesystem_path(selection_path)
    raw = selection_path.read_bytes()
    if digest(raw) != expected or not approval_ref.strip():
        raise ValueError("Explicit owner approval and the matching selection SHA-256 are required")
    selection = _object(raw, "selection")
    identities = _selection_identities(selection)
    checks = _release_checks(selection["winner"])
    if selection.get("development_release_checks") != checks or not all(checks.values()):
        raise ValueError("Proposed release checks require review before approval")
    info = selection["evidence_sha256"]
    root = selection_path.parent.resolve()
    if "comparison.json" not in info:
        raise ValueError("Comparison evidence is missing from selection")
    observed_paths = set()
    for name, checksum in info.items():
        path = comparison_member(root, name)
        if path in observed_paths or sha256_file(path) != checksum:
            raise ValueError(f"Selection evidence checksum mismatch: {name}")
        observed_paths.add(path)
    winner = selection["winner"]
    bundle = filesystem_path(model_export(REPOSITORY, winner["run_id"]))
    if sha256_file(bundle) != identities["export_sha256"]:
        raise ValueError("Selected export checksum mismatch")
    with ZipFile(bundle) as archive:
        if digest(archive.read("best.keras")) != identities["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint checksum mismatch")
    record = {
        "schema_version": 1, "status": "approved", "selection_sha256": expected,
        "approval_ref": approval_ref.strip(), "approved_at": datetime.now(timezone.utc).isoformat(),
        "identities": identities, "targets": selection["provisional_targets"],
    }
    _publish_immutable(output, json_bytes(record))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    comparison = commands.add_parser("compare")
    for name in ("baseline", "stage", "validation-dir", "border-dir", "input-dir", "out"):
        comparison.add_argument(f"--{name}", type=Path, required=True)
    comparison.add_argument("--expected-frozen-sha256")
    comparison.add_argument("--candidate", nargs=3, action="append", default=[], metavar=("RUN_ID", "EXPORT_ZIP", "SHA256"))
    comparison.add_argument("--failed-attempt", nargs=2, action="append", default=[], metavar=("RUN_ID", "RUN_JSON"))
    freeze = commands.add_parser("freeze", help="Record a separately approved selection")
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--expected-sha256", required=True)
    freeze.add_argument("--approval-ref", required=True)
    freeze.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "compare":
            result = compare(args.baseline, args.stage, args.validation_dir, args.border_dir, args.input_dir,
                             args.candidate, args.failed_attempt, args.out, args.expected_frozen_sha256)
        else:
            result = _freeze(args.selection, args.expected_sha256, args.approval_ref, args.out)
    except (OSError, ValueError, KeyError, BadZipFile, tf.errors.OpError) as error:
        parser.exit(1, f"Experiment {args.command} failed: {error}\n")
    print(json_bytes(result).decode("utf-8"))
    if result.get("status") == "blocked":
        parser.exit(1)

if __name__ == "__main__":
    main()
