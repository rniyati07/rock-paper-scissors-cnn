"""Replay the approved baseline and report validation-only diagnostics."""

import csv
from importlib.metadata import version
import math
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np
import tensorflow as tf
from matplotlib.figure import Figure

from .artifacts import (
    BASELINE_EXPORT_SHA256, BASELINE_MODEL_SHA256, VALIDATION_STAGE_SHA256,
    PARITY_TOLERANCE, validation_inputs,
)
from .dataset import CLASSES, filesystem_path, sha256_file, write_csv
from .evaluate import collect_validation, independent_metrics
from .phase4 import PACKAGES, digest, json_bytes, load_json
from .preprocessing import make_dataset, preprocess
from .validation_diagnostics import prepare_diagnostics, score_diagnostics


METRIC_TOLERANCE = 1e-12
COLAB_MACRO_F1_TOLERANCE = 1e-6
BATCH_SIZE = 32
SCORE_COLUMNS = tuple(f"score_{label}" for label in CLASSES)
PREDICTION_COLUMNS = ("image_id", "true_class", "predicted_class", *SCORE_COLUMNS)
NOTEBOOK = "notebooks/03_validation_analysis.ipynb"
SOURCES = (
    "configs/baseline.json", "requirements.txt", "src/rps/artifacts.py", "src/rps/dataset.py",
    "src/rps/evaluate.py", "src/rps/model.py", "src/rps/preprocessing.py", "src/rps/phase4.py",
    "src/rps/validation_analysis.py", "src/rps/validation_diagnostics.py",
)


def reconcile_metrics(metrics, independent, colab):
    """Separate metric implementation agreement from the cross-runtime replay."""
    deltas = [
        abs(metrics[key] - independent[key])
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    ]
    for label in CLASSES:
        deltas.extend(
            abs(metrics["per_class"][label][key] - independent["per_class"][label][key])
            for key in ("precision", "recall", "f1")
        )
    colab_delta = abs(metrics["macro_f1"] - colab["macro_f1"])
    return {
        "independent_max_abs_delta": max(deltas),
        "independent_tolerance": METRIC_TOLERANCE,
        "independent_passed": (
            max(deltas) <= METRIC_TOLERANCE
            and metrics["count"] == independent["count"]
            and metrics["confusion_matrix"] == independent["confusion_matrix"]
            and all(metrics["per_class"][label]["support"] == independent["per_class"][label]["support"]
                    for label in CLASSES)
        ),
        "colab_macro_f1_abs_delta": colab_delta,
        "colab_macro_f1_tolerance": COLAB_MACRO_F1_TOLERANCE,
        "colab_macro_f1_passed": colab_delta <= COLAB_MACRO_F1_TOLERANCE,
        "colab_count_matches": metrics["count"] == colab["count"],
        "colab_confusion_matches": metrics["confusion_matrix"] == colab["confusion_matrix"],
    }


def _identity(repo_root, run, contract):
    root = Path(repo_root).resolve()
    revision = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()
    notebook = load_json(root / NOTEBOOK)
    workflow = [
        {"id": cell["id"], "type": cell["cell_type"], "source": "".join(cell["source"])}
        for cell in notebook["cells"] if cell.get("id") != "phase7-owner-review"
    ]
    return {
        "run_id": run["run_id"], "best_epoch": run["best_epoch"],
        "export_sha256": BASELINE_EXPORT_SHA256, "checkpoint_sha256": BASELINE_MODEL_SHA256,
        "stage_sha256": VALIDATION_STAGE_SHA256, "split_sha256": run["split_sha256"],
        "contract_sha256": run["contract_sha256"], "config_sha256": run["config_sha256"],
        "development_manifest_sha256": run["development_manifest_sha256"],
        "class_mapping": contract["class_mapping"],
        "phase6_git_revision": run["git_revision"], "phase6_source_sha256": run["source_files"],
        "phase6_runtime": run["runtime"], "phase6_source_archive_sha256": run["source_archive_sha256"],
        "phase7_git_head": revision,
        "phase7_source_sha256": {name: sha256_file(root / name) for name in SOURCES},
        "phase7_notebook_workflow": {"file": NOTEBOOK, "source_sha256": digest(json_bytes(workflow))},
        "phase7_runtime": {
            "python": platform.python_version(), "os": platform.platform(), "device": "/CPU:0",
            "packages": {name: version(name) for name in (*PACKAGES, "matplotlib")},
        },
    }


def _fixed_reference(reference, predictions):
    record = next((row for row in predictions if row["image_id"] == reference["image_id"]), None)
    if record is None:
        raise ValueError("The archived portability reference is missing from the aligned validation predictions")
    local = [record[column] for column in SCORE_COLUMNS]
    delta = float(np.max(np.abs(np.asarray(local) - reference["scores"])))
    colab_class = CLASSES[reference["top_class_index"]]
    return {
        "image_id": reference["image_id"], "scope_count": 1,
        "local_scores": local, "colab_scores": reference["scores"],
        "local_predicted_class": record["predicted_class"], "colab_predicted_class": colab_class,
        "class_matches": record["predicted_class"] == colab_class,
        "max_abs_score_delta": delta, "score_tolerance": PARITY_TOLERANCE,
        "scores_within_tolerance": delta <= PARITY_TOLERANCE,
    }


def _save_confusion(path, matrix):
    figure = Figure(figsize=(6.5, 5), layout="constrained")
    axes = figure.subplots()
    heatmap = axes.imshow(matrix, cmap="Blues")
    axes.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel="Predicted class", ylabel="True class", title="Validation confusion matrix")
    figure.colorbar(heatmap, ax=axes, label="Images")
    threshold = max(map(max, matrix)) / 2
    for row, counts in enumerate(matrix):
        for col, count in enumerate(counts):
            axes.text(col, row, str(count), ha="center", va="center",
                      color="white" if count > threshold else "black")
    figure.savefig(path, dpi=150)


def _save_errors(output, predictions, rows, image_root, contract):
    errors = sorted(
        (row for row in predictions if row["true_class"] != row["predicted_class"]),
        key=lambda row: (row["true_class"], row["predicted_class"], row["image_id"]),
    )
    paths = {row["image_id"]: image_root / row["relative_path"] for row in rows}
    files = []
    page_size = 12
    starts = range(0, max(1, len(errors)), page_size)
    for page, start in enumerate(starts, start=1):
        records = errors[start:start + page_size]
        height = math.ceil(max(1, len(records)) / 3)
        figure = Figure(figsize=(12, 2.6 * height + 0.4), layout="constrained")
        axes = figure.subplots(height, 3, squeeze=False).ravel()
        figure.suptitle(f"Misclassified validation images ({len(errors)} total)")
        for axis in axes:
            axis.axis("off")
        if not records:
            figure.text(0.5, 0.5, "No misclassifications observed", ha="center")
        for axis, record in zip(axes, records):
            image_id = record["image_id"]
            true_class = record["true_class"]
            predicted_class = record["predicted_class"]
            axis.imshow(preprocess(paths[image_id], contract).numpy())
            axis.set_title(
                f"{true_class} → {predicted_class}   {image_id[:12]}\n"
                f"True score {record[f'score_{true_class}']:.3f}   "
                f"Predicted score {record[f'score_{predicted_class}']:.3f}", fontsize=9,
            )
        name = "misclassifications.png" if page == 1 else f"misclassifications-{page:02d}.png"
        figure.savefig(output / name, dpi=150)
        files.append(name)
    return files


def _history_epochs(path, best_epoch):
    with path.open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    keys = ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1")
    rows = [
        {"epoch": int(row["epoch"])} | {key: float(row[key]) for key in keys}
        for row in (history[best_epoch - 1], history[-1])
    ]
    return dict(zip(("selected", "last"), rows, strict=True))


def run_validation(baseline_zip, stage_zip, output_dir, repo_root):
    """Replay all frozen validation predictions once and prepare a blind variant review."""
    output = filesystem_path(output_dir)
    if output.exists():
        raise FileExistsError(f"Choose a fresh validation evidence directory: {output_dir}")
    with tf.device("/CPU:0"), validation_inputs(baseline_zip, stage_zip) as inputs:
        model, rows, image_root, contract, run, history_path, curves_path = inputs
        identity = _identity(repo_root, run, contract)
        labels = [contract["class_mapping"][row["label"]] for row in rows]
        batches = make_dataset(rows, image_root, contract, "validation", batch_size=BATCH_SIZE)
        metrics, scores = collect_validation(model, batches, labels)
        independent = independent_metrics(labels, scores)
        colab = run["best_validation"]
        predictions = [
            {"image_id": row["image_id"], "true_class": row["label"],
             "predicted_class": CLASSES[int(np.argmax(vector))]}
            | dict(zip(SCORE_COLUMNS, [float(score) for score in vector], strict=True))
            for row, vector in zip(rows, scores, strict=True)
        ]
        metric_check = reconcile_metrics(metrics, independent, colab)
        metric_check["fixed_reference"] = _fixed_reference(
            load_json(history_path.with_name("reference.json")), predictions,
        )

        output.mkdir(parents=True, exist_ok=False)
        write_csv(output / "predictions.csv", predictions, PREDICTION_COLUMNS)
        write_csv(output / "per-class.csv", [
            {"class": label} | metrics["per_class"][label] for label in CLASSES
        ], ("class", "precision", "recall", "f1", "support"))
        _save_confusion(output / "confusion-matrix.png", metrics["confusion_matrix"])
        galleries = _save_errors(output, predictions, rows, image_root, contract)
        shutil.copyfile(curves_path, output / "learning-curves.png")
        predictions_hash = sha256_file(output / "predictions.csv")
        diagnostic_identity = identity | {"predictions_sha256": predictions_hash}
        prepare_diagnostics(rows, image_root, contract, output, diagnostic_identity)
        summary = {
            "identity": identity, "metrics": metrics, "colab_metrics": colab,
            "independent_metrics": independent, "metric_check": metric_check,
            "sample_coverage": {
                "rows": len(rows), "batches": math.ceil(len(rows) / BATCH_SIZE),
                "batch_size": BATCH_SIZE, "last_batch": len(rows) % BATCH_SIZE or BATCH_SIZE,
                "class_support": {label: metrics["per_class"][label]["support"] for label in CLASSES},
            },
            "epochs": _history_epochs(history_path, run["best_epoch"]),
            "error_gallery_files": galleries,
            "predictions_sha256": predictions_hash,
            "diagnostic_plan_sha256": sha256_file(output / "diagnostics-plan.json"),
        }
        (output / "validation-summary.json").write_bytes(json_bytes(summary))
        _write_report(output, summary, None, (), ())
    return summary


def _verified_scores(path, expected_sha256, rows):
    if sha256_file(path) != expected_sha256:
        raise ValueError("Baseline prediction file differs from the validation summary")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(PREDICTION_COLUMNS):
            raise ValueError("Baseline prediction columns differ from the approved score order")
        records = list(reader)
    if ([(row["image_id"], row["true_class"]) for row in records]
            != [(row["image_id"], row["label"]) for row in rows]):
        raise ValueError("Baseline predictions differ from the frozen validation manifest order")
    return {row["image_id"]: [float(row[column]) for column in SCORE_COLUMNS] for row in records}


def run_diagnostics(baseline_zip, stage_zip, output_dir, repo_root, expected_frozen_sha256):
    """Score approved variant pairs using the saved original scores."""
    output = filesystem_path(output_dir)
    summary = load_json(output / "validation-summary.json")
    with tf.device("/CPU:0"), validation_inputs(baseline_zip, stage_zip) as inputs:
        model, rows, image_root, contract, run, _, _ = inputs
        identity = _identity(repo_root, run, contract)
        if identity != summary["identity"]:
            raise ValueError("Replay inputs, runtime or analysis source changed since variant preparation")
        predictions_hash = summary["predictions_sha256"]
        scores = _verified_scores(output / "predictions.csv", predictions_hash, rows)
        diagnostic_identity = identity | {"predictions_sha256": predictions_hash}
        return score_diagnostics(
            model, rows, image_root, contract, output, diagnostic_identity, expected_frozen_sha256, scores,
        )


def _write_report(output, summary, diagnostics, observations, hypotheses):
    check = summary["metric_check"]
    metrics = summary["metrics"]
    reference = check["fixed_reference"]
    lines = [
        "# Phase 7 validation analysis",
        "",
        "## Replay measurements",
        "",
        f"- Checkpoint SHA-256 `{summary['identity']['checkpoint_sha256']}`",
        f"- Validation images {metrics['count']} across {summary['sample_coverage']['batches']} batches. "
        f"Accuracy {metrics['accuracy']:.9f}. "
        f"Macro F1 {metrics['macro_f1']:.9f}.",
        f"- Independent calculation maximum absolute difference {check['independent_max_abs_delta']:.3g} "
        f"at tolerance {METRIC_TOLERANCE:g}. Agreement {check['independent_passed']}.",
        f"- Recorded Colab macro F1 {summary['colab_metrics']['macro_f1']:.9f}. "
        f"Absolute difference {check['colab_macro_f1_abs_delta']:.3g} "
        f"at tolerance {COLAB_MACRO_F1_TOLERANCE:g}. Within tolerance {check['colab_macro_f1_passed']}.",
        f"- Colab image count matches {check['colab_count_matches']}. "
        f"Confusion matrix matches {check['colab_confusion_matches']}.",
        f"- Archived reference `{reference['image_id']}`. Class matches {reference['class_matches']}. "
        f"Maximum score difference {reference['max_abs_score_delta']:.3g} at "
        f"the TP-16 tolerance {PARITY_TOLERANCE:g}. Within tolerance {reference['scores_within_tolerance']}.",
        "",
        "Confusion counts compare aggregate outcomes. One archived reference supports per-image comparison "
        "with Colab. The export does not contain the full set of Colab image-level predictions.",
        "",
        "| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Validation macro F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    fields = ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1")
    for name in ("selected", "last"):
        row = summary["epochs"][name]
        lines.append(f"| {row['epoch']} ({name}) | " + " | ".join(f"{row[key]:.6f}" for key in fields) + " |")
    lines.extend([
        "", "Source identities, complete metrics, and coverage are in [validation-summary.json](validation-summary.json).",
        "See the [learning curves](learning-curves.png), [confusion matrix](confusion-matrix.png), and "
        "[class metrics](per-class.csv).",
        "Misclassifications are shown in " + ", ".join(f"[{name}]({name})" for name in summary["error_gallery_files"]) + ".",
        "",
        "## Paired variant measurements", "",
    ])
    if diagnostics is None:
        lines.append("Pending visual review, freeze, and variant scoring.")
    else:
        lines.extend([
            "See [paired scores](diagnostics.csv) and [overall and per-class aggregates](diagnostics-summary.json).",
            "The comparisons use only visually eligible pairs from a small fixed validation sample. "
            "Score changes are sensitivity measurements for the chosen transforms. Model scores are uncalibrated.",
            "",
            "| Diagnostic | Class | Planned | Eligible | Excluded | Flips | Mean true-class score change |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, result in diagnostics["by_diagnostic"].items():
            groups = {"overall": result["overall"]} | {label: result["by_class"][label] for label in CLASSES}
            for label, counts in groups.items():
                delta = counts["mean_true_score_delta"]
                display_delta = "—" if delta is None else f"{delta:+.6f}"
                lines.append(
                    f"| {name} | {label} | {counts['planned']} | {counts['eligible']} | {counts['excluded']} "
                    f"| {counts['flip_count']} | {display_delta} |",
                )
    lines.extend(["", "## Owner observations", ""])
    lines.extend([f"- {item}" for item in observations] or ["Pending owner review of the empirical results."])
    lines.extend(["", "## Hypotheses for later review", ""])
    lines.extend([f"{index}. {item}" for index, item in enumerate(hypotheses, start=1)]
                 or ["Pending owner review and prioritization."])
    (output / "validation-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_review(output_dir, observations, hypotheses):
    """Add the owner's observations and ranked hypotheses after paired scoring."""
    if any(not isinstance(items, (list, tuple)) or not items
           or any(not isinstance(item, str) or not item.strip() for item in items)
           for items in (observations, hypotheses)):
        raise ValueError("Provide measured observations and ranked hypotheses as separate nonempty lists")
    output = filesystem_path(output_dir)
    summary = load_json(output / "validation-summary.json")
    diagnostics = load_json(output / "diagnostics-summary.json")
    _write_report(output, summary, diagnostics, observations, hypotheses)
    return Path(output_dir) / "validation-report.md"
