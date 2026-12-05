"""Score ordered splits, select checkpoints, and replay baseline validation."""

from collections import defaultdict
import csv
import json
from importlib.metadata import version
from io import BytesIO
from fractions import Fraction
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from time import perf_counter_ns

import numpy as np
import tensorflow as tf

from .dataset import filesystem_path, sha256_file, write_csv
from .model import CLASS_MAPPING, checked_scores
from .preprocessing import make_dataset, preprocess


CLASS_NAMES = tuple(sorted(CLASS_MAPPING, key=CLASS_MAPPING.get))
CLASS_COUNT = len(CLASS_NAMES)
BATCH_SIZE = 32
METRIC_TOLERANCE = 1e-12
COLAB_MACRO_F1_TOLERANCE = 1e-6
SCORE_COLUMNS = tuple(f"score_{label}" for label in CLASS_NAMES)
PREDICTION_COLUMNS = ("image_id", "true_class", "predicted_class", *SCORE_COLUMNS)


def _labels(values):
    labels = np.asarray(values)
    if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < 0) | (labels >= CLASS_COUNT))):
        raise ValueError("Labels must be a vector of integer class IDs in [0, 2]")
    return labels


def _class_counts(confusion):
    for index in range(CLASS_COUNT):
        true_positives = int(confusion[index, index])
        support = sum(map(int, confusion[index]))
        predicted = sum(map(int, confusion[:, index]))
        yield true_positives, support, predicted


def _f1(true_positives, support, predicted):
    return Fraction(2 * true_positives, (support + predicted) or 1)


def exact_macro_f1(matrix):
    """Compute exact whole-split macro F1 from the three class counts."""
    confusion = np.asarray(matrix)
    if (confusion.shape != (CLASS_COUNT, CLASS_COUNT)
            or not np.issubdtype(confusion.dtype, np.integer) or np.any(confusion < 0)):
        raise ValueError("Confusion matrix must contain 3 ? 3 nonnegative integer counts")
    return sum(_f1(*counts) for counts in _class_counts(confusion)) / CLASS_COUNT


def evaluate_validation(model, dataset, expected_labels):
    """Score each batch once and compute metrics from the full confusion matrix.

    Rows are true classes and columns are predicted classes in frozen ID order.
    ``expected_labels`` contains the validation labels in manifest order.
    """
    return _evaluate(model, dataset, expected_labels)


def collect_validation(model, dataset, expected_labels):
    """Return the full-split metrics and aligned, unrounded scores from one pass."""
    return collect_scores(model, dataset, expected_labels, split_name="Validation")


def collect_scores(model, dataset, expected_labels, *, split_name):
    """Score already verified batches once and retain scores in manifest order."""
    batches = []
    metrics = _evaluate(model, dataset, expected_labels, batches, split_name=split_name)
    return metrics, np.concatenate(batches, axis=0)


def _evaluate(model, dataset, expected_labels, score_batches=None, *, split_name="Validation"):
    if np.asarray(expected_labels).size == 0:
        raise ValueError(f"{split_name} expected labels are empty")
    expected = _labels(expected_labels)
    confusion = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    loss_total = 0.0
    count = 0
    epsilon = tf.keras.backend.epsilon()
    for inputs, batch_labels in dataset:
        labels = _labels(batch_labels)
        end = count + len(labels)
        if len(inputs) != len(labels) or end > len(expected):
            raise ValueError(f"{split_name} sample count does not match expected labels")
        if not np.array_equal(labels, expected[count:end]):
            raise ValueError(f"{split_name} label order differs from the manifest at batch offset {count}")
        scores = checked_scores(model, inputs)
        if score_batches is not None:
            score_batches.append(scores)
        np.add.at(confusion, (labels, scores.argmax(axis=1)), 1)
        true_scores = scores[np.arange(len(labels)), labels].astype(np.float64)
        loss_total -= float(np.log(np.clip(true_scores, epsilon, 1 - epsilon)).sum())
        count = end
    if count != len(expected):
        raise ValueError(f"{split_name} sample count is {count}, expected {len(expected)}")

    per_class = {}
    for name, (true_positives, support, predicted) in zip(CLASS_NAMES, _class_counts(confusion), strict=True):
        per_class[name] = {
            "precision": true_positives / predicted if predicted else 0.0,
            "recall": true_positives / support if support else 0.0,
            "f1": float(_f1(true_positives, support, predicted)),
            "support": support,
        }
    return {
        "count": count,
        "loss": loss_total / count,
        "accuracy": int(np.trace(confusion)) / count,
        "macro_precision": sum(metrics["precision"] for metrics in per_class.values()) / CLASS_COUNT,
        "macro_recall": sum(metrics["recall"] for metrics in per_class.values()) / CLASS_COUNT,
        "macro_f1": float(exact_macro_f1(confusion)),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def independent_metrics(labels, scores):
    """Calculate classification metrics directly from aligned labels and scores."""
    labels = _labels(labels)
    scores = np.asarray(scores)
    if (not len(labels) or scores.shape != (len(labels), CLASS_COUNT)
            or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all()):
        raise ValueError("Expected nonempty labels aligned with finite scores of shape [count, 3]")

    predicted = scores.argmax(axis=1)
    per_class = {}
    for class_id, name in enumerate(CLASS_NAMES):
        actual_class = labels == class_id
        predicted_class = predicted == class_id
        true_positives = int(np.count_nonzero(actual_class & predicted_class))
        support = int(np.count_nonzero(actual_class))
        prediction_count = int(np.count_nonzero(predicted_class))
        per_class[name] = {
            "precision": true_positives / prediction_count if prediction_count else 0.0,
            "recall": true_positives / support if support else 0.0,
            "f1": 2 * true_positives / ((support + prediction_count) or 1),
            "support": support,
        }
    confusion = [
        np.bincount(predicted[labels == class_id], minlength=CLASS_COUNT).tolist()
        for class_id in range(CLASS_COUNT)
    ]
    return {
        "count": len(labels),
        "accuracy": float(np.mean(labels == predicted, dtype=np.float64)),
        "macro_precision": float(np.mean([metrics["precision"] for metrics in per_class.values()])),
        "macro_recall": float(np.mean([metrics["recall"] for metrics in per_class.values()])),
        "macro_f1": float(np.mean([metrics["f1"] for metrics in per_class.values()])),
        "confusion_matrix": confusion,
        "per_class": per_class,
    }


def metric_agreement(metrics, independent, *, tolerance):
    """Compare classification metrics and require exact confusion and support counts."""
    deltas = [abs(metrics[key] - independent[key])
              for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]
    for label in CLASS_NAMES:
        deltas.extend(abs(metrics["per_class"][label][key] - independent["per_class"][label][key])
                      for key in ("precision", "recall", "f1"))
    maximum = max(deltas)
    return {
        "independent_max_abs_delta": maximum,
        "independent_tolerance": tolerance,
        "independent_passed": (
            maximum <= tolerance
            and metrics["count"] == independent["count"]
            and metrics["confusion_matrix"] == independent["confusion_matrix"]
            and all(metrics["per_class"][label]["support"] == independent["per_class"][label]["support"]
                    for label in CLASS_NAMES)
        ),
    }


def best_epoch(records):
    """Return the record with highest exact macro F1, preferring the earliest tie."""
    def selection_key(record):
        return exact_macro_f1(record["validation"]["confusion_matrix"]), -record["epoch"]

    return max(records, key=selection_key)


def _processor():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def benchmark_development(model, rows, image_root, contract, limits):
    ordered = sorted(rows, key=lambda row: row["image_id"])
    per_class = limits["images_per_class"]
    selected = [row for label in CLASS_NAMES for row in
                [item for item in ordered if item["label"] == label][:per_class]]
    if len(selected) != len(CLASS_NAMES) * per_class:
        raise ValueError("Missing validation images for the batch-one timing panel")
    ids = [row["image_id"] for row in selected]
    paths = [image_root / row["relative_path"] for row in selected]

    def predict(path):
        vector = checked_scores(model, preprocess(path, contract)[None])[0]
        return CLASS_NAMES[int(np.argmax(vector))], vector.tolist()

    for path in paths[:limits["warmup_calls"]]:
        predict(path)
    timings = []
    repeatability = defaultdict(list)
    for pass_number in range(1, limits["passes"] + 1):
        for image_id, path in zip(ids, paths, strict=True):
            start = perf_counter_ns()
            top_class, scores = predict(path)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
            repeatability[image_id].append((top_class, scores))
            timings.append({"image_id": image_id, "pass": pass_number, "ms": elapsed_ms,
                            "top_class": top_class, "scores": scores})
    durations = sorted(row["ms"] for row in timings)
    return {
        "panel": [{"image_id": row["image_id"], "label": row["label"], "file_sha256": row["file_sha256"]}
                  for row in selected],
        "timings": timings, "median_ms": statistics.median(durations),
        "p95_ms": durations[math.ceil(0.95 * len(durations)) - 1],
        "processor": _processor(), "logical_cpus": os.cpu_count(), "os": platform.platform(),
        "device": "/CPU:0", "python": platform.python_version(), "tensorflow": tf.__version__,
        "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads(),
        "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads(),
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "TF_ENABLE_ONEDNN_OPTS")},
        "protocol": limits,
        "repeated_class_matches": all(len({label for label, _ in calls}) == 1 for calls in repeatability.values()),
        "repeated_max_score_delta": max(
            max(values) - min(values)
            for calls in repeatability.values() for values in zip(*(scores for _, scores in calls), strict=True)
        ),
    }


def read_history(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{"epoch": int(row["epoch"])} | {
            key: float(row[key])
            for key in ("train_accuracy", "val_accuracy", "train_loss", "val_loss", "val_macro_f1")
        } for row in csv.DictReader(stream)]


NOTEBOOK = "notebooks/05_validation_analysis.ipynb"
VALIDATION_SOURCES = (
    "configs/training/baseline.json", "requirements.txt", "src/rps/artifacts.py", "src/rps/dataset.py",
    "src/rps/evaluate.py", "src/rps/model.py", "src/rps/preprocessing.py", "src/rps/data_staging.py",
)


def reconcile_metrics(metrics, independent, colab):
    """Separate metric implementation agreement from the cross-runtime replay."""
    colab_delta = abs(metrics["macro_f1"] - colab["macro_f1"])
    return {
        **metric_agreement(metrics, independent, tolerance=METRIC_TOLERANCE),
        "colab_macro_f1_abs_delta": colab_delta,
        "colab_macro_f1_tolerance": COLAB_MACRO_F1_TOLERANCE,
        "colab_macro_f1_passed": colab_delta <= COLAB_MACRO_F1_TOLERANCE,
        "colab_count_matches": metrics["count"] == colab["count"],
        "colab_confusion_matches": metrics["confusion_matrix"] == colab["confusion_matrix"],
    }


def _validation_identity(repo_root, run, contract):
    from .artifacts import (
        BASELINE_EXPORT_SHA256, BASELINE_MODEL_SHA256, VALIDATION_STAGE_SHA256, digest, json_bytes, load_json,
    )
    from .data_staging import PACKAGES

    root = Path(repo_root).resolve()
    revision = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()
    notebook = load_json(root / NOTEBOOK)
    workflow = [
        {"id": cell["id"], "type": cell["cell_type"], "source": "".join(cell["source"])}
        for cell in notebook["cells"]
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
        "phase7_source_sha256": {name: sha256_file(root / name) for name in VALIDATION_SOURCES},
        "phase7_notebook_workflow": {"file": NOTEBOOK, "source_sha256": digest(json_bytes(workflow))},
        "phase7_runtime": {
            "python": platform.python_version(), "os": platform.platform(), "device": "/CPU:0",
            "packages": {name: version(name) for name in (*PACKAGES, "matplotlib")},
        },
    }


def _fixed_reference(reference, predictions):
    from .artifacts import PARITY_TOLERANCE

    record = next((row for row in predictions if row["image_id"] == reference["image_id"]), None)
    if record is None:
        raise ValueError("The archived portability reference is missing from the aligned validation predictions")
    local = [record[column] for column in SCORE_COLUMNS]
    delta = float(np.max(np.abs(np.asarray(local) - reference["scores"])))
    colab_class = CLASS_NAMES[reference["top_class_index"]]
    return {
        "image_id": reference["image_id"], "scope_count": 1,
        "local_scores": local, "colab_scores": reference["scores"],
        "local_predicted_class": record["predicted_class"], "colab_predicted_class": colab_class,
        "class_matches": record["predicted_class"] == colab_class,
        "max_abs_score_delta": delta, "score_tolerance": PARITY_TOLERANCE,
        "scores_within_tolerance": delta <= PARITY_TOLERANCE,
    }


def _save_confusion(path, matrix, *, split_label="Validation"):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.5, 5), layout="constrained")
    axes = figure.subplots()
    heatmap = axes.imshow(matrix, cmap="Blues")
    axes.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
             xlabel="Predicted class", ylabel="True class", title=f"{split_label} confusion matrix")
    figure.colorbar(heatmap, ax=axes, label="Images")
    threshold = max(map(max, matrix)) / 2
    for row, counts in enumerate(matrix):
        for col, count in enumerate(counts):
            axes.text(col, row, str(count), ha="center", va="center",
                      color="white" if count > threshold else "black")
    figure.savefig(path, dpi=150)


def _save_errors(output, predictions, images, contract, *, split_label="validation"):
    from matplotlib.figure import Figure

    errors = sorted(
        (row for row in predictions if row["true_class"] != row["predicted_class"]),
        key=lambda row: (row["true_class"], row["predicted_class"], row["image_id"]),
    )
    files = []
    page_size = 12
    starts = range(0, max(1, len(errors)), page_size)
    for page, start in enumerate(starts, start=1):
        records = errors[start:start + page_size]
        height = math.ceil(max(1, len(records)) / 3)
        figure = Figure(figsize=(12, 2.6 * height + 0.4), layout="constrained")
        axes = figure.subplots(height, 3, squeeze=False).ravel()
        figure.suptitle(f"Misclassified {split_label} images ({len(errors)} total)")
        for axis in axes:
            axis.axis("off")
        if not records:
            figure.text(0.5, 0.5, "No misclassifications observed", ha="center")
        for axis, record in zip(axes, records):
            image_id = record["image_id"]
            true_class = record["true_class"]
            predicted_class = record["predicted_class"]
            source = images[image_id]
            axis.imshow(preprocess(BytesIO(source) if isinstance(source, bytes) else source, contract).numpy())
            axis.set_title(
                f"{true_class} → {predicted_class}   {image_id[:12]}\n"
                f"True score {record[f'score_{true_class}']:.3f}   "
                f"Predicted score {record[f'score_{predicted_class}']:.3f}", fontsize=9,
            )
        name = "misclassifications.png" if page == 1 else f"misclassifications_{page:02d}.png"
        figure.savefig(output / name, dpi=150)
        files.append(name)
    return files


def prediction_rows(rows, vectors):
    return [{
        "image_id": row["image_id"], "true_class": row["label"],
        "predicted_class": CLASS_NAMES[int(np.argmax(vector))],
    } | dict(zip(SCORE_COLUMNS, map(float, vector), strict=True)) for row, vector in zip(rows, vectors, strict=True)]


def read_prediction_scores(path, rows, *, expected_sha256=None, split_label="held-out"):
    """Read saved predictions against the verified row order and unrounded scores."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("Baseline prediction file differs from the validation summary")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
            raise ValueError("Saved predictions CSV schema differs")
        predictions = list(reader)
    if ([(row["image_id"], row["true_class"]) for row in predictions]
            != [(row["image_id"], row["label"]) for row in rows]):
        raise ValueError(f"Saved predictions differ from {split_label} manifest order, identity or labels")
    scores = np.array([[float(row[key]) for key in SCORE_COLUMNS] for row in predictions], dtype=np.float64)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Saved prediction scores must be nonempty and finite")
    if [CLASS_NAMES[index] for index in scores.argmax(axis=1)] != [row["predicted_class"] for row in predictions]:
        raise ValueError("Saved top classes disagree with their unrounded scores")
    return scores


def run_validation(baseline_zip, stage_zip, output_dir, repo_root):
    """Replay the approved baseline on the verified validation split and save the evidence."""
    from .artifacts import CPU, json_bytes, load_json, validation_inputs

    output = filesystem_path(output_dir)
    if output.exists():
        raise FileExistsError(f"Choose a fresh validation evidence directory: {output_dir}")
    with tf.device(CPU), validation_inputs(baseline_zip, stage_zip) as inputs:
        model, rows, image_root, contract, run, history_path, curves_path = inputs
        identity = _validation_identity(repo_root, run, contract)
        labels = [contract["class_mapping"][row["label"]] for row in rows]
        batches = make_dataset(rows, image_root, contract, "validation", batch_size=BATCH_SIZE)
        metrics, scores = collect_validation(model, batches, labels)
        independent = independent_metrics(labels, scores)
        colab = run["best_validation"]
        predictions = prediction_rows(rows, scores)
        metric_check = reconcile_metrics(metrics, independent, colab)
        metric_check["fixed_reference"] = _fixed_reference(
            load_json(history_path.with_name("reference.json")), predictions,
        )

        output.mkdir(parents=True, exist_ok=False)
        write_csv(output / "predictions.csv", predictions, PREDICTION_COLUMNS)
        write_csv(output / "per_class.csv", [
            {"class": label} | metrics["per_class"][label] for label in CLASS_NAMES
        ], ("class", "precision", "recall", "f1", "support"))
        _save_confusion(output / "confusion_matrix.png", metrics["confusion_matrix"])
        images = {row["image_id"]: image_root / row["relative_path"] for row in rows}
        galleries = _save_errors(output, predictions, images, contract)
        shutil.copyfile(curves_path, output / "learning_curves.png")
        predictions_hash = sha256_file(output / "predictions.csv")
        history = read_history(history_path)
        summary = {
            "identity": identity, "metrics": metrics, "colab_metrics": colab,
            "independent_metrics": independent, "metric_check": metric_check,
            "sample_coverage": {
                "rows": len(rows), "batches": math.ceil(len(rows) / BATCH_SIZE),
                "batch_size": BATCH_SIZE, "last_batch": len(rows) % BATCH_SIZE or BATCH_SIZE,
                "class_support": {label: metrics["per_class"][label]["support"] for label in CLASS_NAMES},
            },
            "epochs": {"selected": history[run["best_epoch"] - 1], "last": history[-1]},
            "error_gallery_files": galleries,
            "predictions_sha256": predictions_hash,
        }
        _write_validation_report(output, summary)
        (output / "validation_summary.json").write_bytes(json_bytes(summary))
    return summary


def _write_validation_report(output, summary):
    from .artifacts import PARITY_TOLERANCE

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
        "", "Source identities, complete metrics, and coverage are in [validation-summary.json](validation_summary.json).",
        "See the [learning curves](learning_curves.png), [confusion matrix](confusion_matrix.png), and "
        "[class metrics](per_class.csv).",
        "Misclassifications are shown in " + ", ".join(f"[{name}]({name})" for name in summary["error_gallery_files"]) + ".",
    ])
    (output / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_export_history(directory, run, training, files, *, seed=None):
    from .artifacts import FROZEN_COUNTS, HISTORY_FIELDS, VALIDATION_SUPPORT, _require_fields, _unique_keys, is_sha256

    with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != HISTORY_FIELDS or len(reader.fieldnames) != len(HISTORY_FIELDS):
            raise ValueError("History has incompatible columns")
        rows = list(reader)
    epochs = training["epochs"]
    records = json.loads((directory / "epochs.json").read_bytes(), object_pairs_hook=_unique_keys)
    if len(rows) != epochs or not isinstance(records, list) or len(records) != epochs:
        raise ValueError("History does not cover the full epoch budget")
    steps = math.ceil(FROZEN_COUNTS["train"] / training["batch_size"])
    for epoch, (row, record) in enumerate(zip(rows, records, strict=True), start=1):
        counters = {"epoch": epoch, "train_count": FROZEN_COUNTS["train"],
                    "validation_count": FROZEN_COUNTS["validation"], "optimizer_iterations": epoch * steps}
        try:
            _require_fields({key: int(row[key]) for key in counters}, counters, f"History epoch {epoch}")
            rates = [float(row[key]) for key in ("train_accuracy", "val_accuracy", "val_macro_f1")]
            losses = [float(row[key]) for key in ("train_loss", "val_loss")]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid history for epoch {epoch}: {error}") from error
        if (None in row or any(not 0 <= rate <= 1 for rate in rates)
                or any(not math.isfinite(loss) or loss < 0 for loss in losses)):
            raise ValueError(f"Invalid metrics for history epoch {epoch}")
        if not isinstance(record, dict) or not isinstance(record.get("validation"), dict):
            raise ValueError(f"Epoch {epoch} record has no validation metrics")
        _require_fields(record, {"epoch": epoch, "train_count": counters["train_count"],
                                "optimizer_iterations": counters["optimizer_iterations"],
                                "train_accuracy": rates[0], "train_loss": losses[0]}, f"Epoch {epoch} record")
        if seed is not None:
            elapsed = record.get("elapsed_seconds")
            if (record.get("shuffle_seed") != seed + epoch - 1 or type(elapsed) not in (float, int)
                    or not math.isfinite(elapsed) or elapsed <= 0):
                raise ValueError(f"Epoch {epoch} has an invalid shuffle seed or elapsed time")
        validation = record["validation"]
        _require_fields(validation, {"count": counters["validation_count"], "macro_f1": rates[2],
                                    "accuracy": rates[1], "loss": losses[1]}, f"Epoch {epoch} validation")
        confusion = validation.get("confusion_matrix")
        if (not isinstance(confusion, list) or len(confusion) != 3
                or any(not isinstance(counts, list) or len(counts) != 3
                       or any(type(count) is not int or count < 0 for count in counts) for counts in confusion)
                or [sum(counts) for counts in confusion] != VALIDATION_SUPPORT):
            raise ValueError(f"Epoch {epoch} confusion matrix differs from the frozen validation coverage")
        diagonal = [confusion[index][index] for index in range(3)]
        predictions = [sum(column) for column in zip(*confusion, strict=True)]
        accuracy = sum(diagonal) / counters["validation_count"]
        # Recompute from counts with float64 arithmetic, independently of exact rational ranking.
        macro_f1 = sum(2 * correct / (actual + predicted) for correct, actual, predicted
                       in zip(diagonal, VALIDATION_SUPPORT, predictions, strict=True)) / 3
        if abs(accuracy - rates[1]) > METRIC_TOLERANCE or abs(macro_f1 - rates[2]) > METRIC_TOLERANCE:
            raise ValueError(f"Epoch {epoch} accuracy or macro F1 disagrees with its confusion matrix")
        if any(not is_sha256(record.get(key)) for key in ("checkpoint_sha256", "weights_sha256", "optimizer_sha256")):
            raise ValueError(f"Epoch {epoch} record is missing checkpoint state identities")
    best = best_epoch(records)
    _require_fields(run, {"completed_epochs": epochs, "final_epoch": epochs,
                          "best_epoch": best["epoch"], "best_macro_f1": best["validation"]["macro_f1"],
                          "best_validation": best["validation"]}, "Run record")
    _require_fields(files, {"best.keras": best["checkpoint_sha256"],
                            "final.keras": records[-1]["checkpoint_sha256"]}, "Export checkpoint hashes")


def history_gaps(history):
    return [{
        "epoch": row["epoch"],
        "accuracy_gap": row["train_accuracy"] - row["val_accuracy"],
        "loss_gap": row["val_loss"] - row["train_loss"],
    } for row in history]


def plot_comparison(work, runs, histories):
    from matplotlib.figure import Figure

    curves = Figure(figsize=(12, 7), layout="constrained")
    axes = curves.subplots(2, 3).ravel()
    fields = ("train_accuracy", "val_accuracy", "val_macro_f1", "train_loss", "val_loss")
    gaps = Figure(figsize=(10, 4), layout="constrained")
    gap_axes = gaps.subplots(1, 2)
    for run in runs:
        run_id, selected_epoch = run["run_id"], run["best_epoch"]
        history = histories[run_id]
        epochs = [row["epoch"] for row in history]
        for axis, field in zip(axes, fields):
            values = [row[field] for row in history]
            line, = axis.plot(epochs, values, label=run_id)
            axis.scatter(selected_epoch, values[epochs.index(selected_epoch)], color=line.get_color(), s=24)
            axis.set(xlabel="Epoch", title=field.replace("_", " ").capitalize())
        for axis, field, label in zip(
            gap_axes, ("accuracy_gap", "loss_gap"), ("Train accuracy − validation accuracy",
                                                     "Validation loss − train loss"), strict=True,
        ):
            values = [row[field] for row in history_gaps(history)]
            line, = axis.plot(epochs, values, label=run_id)
            axis.scatter(selected_epoch, values[epochs.index(selected_epoch)], color=line.get_color(), s=24)
            axis.set(xlabel="Epoch", title=label)
    axes[-1].set_axis_off()
    axes[0].legend()
    gap_axes[0].legend()
    curves.savefig(work / "learning_curves.png", dpi=140)
    gaps.savefig(work / "generalization_gaps.png", dpi=140)
