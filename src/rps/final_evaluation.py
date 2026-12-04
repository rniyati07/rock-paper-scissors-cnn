"""Run the owner-authorized TP-20 evaluation of the frozen baseline on local CPU."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from io import BytesIO, StringIO
import json
import math
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
from zipfile import BadZipFile

import numpy as np
import tensorflow as tf
from matplotlib.figure import Figure

from .artifacts import CPU, REPOSITORY, _verified_local_runtime, compare_reference, validation_inputs
from .dataset import CLASSES, SPLIT_COLUMNS, _is_sha256, _publish_immutable, filesystem_path, sha256_file, write_csv
from .evaluate import collect_scores, collect_validation, independent_metrics, metric_agreement
from .model import checked_scores, signature
from .phase4 import contract_record, digest, json_bytes, load_json
from .phase8 import _benchmark, _prediction_rows, _read_history, load_pretest_approval
from .preprocessing import make_dataset, preprocess
from .validation_analysis import (
    BATCH_SIZE, PREDICTION_COLUMNS, SCORE_COLUMNS, _save_confusion, _save_errors, reconcile_metrics,
)


APPROVAL_SHA256 = "2cd6e87ba666e16ee6ce41c0f4de179111ffca429e36ed8a2e269e94d58bff29"
DATASET_SHA256 = "3ba1e5daf5beba5358afe6f9c2e43ff9040789603e0405a81a50353a3ae2d508"
SPLIT_VERSION = "b5fc922ce16bb57bf33a90859a18e8d17cc37b4f294955b4b63ca4d96a50cacb"
TEST_SUPPORT = {"rock": 109, "paper": 107, "scissors": 112}
IDENTITY_SOURCES = (
    "configs/baseline.json", "configs/data.json", "requirements.txt",
    "src/rps/artifacts.py", "src/rps/dataset.py", "src/rps/evaluate.py", "src/rps/final_evaluation.py",
    "src/rps/model.py", "src/rps/phase4.py", "src/rps/phase8.py", "src/rps/preprocessing.py",
    "src/rps/validation_analysis.py",
)


@contextmanager
def _verified_development(bundle, stage):
    with validation_inputs(bundle, stage) as (model, rows, image_root, contract, run, history, _):
        checkpoint = history.with_name("best.keras")
        identities = {
            "export_sha256": sha256_file(bundle), "checkpoint_sha256": sha256_file(checkpoint),
            "split_sha256": run["split_sha256"], "contract_sha256": digest(json_bytes(contract)),
            "class_mapping": contract["class_mapping"],
        }
        yield identities, model, rows, image_root, contract, run, history, checkpoint


def _frozen_inputs(root, identities, model_contract):
    """Verify the aggregate Phase 4 records without opening the split CSV or raw archive."""
    config = load_json(root / "configs/data.json")
    evidence = filesystem_path(root / "artifacts/data/phase4" / SPLIT_VERSION)
    frozen = (evidence / "frozen.json").read_bytes()
    if frozen != (evidence / "audit.json").read_bytes():
        raise ValueError("Frozen split differs from the reviewed audit")
    split = json.loads(frozen)
    if (config["dataset_id"] != DATASET_SHA256 or split["dataset_id"] != DATASET_SHA256
            or split["split_version"] != SPLIT_VERSION or split["sha256"] != identities["split_sha256"]
            or any(split[key] != config[key] for key in ("inventory_version", "inventory_sha256", "groups_sha256"))
            or split["counts"] != {"train": 1531, "validation": 329, "test": sum(TEST_SUPPORT.values())}
            or split["per_class"]["test"] != TEST_SUPPORT
            or split["cross_split_overlap"] != dict.fromkeys(("image_id", "group_id", "file_sha256", "pixel_sha256"), 0)):
        raise ValueError("Frozen split identity, overlap, or counts differ from the approved split")
    contract_path, contract = contract_record(root, config, split)
    if (contract["contract_sha256"] != identities["contract_sha256"] or contract["contract"] != model_contract
            or contract["contract"]["class_mapping"] != identities["class_mapping"]):
        raise ValueError("Frozen local preprocessing contract differs from the approved checkpoint")
    return split, sha256_file(contract_path)


def _load_reserve(archive, manifest, image_root, split):
    """Authenticate the manifest bytes before parsing and retain the verified image bytes."""
    if sha256_file(archive) != split["dataset_id"]:
        raise ValueError("Frozen dataset archive SHA-256 mismatch")
    content = filesystem_path(manifest).read_bytes()
    if digest(content) != split["sha256"]:
        raise ValueError("Frozen split manifest SHA-256 mismatch")
    reader = csv.DictReader(StringIO(content.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
        raise ValueError("Frozen split manifest schema differs")
    all_rows = list(reader)
    if len({row["image_id"] for row in all_rows}) != len(all_rows):
        raise ValueError("Frozen split contains duplicate image IDs")
    if Counter(row["split"] for row in all_rows) != Counter(split["counts"]):
        raise ValueError("Frozen split manifest partition counts differ")
    if any(set(row) != set(SPLIT_COLUMNS) or any(not value for value in row.values())
           or any(row[key] != split[key] for key in ("dataset_id", "inventory_version", "split_version"))
           or not all(_is_sha256(row[key]) for key in ("image_id", "file_sha256", "pixel_sha256"))
           for row in all_rows):
        raise ValueError("Frozen split manifest contains an invalid row identity")
    rows = [row for row in all_rows if row["split"] == "test"]
    if Counter(row["label"] for row in rows) != split["per_class"]["test"]:
        raise ValueError("Held-out class support differs from the frozen audit")

    root = filesystem_path(image_root).resolve(strict=True)
    paths = set()
    images = {}
    for row in rows:
        relative = row["relative_path"]
        relative_name = PureWindowsPath(relative)
        if relative_name.anchor or ".." in relative_name.parts:
            raise ValueError("Held-out image must have a relative path inside the extracted dataset")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError("Held-out image must have a relative path inside the extracted dataset")
        if path in paths:
            raise ValueError("Held-out manifest contains duplicate image paths")
        paths.add(path)
        payload = path.read_bytes()
        if digest(payload) != row["file_sha256"]:
            raise ValueError(f"Held-out image SHA-256 mismatch for ID {row['image_id']}")
        images[row["image_id"]] = payload
    return rows, images


def _reserve_batches(rows, images, contract, batch_size=BATCH_SIZE):
    mapping = contract["class_mapping"]
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        inputs = tf.stack([preprocess(BytesIO(images[row["image_id"]]), contract) for row in batch])
        yield inputs, np.array([mapping[row["label"]] for row in batch], dtype=np.int32)


def _saved_metrics(path, rows):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
            raise ValueError("Saved predictions CSV schema differs")
        predictions = list(reader)
    if ([(row["image_id"], row["true_class"]) for row in predictions]
            != [(row["image_id"], row["label"]) for row in rows]):
        raise ValueError("Saved predictions differ from held-out manifest order, identity or labels")
    vectors = np.array([[float(row[key]) for key in SCORE_COLUMNS] for row in predictions], dtype=np.float64)
    independent = independent_metrics([CLASSES.index(row["label"]) for row in rows], vectors)
    predicted = [CLASSES[index] for index in vectors.argmax(axis=1)]
    if predicted != [row["predicted_class"] for row in predictions]:
        raise ValueError("Saved top classes disagree with their unrounded scores")
    return independent


def _benchmark_verified(timing, latency):
    processor_id = latency["processor"].rsplit(maxsplit=1)[-1]
    return (
        timing["protocol"] == latency and processor_id.casefold() in timing["processor"].casefold()
        and len(timing["panel"]) == latency["images_per_class"] * len(CLASSES)
        and len(timing["timings"]) == len(timing["panel"]) * latency["passes"]
    )


def _development_checks(output, model, rows, root, contract, run, reference_path, targets):
    reference = load_json(reference_path)
    scores = checked_scores(model, preprocess(reference_path.with_name("reference.png"), contract)[None])[0].tolist()
    delta = compare_reference(scores, reference["scores"], reference["top_class_index"])
    tolerances = targets["tolerances"]
    labels = [contract["class_mapping"][row["label"]] for row in rows]
    batches = make_dataset(rows, root, contract, "validation", batch_size=BATCH_SIZE)
    metrics, vectors = collect_validation(model, batches, labels)
    checks = reconcile_metrics(metrics, independent_metrics(labels, vectors), run["best_validation"])
    timing = _benchmark(model, rows, root, contract)
    (output / "benchmark.json").write_bytes(json_bytes(timing))
    benchmarks_verified = _benchmark_verified(timing, targets["latency"])
    portability = {
        "reference": {"image_id": reference["image_id"], "image_sha256": reference["image_sha256"],
                      "top_class_index": reference["top_class_index"], "local_scores": scores,
                      "colab_scores": reference["scores"], "max_abs_score_delta": delta, "exact_top_class": True},
        "validation_metrics": metrics, "colab_validation_metrics": run["best_validation"],
        "validation_reconciliation": checks, "benchmark_protocol_verified": benchmarks_verified,
        "repeatability_verified": timing["repeated_class_matches"]
        and timing["repeated_max_score_delta"] <= tolerances["repeat_local_scores"],
    }
    (output / "development-verification.json").write_bytes(json_bytes(portability))
    if (delta > tolerances["colab_cpu_reference_scores"]
            or not all(checks[key] for key in ("independent_passed", "colab_count_matches", "colab_confusion_matches"))
            or checks["colab_macro_f1_abs_delta"] > tolerances["local_colab_macro_f1"]
            or not portability["repeatability_verified"] or not benchmarks_verified):
        raise ValueError("Development portability, repeatability, or benchmark protocol verification failed")
    return timing


def _target_checks(metrics, timing, targets):
    return {
        "accuracy": metrics["accuracy"] >= targets["accuracy_min"],
        "macro_f1": metrics["macro_f1"] >= targets["macro_f1_min"],
        **{f"recall_{label}": stats["recall"] >= targets["per_class_recall_min"]
           for label, stats in metrics["per_class"].items()},
        "median_ms": timing["median_ms"] <= targets["latency"]["median_ms_max"],
        "p95_ms": timing["p95_ms"] <= targets["latency"]["p95_ms_max"],
    }


def _report(output, identity, metrics, timing, targets_passed, checks, galleries):
    lines = [
        "# Phase 9 held-out evaluation", "",
        f"Checkpoint `{identity['run_id']}` epoch {identity['best_epoch']}, SHA-256 `{identity['checkpoint_sha256']}`.",
        f"Evaluated {metrics['count']} images on local CPU. Verification passed. "
        f"Performance targets {'met' if targets_passed else 'missed'}.",
        "", "| Metric | Observed |", "| --- | ---: |",
        f"| Accuracy | {metrics['accuracy']:.6f} |",
        f"| Macro precision | {metrics['macro_precision']:.6f} |",
        f"| Macro recall | {metrics['macro_recall']:.6f} |",
        f"| Macro F1 | {metrics['macro_f1']:.6f} |",
        f"| Mean sparse cross-entropy | {metrics['loss']:.6f} |", "",
        "| Class | Precision | Recall | F1 | Support |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, stats in metrics["per_class"].items():
        lines.append(f"| {label} | {stats['precision']:.6f} | {stats['recall']:.6f} | "
                     f"{stats['f1']:.6f} | {stats['support']} |")
    lines.extend([
        "", "Precision, recall and F1 are zero when their denominator is zero. Macro averages weight each class equally.",
        "See the [confusion matrix](confusion-matrix.png) with true classes on rows and predictions on columns.",
        "The [learning curves](learning-curves.png) show the archived training and validation history.",
        "", f"{identity['parameters']:,} parameters and {identity['keras_bytes']:,} bytes in the evaluated .keras file.",
        f"Median latency {timing['median_ms']:.3f} ms, nearest-rank p95 {timing['p95_ms']:.3f} ms. "
        f"The [timing record](benchmark.json) covers {len(timing['timings'])} calls on the fixed validation panel.",
        "", "## Approved target outcomes", "",
        *[f"- {name.replace('_', ' ')} — {'met' if passed else 'missed'}" for name, passed in checks.items()],
        "", "## Error review", "",
        "Owner review is pending. Inspect the local galleries and record visible observations with uncertainty. "
        "Test-informed changes require a separately approved evaluation plan.",
        "", *[f"- [{name}](./{name})" for name in galleries],
        "", "The dataset has a green background and limited capture conditions. Related captures may still span splits. "
        "The results apply to the frozen dataset partition.", "",
    ])
    (output / "evaluation-report.md").write_text("\n".join(lines), encoding="utf-8")


def _save_learning_curves(path, history, selected_epoch):
    rows = _read_history(history)
    figure = Figure(figsize=(12, 4), layout="constrained")
    panels = (
        ("Sparse cross-entropy", ("train_loss", "val_loss")),
        ("Accuracy", ("train_accuracy", "val_accuracy")),
        ("Macro F1", ("val_macro_f1",)),
    )
    epochs = [row["epoch"] for row in rows]
    for axis, (name, keys) in zip(figure.subplots(1, 3), panels, strict=True):
        for key in keys:
            axis.plot(epochs, [row[key] for row in rows], label="Train" if key.startswith("train") else "Validation")
        axis.axvline(selected_epoch, color="0.4", linestyle="--", label=f"Selected epoch {selected_epoch}")
        axis.set(xlabel="Epoch", ylabel=name)
        axis.legend()
    figure.savefig(path, dpi=150)


def _identity(root, identities, approval, split, contract_file_sha256, run, checkpoint, model):
    head = subprocess.check_output(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
                                   cwd=root, text=True).strip()
    return identities | {
        "approval_sha256": APPROVAL_SHA256, "selection_sha256": approval["selection_sha256"],
        "run_id": run["run_id"], "best_epoch": run["best_epoch"],
        "training_seed": load_json(checkpoint.with_name("baseline.json"))["seed"], "split_seed": split["selected_seed"],
        "training_git_revision": run["git_revision"], "training_source_sha256": run["source_files"],
        "training_runtime": run["runtime"], "config_sha256": run["config_sha256"],
        "training_source_archive_sha256": run["source_archive_sha256"],
        "development_manifest_sha256": run["development_manifest_sha256"],
        "dataset_archive_sha256": split["dataset_id"], "split_version": split["split_version"],
        "inventory_sha256": split["inventory_sha256"], "groups_sha256": split["groups_sha256"],
        "local_contract_record_sha256": contract_file_sha256, "stage_archive_sha256": run["stage_archive_sha256"],
        "git_head": head, "evaluation_source_sha256": {name: sha256_file(root / name) for name in IDENTITY_SOURCES},
        "runtime": _verified_local_runtime() | {"device": CPU}, "signature": signature(model),
        "parameters": model.count_params(), "keras_bytes": checkpoint.stat().st_size,
    }


def _write_results(output, identity, model, rows, images, contract, history, timing, targets):
    labels = [contract["class_mapping"][row["label"]] for row in rows]
    metrics, vectors = collect_scores(model, _reserve_batches(rows, images, contract), labels, split_name="Held-out test")
    predictions = _prediction_rows(rows, vectors)
    csv_path = output / "predictions.csv"
    write_csv(csv_path, predictions, PREDICTION_COLUMNS)
    independent = _saved_metrics(csv_path, rows)
    agreement = metric_agreement(metrics, independent, tolerance=targets["tolerances"]["independent_metrics"])
    result = {
        "schema_version": 1, "verification_status": "passed" if agreement["independent_passed"] else "failed",
        "identity": identity, "metrics": metrics, "independent_metrics": independent, "metric_agreement": agreement,
        "sample_coverage": {"rows": len(rows), "batch_size": BATCH_SIZE, "batches": math.ceil(len(rows) / BATCH_SIZE),
                            "last_batch_size": len(rows) % BATCH_SIZE or BATCH_SIZE},
        "predictions_sha256": sha256_file(csv_path), "approved_targets": targets,
    }
    if not agreement["independent_passed"]:
        (output / "metrics.json").write_bytes(json_bytes(result))
        raise ValueError("Held-out classification metric reconciliation failed")
    checks = _target_checks(metrics, timing, targets)
    result.update(targets_passed=all(checks.values()), target_checks=checks)
    (output / "metrics.json").write_bytes(json_bytes(result))
    write_csv(output / "per-class.csv", [{"class": label} | stats for label, stats in metrics["per_class"].items()],
              ("class", "precision", "recall", "f1", "support"))
    _save_confusion(output / "confusion-matrix.png", metrics["confusion_matrix"], split_label="Held-out test")
    saved_history = output / "history.csv"
    shutil.copyfile(history, saved_history)
    _save_learning_curves(output / "learning-curves.png", saved_history, identity["best_epoch"])
    galleries = _save_errors(output, predictions, images, contract, split_label="held-out test")
    _report(output, identity, metrics, timing, result["targets_passed"], checks, galleries)
    return result, galleries


def _now():
    return datetime.now(timezone.utc).isoformat()


def run_evaluation(approval_path, selection_path, bundle, stage, output, authorization_ref, *, repository=REPOSITORY):
    if not authorization_ref.strip():
        raise ValueError("Reference the separate owner authorization for reserved test evaluation")
    root = Path(repository).resolve()
    allowed_output = root / "artifacts/model/phase9"
    destination = Path(output).resolve()
    if destination.parent != allowed_output:
        raise ValueError("Choose an unused direct subdirectory under artifacts/model/phase9")
    output = filesystem_path(output)
    output.mkdir(parents=True, exist_ok=False)
    started_at = _now()
    try:
        approval_path, selection_path, bundle, stage = (
            Path(path).resolve() for path in (approval_path, selection_path, bundle, stage)
        )
        if any(not path.is_relative_to(root / "artifacts") for path in (approval_path, selection_path, bundle, stage)):
            raise ValueError("Approval, selection, model and development stage must be under the local artifacts directory")
        with tf.device(CPU), _verified_development(bundle, stage) as developed:
            identities, model, rows, image_root, contract, run, history, checkpoint = developed
            approval = load_pretest_approval(approval_path, selection_path, identities, expected_sha256=APPROVAL_SHA256)
            split, contract_digest = _frozen_inputs(root, identities, contract)
            identity = _identity(root, identities, approval, split, contract_digest, run, checkpoint, model)
            targets = approval["targets"]
            timing = _development_checks(output, model, rows, image_root, contract, run,
                                         checkpoint.with_name("reference.json"), targets)
            raw = root / "data/raw" / DATASET_SHA256
            manifest = root / "data/manifests" / DATASET_SHA256 / "splits" / SPLIT_VERSION / "split.csv"
            _publish_immutable(output / "reserve-start.json", json_bytes({
                "started_at": started_at, "reserve_access_started_at": _now(),
                "authorization_ref": authorization_ref.strip(), "identity": identity,
            }))
            test_rows, images = _load_reserve(raw / "archive.zip", manifest, raw / "extracted", split)
            (output / "input-verification.json").write_bytes(json_bytes({
                "identity": identity, "verified_test_image_hashes": len(images), "frozen_class_support": TEST_SUPPORT,
            }))
            result, galleries = _write_results(output, identity, model, test_rows, images, contract,
                                               history, timing, targets)
        names = (
            "reserve-start.json", "input-verification.json", "development-verification.json", "benchmark.json",
            "metrics.json", "predictions.csv", "per-class.csv", "confusion-matrix.png", "history.csv", "learning-curves.png",
            *galleries, "evaluation-report.md",
        )
        summary = {
            "schema_version": 1, "completed_at": _now(), "verification_status": result["verification_status"],
            "targets_passed": result["targets_passed"], "target_checks": result["target_checks"],
            "run_id": identity["run_id"], "best_epoch": identity["best_epoch"],
            "checkpoint_sha256": identity["checkpoint_sha256"], "test_count": result["metrics"]["count"],
            "accuracy": result["metrics"]["accuracy"], "macro_f1": result["metrics"]["macro_f1"],
            "median_ms": timing["median_ms"], "p95_ms": timing["p95_ms"],
            "files": {name: sha256_file(output / name) for name in names},
        }
        _publish_immutable(output / "completed.json", json_bytes(summary))
    except (Exception, KeyboardInterrupt) as error:
        _publish_immutable(output / "failure.json", json_bytes({
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "at": _now(), "reserve_access_started": (output / "reserve-start.json").is_file(),
            "error": str(error) or type(error).__name__,
        }))
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Verify approved inputs and score the held-out split once")
    for name in ("approval", "selection", "bundle", "stage", "out"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--authorization-ref", required=True, help="Reference to separate owner approval for reserve access")
    args = parser.parse_args()
    try:
        summary = run_evaluation(args.approval, args.selection, args.bundle, args.stage, args.out, args.authorization_ref)
    except (OSError, ValueError, KeyError, BadZipFile, tf.errors.OpError) as error:
        parser.exit(1, f"TP-20 execution failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "TP-20 execution interrupted. Preserve the attempt directory.\n")
    print(json_bytes(summary).decode("utf-8"))


if __name__ == "__main__":
    main()
