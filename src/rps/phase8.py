"""Compare registered experiments on development data and record the pre-test gate."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from fractions import Fraction
import math
import os
from pathlib import Path
import platform
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import BadZipFile, ZipFile

from matplotlib.figure import Figure
import numpy as np
import tensorflow as tf

from .artifacts import (
    BASELINE_EXPORT_SHA256, BASELINE_MODEL_SHA256, CPU, _is_sha256, _object,
    development_images, validation_inputs, verified_experiment_inputs,
)
from .dataset import CLASSES, _publish_immutable, filesystem_path, sha256_file, write_csv
from .evaluate import collect_validation, evaluate_validation, independent_metrics
from .experiments import APPROVAL_SOURCE, EXPERIMENT_SOURCE, GAP_ID, TRANSLATION_ID
from .model import checked_scores
from .phase4 import digest, json_bytes, load_json
from .phase8_probes import (
    border_freeze, border_prepare, border_score, gradual_mask, translation_approve,
    translation_preview, verified_panel,
)
from .preprocessing import make_dataset, preprocess
from .validation_analysis import (
    PREDICTION_COLUMNS, SCORE_COLUMNS, reconcile_metrics,
)
from .validation_diagnostics import (
    CASE_FIELDS, DIAGNOSTICS, SCORE_FIELDS, _group_stats, _paired_row, _read_pixels, transform,
)


EXPERIMENT_IDS = (GAP_ID, TRANSLATION_ID)
PROBES = (*DIAGNOSTICS, "border_gradual")
IDENTITY_FIELDS = ("export_sha256", "checkpoint_sha256", "split_sha256", "contract_sha256", "class_mapping")
RANKING_RULE = "Highest whole-validation macro F1 at six decimals, then fewer parameters, then run ID"
PROVISIONAL_TARGETS = {
    "accuracy_min": 0.97, "macro_f1_min": 0.97, "per_class_recall_min": 0.94,
    "latency": {
        "processor": "Intel Core i5-1335U", "median_ms_max": 50, "p95_ms_max": 100,
        "batch_size": 1, "warmup_calls": 10, "passes": 3, "images_per_class": 10,
        "selection": "first ten IDs in each class",
        "boundary": "image file open through unrounded scores and top-class mapping after model preload",
        "p95_method": "nearest rank",
    },
    "tolerances": {
        "independent_metrics": 1e-12, "local_colab_macro_f1": 1e-6,
        "colab_cpu_reference_scores": 1e-5, "repeat_local_scores": 1e-6, "interface_scores": 1e-6,
        "require_exact_top_class": True,
    },
}


def _exact_macro_f1(matrix):
    scores = []
    for index, actual in enumerate(matrix):
        denominator = sum(actual) + sum(row[index] for row in matrix)
        scores.append(Fraction(2 * actual[index], denominator or 1))
    return sum(scores) / len(CLASSES)


def rank_runs(runs):
    """Sort by rounded full-validation F1, size, and stable run ID."""
    return sorted(runs, key=lambda run: (
        -_f1_millionths(run),
        run["parameters"], run["run_id"],
    ))


def _f1_millionths(run):
    return round(_exact_macro_f1(run["confusion_matrix"]) * 1_000_000)


def history_gaps(history):
    return [{
        "epoch": row["epoch"],
        "accuracy_gap": row["train_accuracy"] - row["val_accuracy"],
        "loss_gap": row["val_loss"] - row["train_loss"],
    } for row in history]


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
        needed = dict.fromkeys(case["image_id"] for case in cases)
        root = image_root.resolve()
        images = {image_id: _read_pixels(root, selected[image_id], contract) for image_id in needed}
        scored = []
        for offset in range(0, len(cases), 32):
            batch = cases[offset:offset + 32]
            inputs = np.stack([
                gradual_mask(images[case["image_id"]]) if case["diagnostic"] == "border_gradual"
                else transform(images[case["image_id"]], case["diagnostic"])
                for case in batch
            ])
            for case, variant in zip(batch, checked_scores(model, inputs), strict=True):
                scored.append(_paired_row(case, original_scores[case["image_id"]], variant))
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


def _processor():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def _benchmark(model, rows, image_root, contract):
    limits = PROVISIONAL_TARGETS["latency"]
    ordered = sorted(rows, key=lambda row: row["image_id"])
    per_class = limits["images_per_class"]
    selected = [row for label in CLASSES for row in
                [item for item in ordered if item["label"] == label][:per_class]]
    if len(selected) != len(CLASSES) * per_class:
        raise ValueError("Missing validation images for the batch-one timing panel")
    ids = [row["image_id"] for row in selected]
    paths = [image_root / row["relative_path"] for row in selected]

    def predict(path):
        vector = checked_scores(model, preprocess(path, contract)[None])[0]
        return CLASSES[int(np.argmax(vector))], vector.tolist()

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
        "device": CPU, "python": platform.python_version(), "tensorflow": tf.__version__,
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


def _read_history(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{"epoch": int(row["epoch"])} | {
            key: float(row[key])
            for key in ("train_accuracy", "val_accuracy", "train_loss", "val_loss", "val_macro_f1")
        } for row in csv.DictReader(stream)]


def _write_json(path, record):
    path.write_bytes(json_bytes(record))


def _prediction_rows(rows, vectors):
    return [{
        "image_id": row["image_id"], "true_class": row["label"],
        "predicted_class": CLASSES[int(np.argmax(vector))],
    } | dict(zip(SCORE_COLUMNS, map(float, vector), strict=True)) for row, vector in zip(rows, vectors, strict=True)]


def _measure(inputs, bundle, train_rows, train_root, panel, work, baseline=False):
    model, validation, image_root, contract, run, history_path, curves_path, verification = inputs
    run_id = run["run_id"]
    destination = work / run_id
    destination.mkdir()
    (destination / "history.csv").write_bytes(history_path.read_bytes())
    (destination / "learning-curves.png").write_bytes(curves_path.read_bytes())
    _write_json(destination / "local-verification.json", verification)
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
        write_csv(destination / "predictions.csv", _prediction_rows(validation, vectors), PREDICTION_COLUMNS)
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
        timing = _benchmark(model, validation, image_root, contract)
    history = _read_history(history_path)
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


def _plot_comparison(work, runs, histories):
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
    curves.savefig(work / "learning-curves.png", dpi=140)
    gaps.savefig(work / "generalization-gaps.png", dpi=140)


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
    headline = (f"Provisional ranking winner **{ranked[0]['run_id']}**. Ranking uses {RANKING_RULE.lower()}."
                if comparable else "No candidate passed local verification. TP-18 requires a comparable candidate.")
    lines = [
        "# Phase 8 development comparison", "", headline, "",
        "| Run | Chosen epoch | Validation macro F1 | Accuracy | Parameters | Checkpoint bytes | Median ms | P95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in ranked:
        lines.append(
            f"| {run['run_id']} | {run['best_epoch']} | {run['macro_f1_millionths'] / 1_000_000:.6f} "
            f"| {run['accuracy']:.6f} "
            f"| {run['parameters']} | {run['model_bytes']} | {run['median_ms']:.3f} | {run['p95_ms']:.3f} |",
        )
    lines.extend([
        "", "## Learning and generalization", "",
        "[Epoch learning curves](learning-curves.png) and [epoch generalization gaps](generalization-gaps.png) "
        "mark the selected checkpoint for each run. Logged translation training metrics use augmented batches. "
        "The table below uses the clean training and validation populations at each selected checkpoint.", "",
        "| Run | Train minus validation accuracy | Validation minus train loss |",
        "| --- | ---: | ---: |",
    ])
    for run in ranked:
        gap = run["clean_gap"]
        lines.append(f"| {run['run_id']} | {gap['accuracy_gap']:+.6f} | {gap['loss_gap']:+.6f} |")
    lines.extend([
        "", "## Frozen robustness panel", "",
        "| Run | Probe | Eligible | Label flips | Mean true-class score change |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for run in ranked:
        for probe in PROBES:
            stats = run["robustness"][probe]["overall"]
            delta = stats["mean_true_score_delta"]
            display = "insufficient coverage" if delta is None else f"{delta:+.6f}"
            lines.append(f"| {run['run_id']} | {probe} | {stats['eligible']} | {stats['flip_count']} | {display} |")
    lines.extend([
        "", "| Run | Pairs eligible for both bands | Hard-mask flips | Gradual-mask flips | "
        "Gradual minus hard mean score change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for run in ranked:
        both = run["robustness"]["border_intersection"]["overall"]
        delta = both["mean_delta_difference"]
        display = "insufficient coverage" if delta is None else f"{delta:+.6f}"
        lines.append(f"| {run['run_id']} | {both['hard']['eligible']} | {both['hard']['flip_count']} "
                     f"| {both['gradual']['flip_count']} | {display} |")
    lines.extend([
        "", "Each variant uses identical case IDs across models. The hard-versus-gradual comparison is available "
        "on the shared eligible intersection. Score changes measure response to the tested inputs. "
        "The mask changes both pixels and the transition into the gray band.", "",
        "These results come from one initialization seed and a small development sample with unknown capture-session "
        "identity. Per-class metrics, paired results and raw timings are saved in each run directory.", "",
        "## Attempts and release readiness", "",
    ])
    for run in ranked:
        lines.append(f"- `{run['run_id']}` completed local verification.")
    for failure in failures:
        record = failure["file"]
        lines.append(f"- `{failure['run_id']}` was excluded from ranking. [Attempt record]({record})")
    misses = [key for key, value in checks.items() if not value]
    if misses:
        lines.append("- Proposed feasibility checks requiring review: " + ", ".join(misses) + ".")
    lines.append("- Numerical targets and release approval are pending separate owner sign-off.")
    (work / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _baseline_verification(bundle, phase7, run):
    evidence = load_json(filesystem_path(Path(bundle).with_name("local-verification.json")))
    summary = load_json(filesystem_path(Path(phase7) / "validation-summary.json"))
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
        if path not in (EXPERIMENT_SOURCE, APPROVAL_SOURCE)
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
            filename = f"{run_id}-attempt.json"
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
            audit_path = Path(input_dir) / run_id / "input-audit.json"
            try:
                with verified_experiment_inputs(bundle, expected, stage, audit_path, run_id) as inputs:
                    run = inputs[4]
                    if sha256_file(audit_path.with_name("phase8-source.zip")) != run["source_archive_sha256"]:
                        raise ValueError(f"{run_id} source archive differs from the run record")
                    candidate_source = _candidate_source_identity(run)
                    if shared_source is not None and candidate_source != shared_source:
                        raise ValueError("Registered candidates used different common training source")
                    entry, history = _measure(inputs, bundle, train_rows, train_root, panel, work)
            except (OSError, ValueError, KeyError, BadZipFile, tf.errors.OpError) as error:
                filename = f"{run_id}-local-failure.json"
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


def _selection_identities(selection):
    if selection.get("schema_version") != 1 or selection.get("status") != "provisional":
        raise ValueError("Unsupported selection record")
    winner = selection.get("winner", {})
    identities = {key: winner.get(key) for key in IDENTITY_FIELDS}
    if (any(not _is_sha256(identities[key]) for key in IDENTITY_FIELDS[:-1])
            or identities["class_mapping"] != {label: i for i, label in enumerate(CLASSES)}):
        raise ValueError("Invalid selection identities")
    if selection.get("provisional_targets") != PROVISIONAL_TARGETS:
        raise ValueError("The selection lacks the expected numerical targets and protocols")
    return identities


def load_pretest_approval(approval_path, selection_path, observed_identities, *, expected_sha256=None):
    """Require the human sign-off and verify observed identities before reserve access."""
    approval_path = filesystem_path(approval_path)
    if not approval_path.is_file():
        raise ValueError("Pre-test approval is missing")
    approval_raw = approval_path.read_bytes()
    if expected_sha256 is not None and digest(approval_raw) != expected_sha256:
        raise ValueError("Pre-test approval checksum mismatch")
    approval = _object(approval_raw, "pre-test approval")
    if (approval.get("schema_version") != 1 or approval.get("status") != "approved"
            or not isinstance(approval.get("approval_ref"), str) or not approval["approval_ref"].strip()
            or not isinstance(approval.get("approved_at"), str)):
        raise ValueError("Pre-test approval is incomplete")
    try:
        if datetime.fromisoformat(approval["approved_at"]).tzinfo is None:
            raise ValueError("Approval timestamp requires a time zone")
    except ValueError as error:
        raise ValueError("Pre-test approval timestamp is invalid") from error
    selection_path = filesystem_path(selection_path)
    if not selection_path.is_file():
        raise ValueError("Approved selection is missing")
    raw = selection_path.read_bytes()
    if digest(raw) != approval.get("selection_sha256"):
        raise ValueError("Approved selection checksum mismatch")
    selection = _object(raw, "selection")
    identities = _selection_identities(selection)
    if approval.get("identities") != identities or observed_identities != identities:
        raise ValueError("Observed model or data identities do not match pre-test approval")
    if approval.get("targets") != selection["provisional_targets"]:
        raise ValueError("Pre-test approval targets differ from the approved selection")
    return approval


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
    for name, checksum in info.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != checksum:
            raise ValueError(f"Selection evidence checksum mismatch: {name}")
    bundle = filesystem_path(selection["winner"]["export_path"])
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
    preview = commands.add_parser("translation-preview")
    preview.add_argument("--stage", type=Path, required=True)
    preview.add_argument("--out", type=Path, required=True)
    approve = commands.add_parser("translation-approve")
    approve.add_argument("--dir", type=Path, required=True)
    approve.add_argument("--expected-preview-sha256", required=True)
    approve.add_argument("--approval-ref", required=True)
    prepare = commands.add_parser("border-prepare")
    lock = commands.add_parser("border-freeze")
    score = commands.add_parser("border-score")
    review = commands.add_parser("compare")
    for command in (prepare, score, review):
        for name in ("baseline", "stage", "phase7"):
            command.add_argument(f"--{name}", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    lock.add_argument("--dir", type=Path, required=True)
    lock.add_argument("--expected-plan-sha256", required=True)
    score.add_argument("--dir", type=Path, required=True)
    score.add_argument("--expected-frozen-sha256", required=True)
    review.add_argument("--border-dir", type=Path, required=True)
    review.add_argument("--input-dir", type=Path, required=True)
    review.add_argument("--expected-frozen-sha256", help="Recorded SHA-256 from border-freeze")
    review.add_argument("--candidate", nargs=3, action="append", default=[],
                        metavar=("RUN_ID", "EXPORT_ZIP", "SHA256"))
    review.add_argument("--failed-attempt", nargs=2, action="append", default=[],
                        metavar=("RUN_ID", "RUN_JSON"))
    review.add_argument("--out", type=Path, required=True)
    freeze = commands.add_parser("freeze", help="Record a separately approved final selection")
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--expected-sha256", required=True)
    freeze.add_argument("--approval-ref", required=True)
    freeze.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "translation-preview":
            record = translation_preview(args.stage, args.out)
            result = {"path": str(args.out / "translation-preview.json"), "sha256": record["preview_sha256"]}
        elif args.command == "translation-approve":
            checksum = translation_approve(args.dir, args.expected_preview_sha256, args.approval_ref)
            result = {"path": str(args.dir / "translation-preview-approval.json"), "sha256": checksum}
        elif args.command == "border-prepare":
            record = border_prepare(args.baseline, args.stage, args.phase7, args.out)
            result = {"path": str(args.out / "border-plan.json"), "sha256": record["plan_sha256"]}
        elif args.command == "border-freeze":
            checksum = border_freeze(args.dir, args.expected_plan_sha256)
            result = {"path": str(args.dir / "border-frozen.json"), "sha256": checksum}
        elif args.command == "border-score":
            result = border_score(args.baseline, args.stage, args.phase7, args.dir, args.expected_frozen_sha256)
        elif args.command == "compare":
            result = compare(args.baseline, args.stage, args.phase7, args.border_dir, args.input_dir,
                             args.candidate, args.failed_attempt, args.out, args.expected_frozen_sha256)
        else:
            result = _freeze(args.selection, args.expected_sha256, args.approval_ref, args.out)
    except (OSError, ValueError, KeyError, BadZipFile, tf.errors.OpError) as error:
        parser.exit(1, f"Phase 8 {args.command} failed: {error}\n")
    print(json_bytes(result).decode("utf-8"))
    if result.get("status") == "blocked":
        parser.exit(1)


if __name__ == "__main__":
    main()
