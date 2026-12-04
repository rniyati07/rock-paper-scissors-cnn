"""Freeze visually reviewed Phase 7 validation probes before scoring them."""

import csv
import io
import json
from pathlib import Path
from random import Random

from matplotlib.figure import Figure
import numpy as np
import tensorflow as tf

from .dataset import _publish_immutable, filesystem_path, sha256_file
from .model import CLASS_MAPPING, TOLERANCE, checked_scores
from .phase4 import digest, json_bytes
from .preprocessing import preprocess


PLAN_FILE = "diagnostics-plan.json"
REVIEW_FILE = "diagnostics-review.csv"
FROZEN_FILE = "diagnostics-frozen.json"
SCORES_FILE = "diagnostics.csv"
SUMMARY_FILE = "diagnostics-summary.json"
SEED = 42
IMAGES_PER_CLASS = 12
BATCH_SIZE = 32
BORDER_ROWS = 5
BORDER_GRAY = 128
SHIFT_PIXELS = 6
CLASSES = tuple(sorted(CLASS_MAPPING, key=CLASS_MAPPING.get))
DIAGNOSTICS = ("border_mask", "shift_left", "shift_right")
SETTINGS = {
    "border_mask": {"top_rows": BORDER_ROWS, "bottom_rows": BORDER_ROWS, "gray_rgb": BORDER_GRAY,
                    "scale_divisor": 255},
    "shift_left": {"horizontal_pixels": -SHIFT_PIXELS, "fill": "nearest_edge"},
    "shift_right": {"horizontal_pixels": SHIFT_PIXELS, "fill": "nearest_edge"},
}
CASE_FIELDS = ("case_id", "image_id", "label", "diagnostic")
REVIEW_FIELDS = (*CASE_FIELDS, "decision", "reason")
SCORE_FIELDS = (
    *CASE_FIELDS, "original_predicted_label", "variant_predicted_label", "prediction_flip",
    "original_true_score", "variant_true_score", "true_score_delta",
    *(f"{prefix}_score_{label}" for prefix in ("original", "variant") for label in CLASSES),
)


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


def _cases(selected):
    return [
        {"case_id": f"{row['image_id']}:{diagnostic}", "image_id": row["image_id"],
         "label": row["label"], "diagnostic": diagnostic}
        for row in selected for diagnostic in DIAGNOSTICS
    ]


def _plan(rows, contract, identity):
    if contract["class_mapping"] != CLASS_MAPPING:
        raise ValueError("Diagnostic class mapping differs from the frozen model class mapping")
    validation = {}
    for row in rows:
        if row["split"] == "train":
            continue
        if row["split"] != "validation":
            raise ValueError("Diagnostics require development-only assignments")
        image_id = row["image_id"]
        if not image_id or image_id in validation or row["label"] not in CLASS_MAPPING:
            raise ValueError(f"Invalid or repeated validation image ID or label: {image_id!r}")
        validation[image_id] = {
            key: row[key] for key in ("image_id", "label", "relative_path", "file_sha256")
        }
    rng = Random(SEED)
    selected = []
    for label in CLASSES:
        members = [validation[key] for key in sorted(validation) if validation[key]["label"] == label]
        if len(members) < IMAGES_PER_CLASS:
            raise ValueError(f"Validation requires at least {IMAGES_PER_CLASS} images for {label}")
        selected.extend(rng.sample(members, IMAGES_PER_CLASS))
    return {
        "schema_version": 1,
        "split": "validation",
        "identity": json.loads(json_bytes(identity)),
        "contract_sha256": digest(json_bytes(contract)),
        "diagnostics_source_sha256": sha256_file(__file__),
        "validation_assignments_sha256": digest(json_bytes(validation)),
        "seed": SEED,
        "images_per_class": IMAGES_PER_CLASS,
        "selection_method": "Python random.Random.sample from sorted image IDs in each class, "
                            "using a single seeded generator in model class order",
        "class_order": list(CLASSES),
        "settings": SETTINGS,
        "selected": selected,
        "cases": _cases(selected),
    }


def _read_pixels(image_root, row, contract):
    relative = Path(row["relative_path"])
    source = (image_root / relative).resolve()
    if relative.is_absolute() or not source.is_relative_to(image_root):
        raise ValueError(f"Image path must stay within the verified validation root: {relative}")
    raw = filesystem_path(source).read_bytes()
    if digest(raw) != row["file_sha256"]:
        raise ValueError(f"Validation image checksum mismatch: {row['image_id']}")
    return preprocess(io.BytesIO(raw), contract).numpy()


def _preview_name(label):
    return f"diagnostics-preview-{label}.png"


def _preview(rows, label, image_root, contract):
    figure = Figure(figsize=(10, 1.65 * len(rows)), layout="constrained")
    figure.suptitle(f"Validation diagnostic review — {label}")
    axes = figure.subplots(len(rows), len(DIAGNOSTICS) + 1, squeeze=False)
    names = ("Original", "Mask top and bottom", "Shift left", "Shift right")
    for index, row in enumerate(rows):
        original = _read_pixels(image_root, row, contract)
        variants = [transform(original, diagnostic) for diagnostic in DIAGNOSTICS]
        for axis, pixels, name in zip(axes[index], [original, *variants], names, strict=True):
            axis.imshow(pixels, interpolation="nearest")
            axis.set_title(name if index == 0 else "", fontsize=9)
            axis.set_axis_off()
        axes[index, 0].text(0.5, -0.07, row["image_id"][:12], family="monospace", fontsize=8,
                            ha="center", va="top", transform=axes[index, 0].transAxes)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=120)
    return buffer.getvalue()


def _csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _json_file(path):
    raw = filesystem_path(path).read_bytes()
    return raw, json.loads(raw)


def _verify_previews(output_dir, plan):
    previews = plan["preview_files"]
    if set(previews) != {_preview_name(label) for label in CLASSES}:
        raise ValueError("Unexpected diagnostic preview files")
    for filename, expected in previews.items():
        if sha256_file(output_dir / filename) != expected:
            raise ValueError(f"Diagnostic preview checksum mismatch: {filename}")


def prepare_diagnostics(rows, image_root, contract, output_dir, identity):
    """Publish original/variant preview grids and a blank per-case review CSV."""
    plan = _plan(rows, contract, identity)
    output = filesystem_path(output_dir)
    if (output / PLAN_FILE).is_file():
        _, existing = _json_file(output / PLAN_FILE)
        if any(existing.get(key) != value for key, value in plan.items()):
            raise ValueError("Existing diagnostic plan has different inputs. Use a new output directory.")
        _verify_previews(output, existing)
        if not (output / REVIEW_FILE).is_file():
            raise FileNotFoundError(f"Missing review CSV for diagnostic plan: {output / REVIEW_FILE}")
        return existing
    root = Path(image_root).resolve()
    previews = {}
    for label in CLASSES:
        members = [row for row in plan["selected"] if row["label"] == label]
        content = _preview(members, label, root, contract)
        filename = _preview_name(label)
        _publish_immutable(output / filename, content)
        previews[filename] = digest(content)
    review = [case | {"decision": "", "reason": ""} for case in plan["cases"]]
    _publish_immutable(output / REVIEW_FILE, _csv_bytes(review, REVIEW_FIELDS))
    plan["preview_files"] = previews
    _publish_immutable(output / PLAN_FILE, json_bytes(plan))
    return plan


def _approved_review(raw, cases):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
        raise ValueError("Diagnostic review CSV columns changed")
    planned = {case["case_id"]: case for case in cases}
    reviewed = {}
    for row in reader:
        case_id = row["case_id"]
        if (case_id not in planned or case_id in reviewed or None in row
                or any(row[key] != planned[case_id][key] for key in CASE_FIELDS)
                or row["decision"] is None or row["reason"] is None):
            raise ValueError(f"Unexpected, malformed or repeated diagnostic case: {case_id}")
        decision, reason = row["decision"].strip(), row["reason"].strip()
        if decision not in {"include", "exclude"} or (decision == "exclude" and not reason):
            raise ValueError(f"Record include or exclude, with a reason for every exclusion: {case_id}")
        reviewed[case_id] = planned[case_id] | {"decision": decision, "reason": reason}
    if reviewed.keys() != planned.keys():
        raise ValueError("Diagnostic review CSV is missing planned cases")
    return [reviewed[case["case_id"]] for case in cases]


def freeze_diagnostics(output_dir, expected_plan_sha256):
    """Verify the reviewed plan and publish its immutable scoring approvals."""
    output = filesystem_path(output_dir)
    plan_bytes, plan = _json_file(output / PLAN_FILE)
    if digest(plan_bytes) != expected_plan_sha256:
        raise ValueError("Diagnostic plan differs from the reviewed SHA-256")
    _verify_previews(output, plan)
    review_bytes = (output / REVIEW_FILE).read_bytes()
    decisions = _approved_review(review_bytes, plan["cases"])
    frozen = {"schema_version": 1, "plan_sha256": expected_plan_sha256,
              "review_sha256": digest(review_bytes), "decisions": decisions}
    frozen_bytes = json_bytes(frozen)
    _publish_immutable(output / FROZEN_FILE, frozen_bytes)
    return digest(frozen_bytes)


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


def _groups(decisions, results):
    groups = {}
    for diagnostic in DIAGNOSTICS:
        planned = [case for case in decisions if case["diagnostic"] == diagnostic]
        scored = [row for row in results if row["diagnostic"] == diagnostic]
        groups[diagnostic] = {
            "overall": _group_stats(planned, scored),
            "by_class": {
                label: _group_stats(
                    [case for case in planned if case["label"] == label],
                    [row for row in scored if row["label"] == label],
                )
                for label in CLASSES
            },
        }
    return groups


def score_diagnostics(model, rows, image_root, contract, output_dir, identity,
                      expected_frozen_sha256, original_scores):
    """Score approved variant tensors on CPU and pair them with baseline scores."""
    output = filesystem_path(output_dir)
    frozen_bytes, frozen = _json_file(output / FROZEN_FILE)
    if digest(frozen_bytes) != expected_frozen_sha256:
        raise ValueError("Frozen diagnostic decisions differ from the approved SHA-256")
    plan_bytes, plan = _json_file(output / PLAN_FILE)
    derived = _plan(rows, contract, identity)
    if digest(plan_bytes) != frozen["plan_sha256"] or any(
        plan.get(key) != value for key, value in derived.items()
    ):
        raise ValueError("Diagnostic plan or analysis inputs changed after review")
    _verify_previews(output, plan)
    review_bytes = (output / REVIEW_FILE).read_bytes()
    decisions = frozen["decisions"]
    if (digest(review_bytes) != frozen["review_sha256"]
            or _approved_review(review_bytes, plan["cases"]) != decisions):
        raise ValueError("Diagnostic review decisions changed after freezing")
    eligible = [case for case in decisions if case["decision"] == "include"]
    originals = _original_score_rows(original_scores, eligible)
    root = Path(image_root).resolve()
    selected = {row["image_id"]: row for row in plan["selected"]}
    originals_by_id = {
        image_id: _read_pixels(root, selected[image_id], contract) for image_id in originals
    }
    results = []
    with tf.device("/CPU:0"):
        for offset in range(0, len(eligible), BATCH_SIZE):
            batch = eligible[offset:offset + BATCH_SIZE]
            inputs = np.stack([
                transform(originals_by_id[case["image_id"]], case["diagnostic"])
                for case in batch
            ])
            for case, variant in zip(batch, checked_scores(model, inputs), strict=True):
                results.append(_paired_row(case, originals[case["image_id"]], variant))

    score_bytes = _csv_bytes(results, SCORE_FIELDS)
    summary = {
        "schema_version": 1,
        "identity": plan["identity"],
        "plan_sha256": frozen["plan_sha256"],
        "frozen_sha256": expected_frozen_sha256,
        "scores_sha256": digest(score_bytes),
        "original_scores_subset_sha256": digest(json_bytes({
            image_id: values.tolist() for image_id, values in originals.items()
        })),
        "device": "/CPU:0",
        "batch_size": BATCH_SIZE,
        "by_diagnostic": _groups(decisions, results),
        "interpretation": "These paired changes describe sensitivity on visually eligible validation "
                          "cases. Border masks and translations also change framing or image content, "
                          "so the results cannot isolate reliance on any background cue.",
    }
    _publish_immutable(output / SCORES_FILE, score_bytes)
    _publish_immutable(output / SUMMARY_FILE, json_bytes(summary))
    return summary
