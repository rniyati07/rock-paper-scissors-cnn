"""Prepare and verify the reviewed development probes for Phase 8."""

from collections import Counter
import csv
import io
from pathlib import Path
import platform
from random import Random
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
import numpy as np
import tensorflow as tf

from . import preprocessing, validation_diagnostics as diagnostics
from .artifacts import (
    BASELINE_EXPORT_SHA256, BASELINE_MODEL_SHA256, CPU, REPOSITORY, VALIDATION_STAGE_SHA256,
    _is_sha256, _object, _verified_local_runtime, development_images, validation_inputs,
)
from .dataset import _publish_immutable, filesystem_path, sha256_file
from .experiments import TRANSLATION_ID, TRANSLATION_SETTINGS, translation_approval
from .model import CLASS_MAPPING, checked_scores
from .phase4 import digest, json_bytes, load_json
from .validation_analysis import PREDICTION_COLUMNS


PHASE7_HASHES = {
    "validation-summary.json": "796b30ee18fc31c2cd056c34bf671a1619d31200a67e877c0784c55bc0c7ddc9",
    "diagnostics-plan.json": "590b99c913d9a7c0436d9e5041c320ea2d4cc69545dc5fc911898e3518c80900",
    "diagnostics-frozen.json": "8ef47267d1b6aca744b038677539ad7ad67b972358bde1e33fc83fb58698a031",
    "predictions.csv": "5a0159092d64d81d3affae2b03765051a9ebad686a0da1084c3e46d3e55ff9c5",
    "diagnostics.csv": "8dc6f5d83b37c18baa96f9f7f96e9a6c5527a6434a3c6ceadb202a1d6034e510",
}
TRANSLATION_PNG = "translation-preview.png"
TRANSLATION_JSON = "translation-preview.json"
TRANSLATION_APPROVAL = "translation-preview-approval.json"
TRANSLATION_SEED = 42
TRAIN_PER_CLASS = 2
TRANSLATION_NEAR_BOUND = 0.9
BORDER_PLAN = "border-plan.json"
BORDER_REVIEW = "border-review.csv"
BORDER_FROZEN = "border-frozen.json"
BORDER_PAIRS = "border-pairs.csv"
BORDER_SUMMARY = "border-summary.json"
GRADUAL = "border_gradual"
BORDER_SETTINGS = diagnostics.SETTINGS["border_mask"] | {"outer_to_inner_alpha": [1, 0.8, 0.6, 0.4, 0.2]}
ROW_FIELDS = ("image_id", "label", "relative_path", "file_sha256")
CLASSES = diagnostics.CLASSES


def _record(directory, name, expected=None):
    content = filesystem_path(directory / name).read_bytes()
    checksum = digest(content)
    if expected is not None and checksum != expected:
        raise ValueError(f"Checksum mismatch for {name}")
    return _object(content, name), checksum


def _approved_inputs():
    baseline = load_json(REPOSITORY / "configs/baseline.json")
    contract = load_json(REPOSITORY / "configs/data.json")["contract"]
    if (baseline["stage_archive_sha256"] != VALIDATION_STAGE_SHA256
            or digest(json_bytes(contract)) != baseline["contract_sha256"]
            or contract["class_mapping"] != CLASS_MAPPING):
        raise ValueError("Local configuration differs from the approved Phase 4 input contract")
    return baseline, contract


def _runtime():
    return _verified_local_runtime() | {"device": CPU, "os": platform.platform()}


def _preview_figure(rows, columns, root, contract, variants, title):
    figure = Figure(figsize=(2.3 * len(columns), 1.8 * len(rows)), layout="constrained")
    figure.suptitle(title)
    axes = figure.subplots(len(rows), len(columns), squeeze=False)
    for index, (cells, row) in enumerate(zip(axes, rows, strict=True)):
        pixels = diagnostics._read_pixels(root, row, contract)
        for cell, heading, view in zip(cells, columns, (pixels, *variants(pixels)), strict=True):
            cell.imshow(view, interpolation="nearest")
            cell.set_title(heading if index == 0 else "", fontsize=9)
            cell.set_axis_off()
        cells[0].text(0.5, -0.09, f"{row['label']}  {row['image_id'][:12]}",
                      ha="center", va="top", fontsize=8, transform=cells[0].transAxes)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=135)
    return buffer.getvalue()


def _translation_draws():
    # Match augment_image's stateless RNG and pick the first near-bound draw in each quadrant.
    quadrants = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    selected = {}
    for step in range(20_000):
        seed = [TRANSLATION_SEED, step]
        draws = tf.random.stateless_uniform([6], seed, minval=-1., maxval=1.).numpy()
        dx, dy = map(float, draws[2:4])
        if min(abs(dx), abs(dy)) < TRANSLATION_NEAR_BOUND:
            continue
        quadrant = (1 if dx > 0 else -1, 1 if dy > 0 else -1)
        selected.setdefault(quadrant, {"seed": seed,
                                      "dx_fraction": dx * TRANSLATION_SETTINGS["translation_fraction"],
                                      "dy_fraction": dy * TRANSLATION_SETTINGS["translation_fraction"]})
        if len(selected) == len(quadrants):
            return [selected[quadrant] for quadrant in quadrants]
    raise ValueError("Could not find every near-bound translation quadrant")


def _translation_identity(baseline):
    return {
        "schema_version": 1, "experiment_id": TRANSLATION_ID,
        "stage_sha256": VALIDATION_STAGE_SHA256, "contract_sha256": baseline["contract_sha256"],
        "split_sha256": baseline["split_sha256"], "settings": TRANSLATION_SETTINGS,
    }


def translation_preview(stage, output):
    """Render six original TRAIN examples and four near-bound translations per example."""
    baseline, contract = _approved_inputs()
    directory = Path(output)
    local_runtime = _runtime()
    with TemporaryDirectory() as temporary, tf.device(CPU):
        root = Path(temporary).resolve() / "train"
        rows = development_images(stage, root, "train")
        if any(row["split"] != "train" for row in rows):
            raise ValueError("Translation previews require only training assignments")
        rng = Random(TRANSLATION_SEED)
        ordered = sorted(rows, key=lambda row: row["image_id"])
        selected = [row for label in CLASSES for row in rng.sample(
            [row for row in ordered if row["label"] == label], TRAIN_PER_CLASS,
        )]
        draws = _translation_draws()
        columns = ["Original", *[f"dx {draw['dx_fraction']:+.2%}\ndy {draw['dy_fraction']:+.2%}"
                                  for draw in draws]]
        preview = _preview_figure(
            selected, columns, root, contract,
            lambda image: [preprocessing.augment_image(tf.convert_to_tensor(image), TRANSLATION_SETTINGS,
                                                       draw["seed"]).numpy() for draw in draws],
            "Training translation preview",
        )
    record = _translation_identity(baseline) | {
        "split": "train", "seed": TRANSLATION_SEED, "images_per_class": TRAIN_PER_CLASS,
        "near_bound_min_fraction_of_limit": TRANSLATION_NEAR_BOUND,
        "selected": selected, "draws": draws, "preview_png_sha256": digest(preview),
        "preprocessing_sha256": sha256_file(preprocessing.__file__), "runtime": local_runtime,
    }
    content = json_bytes(record)
    _publish_immutable(directory / TRANSLATION_PNG, preview)
    _publish_immutable(directory / TRANSLATION_JSON, content)
    return record | {"preview_sha256": digest(content)}


def verify_translation_preview(directory, expected_preview_sha256):
    """Check the reviewed preview bytes, frozen inputs and exact translation settings."""
    if not _is_sha256(expected_preview_sha256):
        raise ValueError("Supply the reviewed translation preview SHA-256")
    directory = Path(directory)
    baseline, _ = _approved_inputs()
    preview, checksum = _record(directory, TRANSLATION_JSON, expected_preview_sha256)
    expected = _translation_identity(baseline) | {
        "split": "train", "seed": TRANSLATION_SEED, "images_per_class": TRAIN_PER_CLASS,
        "near_bound_min_fraction_of_limit": TRANSLATION_NEAR_BOUND,
        "preprocessing_sha256": sha256_file(preprocessing.__file__),
    }
    if (json_bytes({key: preview.get(key) for key in expected}) != json_bytes(expected)
            or sha256_file(directory / TRANSLATION_PNG) != preview["preview_png_sha256"]):
        raise ValueError("Reviewed translation preview bytes, inputs or settings changed")
    selected = preview["selected"]
    if (Counter(row["label"] for row in selected) != dict.fromkeys(CLASSES, TRAIN_PER_CLASS)
            or len({row["image_id"] for row in selected}) != len(selected)
            or any(row["split"] != "train" for row in selected)):
        raise ValueError("Translation preview must show two distinct training images per class")
    with tf.device(CPU):
        if preview["draws"] != _translation_draws():
            raise ValueError("Translation preview draws differ from the approved seed and bounds")
    return checksum


def translation_approve(directory, expected_preview_sha256, approval_ref):
    """Pin the reviewed translation preview and the experiment's exact settings."""
    directory = Path(directory)
    checksum = verify_translation_preview(directory, expected_preview_sha256)
    baseline, _ = _approved_inputs()
    approval = _translation_identity(baseline) | {"preview_sha256": checksum, "approval_ref": approval_ref}
    translation_approval(approval, baseline)
    content = json_bytes(approval)
    _publish_immutable(directory / TRANSLATION_APPROVAL, content)
    return digest(content)


def gradual_mask(image):
    """Blend only the outer five RGB rows at each vertical edge toward 128/255 gray."""
    # Reuse the hard probe's input validation and guarantee identical geometry and gray.
    hard = diagnostics.transform(image, "border_mask")
    source = np.asarray(image)
    rows = diagnostics.BORDER_ROWS
    alpha = np.asarray(BORDER_SETTINGS["outer_to_inner_alpha"], dtype=np.float32)[:, None, None]
    result = source.copy()
    for region, opacity in ((slice(0, rows), alpha), (slice(-rows, None), alpha[::-1])):
        result[region] = (1 - opacity) * source[region] + opacity * hard[region]
    return result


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
    rows = _read_csv(content, diagnostics.SCORE_FIELDS, name)
    observed = [{key: row[key] for key in diagnostics.CASE_FIELDS} for row in rows]
    if observed != planned:
        raise ValueError(f"Scored cases in {name} differ from the frozen eligibility order")
    results = {}
    variants = diagnostics._original_score_rows(
        {row["case_id"]: _score_vector(row, "variant_score_") for row in rows},
        [{"image_id": row["case_id"]} for row in rows],
    )
    for row in rows:
        case_id = row["case_id"]
        original, variant = originals[row["image_id"]], variants[case_id]
        derived = diagnostics._paired_row(row, original, variant)
        for key in diagnostics.SCORE_FIELDS:
            expected = derived[key]
            actual = float(row[key]) if isinstance(expected, float) else row[key]
            if actual != (str(expected) if isinstance(expected, bool) else expected):
                raise ValueError(f"Inconsistent paired score {key} for {case_id} in {name}")
        results[case_id] = {"original": original.tolist(), "variant": variant.tolist()}
    return results


def _phase7(directory):
    directory = Path(directory)
    content = {}
    for name, expected in PHASE7_HASHES.items():
        raw = filesystem_path(directory / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Archived Phase 7 file differs from its approved SHA-256: {name}")
        content[name] = raw
    summary = _object(content["validation-summary.json"], "validation-summary.json")
    plan = _object(content["diagnostics-plan.json"], "diagnostics-plan.json")
    frozen = _object(content["diagnostics-frozen.json"], "diagnostics-frozen.json")
    if (summary["diagnostic_plan_sha256"] != PHASE7_HASHES["diagnostics-plan.json"]
            or frozen["plan_sha256"] != PHASE7_HASHES["diagnostics-plan.json"]
            or summary["predictions_sha256"] != PHASE7_HASHES["predictions.csv"]
            or plan["identity"] != summary["identity"] | {"predictions_sha256": summary["predictions_sha256"]}
            or plan["settings"] != diagnostics.SETTINGS
            or plan["diagnostics_source_sha256"] != sha256_file(diagnostics.__file__)):
        raise ValueError("Archived Phase 7 decisions, identity or diagnostic implementation differs")
    cases = [{key: case[key] for key in diagnostics.CASE_FIELDS} for case in frozen["decisions"]
             if case["decision"] == "include"]
    if Counter(case["diagnostic"] for case in cases) != {"border_mask": 30, "shift_left": 34, "shift_right": 34}:
        raise ValueError("Archived Phase 7 eligibility differs from its approved panel")
    clean = _read_csv(content["predictions.csv"], PREDICTION_COLUMNS, "predictions.csv")
    original = diagnostics._original_score_rows(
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
        "phase7_sha256": PHASE7_HASHES, "settings": BORDER_SETTINGS,
        "probe_source_sha256": sha256_file(__file__), "cases": gradual_cases,
    }


def _verify_validation_rows(rows, phase7_plan, clean_labels):
    validation = {row["image_id"]: {key: row[key] for key in ROW_FIELDS} for row in rows}
    if (any(row["split"] != "validation" for row in rows) or len(validation) != len(rows)
            or {row["image_id"]: row["label"] for row in rows} != clean_labels
            or digest(json_bytes(validation)) != phase7_plan["validation_assignments_sha256"]
            or any(validation[row["image_id"]] != row for row in phase7_plan["selected"])):
        raise ValueError("Verified staged validation assignments differ from the archived Phase 7 panel")
    return validation


def _border_previews(directory, plan):
    previews = plan["preview_files"]
    if set(previews) != {f"border-preview-{label}.png" for label in CLASSES}:
        raise ValueError("Unexpected border preview files")
    for name, expected in previews.items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Border preview checksum mismatch: {name}")


def _separate_evidence(phase7, output):
    if Path(output).resolve().is_relative_to(Path(phase7).resolve()):
        raise ValueError("Choose a Phase 8 output directory outside the archived Phase 7 evidence")


def border_prepare(baseline, stage, phase7, output):
    """Prepare a blind three-view review of gradual borders on the 30 hard-eligible images."""
    _separate_evidence(phase7, output)
    if sha256_file(baseline) != BASELINE_EXPORT_SHA256:
        raise ValueError("Baseline ZIP differs from the approved Phase 6 export")
    _, contract = _approved_inputs()
    phase7_plan, cases, _, _, clean_labels, _ = _phase7(phase7)
    plan = _border_plan(phase7_plan, cases)
    directory = Path(output)
    with TemporaryDirectory() as temporary, tf.device(CPU):
        root = Path(temporary).resolve() / "validation"
        staged = development_images(stage, root, "validation")
        validation = _verify_validation_rows(staged, phase7_plan, clean_labels)
        if (directory / BORDER_PLAN).is_file():
            existing, checksum = _record(directory, BORDER_PLAN)
            if any(existing.get(key) != value for key, value in plan.items()):
                raise ValueError("Existing border plan uses different inputs. Choose a new output directory")
            _border_previews(directory, existing)
            if not (directory / BORDER_REVIEW).is_file():
                raise FileNotFoundError(directory / BORDER_REVIEW)
            return existing | {"plan_sha256": checksum}
        previews = {}
        for label in CLASSES:
            members = [validation[case["image_id"]] for case in plan["cases"] if case["label"] == label]
            preview = _preview_figure(
                members, ("Original", "Hard border", "Gradual border"), root, contract,
                lambda image: (diagnostics.transform(image, "border_mask"), gradual_mask(image)),
                f"Validation border review: {label}",
            )
            name = f"border-preview-{label}.png"
            _publish_immutable(directory / name, preview)
            previews[name] = digest(preview)
    review = [case | {"decision": "", "reason": ""} for case in plan["cases"]]
    _publish_immutable(directory / BORDER_REVIEW, diagnostics._csv_bytes(review, diagnostics.REVIEW_FIELDS))
    plan["preview_files"] = previews
    content = json_bytes(plan)
    _publish_immutable(directory / BORDER_PLAN, content)
    return plan | {"plan_sha256": digest(content)}


def _border_review(directory, plan):
    content = filesystem_path(directory / BORDER_REVIEW).read_bytes()
    return diagnostics._approved_review(content, plan["cases"]), digest(content)


def border_freeze(directory, expected_plan_sha256):
    """Freeze complete visual decisions against the owner's reviewed plan digest."""
    if not _is_sha256(expected_plan_sha256):
        raise ValueError("Supply the reviewed border plan SHA-256")
    directory = Path(directory)
    plan, plan_sha256 = _record(directory, BORDER_PLAN, expected_plan_sha256)
    if (plan["schema_version"] != 1 or plan["settings"] != BORDER_SETTINGS
            or plan["phase7_sha256"] != PHASE7_HASHES or len(plan["cases"]) != 30
            or plan["probe_source_sha256"] != sha256_file(__file__)):
        raise ValueError("Border plan inputs or settings changed after preparation")
    _border_previews(directory, plan)
    decisions, review_sha256 = _border_review(directory, plan)
    content = json_bytes({"schema_version": 1, "plan_sha256": plan_sha256,
                          "review_sha256": review_sha256, "decisions": decisions})
    _publish_immutable(directory / BORDER_FROZEN, content)
    return digest(content)


def _border_cases(directory, expected_frozen_sha256, phase7_plan, cases):
    frozen, frozen_sha256 = _record(directory, BORDER_FROZEN, expected_frozen_sha256)
    plan, plan_sha256 = _record(directory, BORDER_PLAN, frozen["plan_sha256"])
    if any(plan.get(key) != value for key, value in _border_plan(phase7_plan, cases).items()):
        raise ValueError("Frozen border plan differs from the archived Phase 7 panel or approved settings")
    _border_previews(directory, plan)
    decisions, review_sha256 = _border_review(directory, plan)
    if frozen != {"schema_version": 1, "plan_sha256": plan_sha256, "review_sha256": review_sha256,
                  "decisions": decisions}:
        raise ValueError("Border review differs from the frozen decisions")
    eligible = [{key: case[key] for key in diagnostics.CASE_FIELDS}
                for case in decisions if case["decision"] == "include"]
    return plan, eligible, frozen_sha256, plan_sha256


def _intersection_hard(eligible, cases):
    image_ids = {case["image_id"] for case in eligible}
    return [case for case in cases if case["diagnostic"] == "border_mask" and case["image_id"] in image_ids]


def _border_statistics(plan, rows):
    def stats(planned, paired):
        return diagnostics._group_stats(planned, paired) | {
            "flip_directions": dict(Counter(
                f"{row['original_predicted_label']}->{row['variant_predicted_label']}"
                for row in paired if row["prediction_flip"]
            )),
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


def border_score(baseline, stage, phase7, directory, expected_frozen_sha256):
    """Score only gradual variants on the reviewed intersection and reuse archived baseline scores."""
    if not _is_sha256(expected_frozen_sha256):
        raise ValueError("Supply the frozen border decisions SHA-256")
    _separate_evidence(phase7, directory)
    directory = Path(directory)
    phase7_plan, cases, originals, pairs, clean_labels, _ = _phase7(phase7)
    plan, eligible, frozen_sha256, plan_sha256 = _border_cases(
        directory, expected_frozen_sha256, phase7_plan, cases,
    )
    hard = _intersection_hard(eligible, cases)
    results = [diagnostics._paired_row(case, originals[case["image_id"]],
                                       np.asarray(pairs[case["case_id"]]["variant"])) for case in hard]
    with tf.device(CPU), validation_inputs(baseline, stage) as inputs:
        model, rows, root, contract, run, _, _ = inputs
        if run["best_model_sha256"] != BASELINE_MODEL_SHA256:
            raise ValueError("Baseline checkpoint differs from the archived Phase 7 replay")
        validation = _verify_validation_rows(rows, phase7_plan, clean_labels)
        image_root = root.resolve()
        for start in range(0, len(eligible), diagnostics.BATCH_SIZE):
            batch = eligible[start:start + diagnostics.BATCH_SIZE]
            images = np.stack([
                gradual_mask(diagnostics._read_pixels(image_root, validation[case["image_id"]], contract))
                for case in batch
            ])
            for case, variant in zip(batch, checked_scores(model, images), strict=True):
                results.append(diagnostics._paired_row(case, originals[case["image_id"]], variant))
    content = diagnostics._csv_bytes(results, diagnostics.SCORE_FIELDS)
    summary = {
        "schema_version": 1, "identity": plan["identity"], "phase7_sha256": PHASE7_HASHES,
        "plan_sha256": plan_sha256, "frozen_sha256": frozen_sha256, "scores_sha256": digest(content),
        "runtime": _runtime(), "batch_size": diagnostics.BATCH_SIZE,
        "intersection": _border_statistics(plan, results),
        "interpretation": "The transition profiles also change pixels within the five-row bands. "
                          "The paired differences describe sensitivity on the reviewed validation intersection.",
    }
    _publish_immutable(directory / BORDER_PAIRS, content)
    _publish_immutable(directory / BORDER_SUMMARY, json_bytes(summary))
    return summary


def verified_panel(phase7, border_dir, expected_frozen_sha256=None):
    """Read the original immutable Phase 7 cases and the reviewed gradual baseline pairs."""
    _separate_evidence(phase7, border_dir)
    directory = Path(border_dir)
    phase7_plan, cases, originals, baseline_pairs, _, phase7_summary = _phase7(phase7)
    plan, gradual, frozen_sha256, plan_sha256 = _border_cases(directory, expected_frozen_sha256, phase7_plan, cases)
    summary, summary_sha256 = _record(directory, BORDER_SUMMARY)
    score_content = filesystem_path(directory / BORDER_PAIRS).read_bytes()
    score_sha256 = digest(score_content)
    if (summary["identity"] != plan["identity"] or summary["phase7_sha256"] != PHASE7_HASHES
            or summary["plan_sha256"] != plan_sha256 or summary["frozen_sha256"] != frozen_sha256
            or summary["scores_sha256"] != score_sha256):
        raise ValueError("Saved border scores differ from the frozen Phase 8 review")
    hard = _intersection_hard(gradual, cases)
    scored = _paired_scores(score_content, [*hard, *gradual], originals, BORDER_PAIRS)
    if any(scored[case["case_id"]] != baseline_pairs[case["case_id"]] for case in hard):
        raise ValueError("Border comparison hard scores differ from the archived Phase 7 pairs")
    rows = [diagnostics._paired_row(case, originals[case["image_id"]],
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
        "hashes": PHASE7_HASHES | {BORDER_PLAN: plan_sha256, BORDER_FROZEN: frozen_sha256,
                                 BORDER_SUMMARY: summary_sha256, BORDER_PAIRS: score_sha256},
    }
