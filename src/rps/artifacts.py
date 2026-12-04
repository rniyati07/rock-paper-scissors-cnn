"""Verify ZIP bundles for local CPU portability and validation replay."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
from importlib.metadata import version
from io import StringIO
import json
import math
from pathlib import Path
import platform
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .dataset import filesystem_path, safe_members, sha256_file
from .phase4 import PACKAGES, SOURCES, STAGE_FIELDS, digest, json_bytes, load_json, runtime


REPOSITORY = Path(__file__).resolve().parents[2]
EXPORT_FILES = frozenset({
    "best.keras", "final.keras", "history.csv", "learning-curves.png", "baseline.json",
    "class-mapping.json", "contract.json", "run.json", "epochs.json", "recovery.json", "reference.png",
    "reference.json",
})
EXPERIMENT_EXPORT_FILES = EXPORT_FILES | {"experiment.json"}
HISTORY_FIELDS = {
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1",
    "train_count", "validation_count", "optimizer_iterations",
}
FROZEN_COUNTS = {"train": 1531, "validation": 329}
VALIDATION_SUPPORT = [109, 107, 113]
PARITY_TOLERANCE = 1e-5
METRIC_TOLERANCE = 1e-12
CPU = "/CPU:0"
BASELINE_EXPORT_SHA256 = "5de20548ea0ebd2b5f65a61529921e35beba067faf47728b76ed427109d0e82c"
BASELINE_MODEL_SHA256 = "08e600384caf1d02e39a15c73277186b0edc8340f88403cdb4043f05dd636f6b"
VALIDATION_STAGE_SHA256 = "8444345adb899708b13a05d0095cc4c8364abf3c479a8990b9fdc53f53f2b4d9"
STAGE_RECORDS = frozenset({*SOURCES, "contract.json", "development.csv", "reference.npy"})


def _unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON field {name!r}")
        result[name] = value
    return result


def _object(content, label):
    value = json.loads(content, object_pairs_hook=_unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {label}")
    return value


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _check_hashes(files):
    if not isinstance(files, dict) or not files:
        raise ValueError("Expected a nonempty file checksum mapping")
    for name, checksum in files.items():
        if not _is_sha256(checksum):
            raise ValueError(f"Invalid SHA-256 for {name!r}")


def _check_archive_sha(stream, expected_sha256):
    stream.seek(0)
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
        raise ValueError("ZIP checksum mismatch")
    stream.seek(0)


def _copy_checked_member(bundle, member, target, expected_sha256):
    target.parent.mkdir(parents=True, exist_ok=True)
    with bundle.open(member) as source, target.open("xb") as output:
        shutil.copyfileobj(source, output)
    if sha256_file(target) != expected_sha256:
        raise ValueError(f"Content checksum mismatch for {member.filename}")


def extract_verified(archive, expected_sha256, destination, manifest_name, files_field="files"):
    """Copy verified members to a new directory and return the manifest."""
    if not _is_sha256(expected_sha256):
        raise ValueError("Invalid expected ZIP SHA-256")
    destination = filesystem_path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Extraction destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with filesystem_path(archive).open("rb") as stream, TemporaryDirectory(dir=destination.parent) as temp:
        validated = Path(temp)
        _check_archive_sha(stream, expected_sha256)
        with ZipFile(stream) as bundle:
            members = safe_members(bundle)
            if manifest_name not in members:
                raise ValueError(f"ZIP membership is missing {manifest_name}")
            manifest_data = bundle.read(members[manifest_name])
            manifest = _object(manifest_data, manifest_name)
            files = manifest.get(files_field)
            _check_hashes(files)
            if (manifest_name in files or set(members) != set(files) | {manifest_name}
                    or len(bundle.infolist()) != len(members)):
                raise ValueError("ZIP membership differs from its manifest")
            (validated / manifest_name).write_bytes(manifest_data)
            for name, checksum in files.items():
                _copy_checked_member(bundle, members[name], validated / name, checksum)
        _check_archive_sha(stream, expected_sha256)
        # mkdir reserves the name even if a concurrent extraction used it first.
        destination.mkdir()
        try:
            for child in validated.iterdir():
                child.rename(destination / child.name)
        except OSError:
            shutil.rmtree(destination)
            raise
    return manifest


def write_bundle(path, files, *, experiment=False):
    """Publish a new export ZIP and return its SHA-256 for download verification."""
    required = EXPERIMENT_EXPORT_FILES if experiment else EXPORT_FILES
    if set(files) != required:
        raise ValueError(f"Invalid Phase {8 if experiment else 6} export membership")
    target = filesystem_path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Export already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        staged = Path(temp) / "export.zip"
        checksums = {}
        with ZipFile(staged, "x") as bundle:
            for name, source_path in sorted(files.items()):
                content = filesystem_path(source_path).read_bytes()
                checksums[name] = digest(content)
                bundle.writestr(name, content)
            bundle.writestr("manifest.json", json_bytes({"files": checksums}))
        checksum = sha256_file(staged)
        with staged.open("rb") as source:
            output = target.open("xb")
            try:
                with output:
                    shutil.copyfileobj(source, output)
                if sha256_file(target) != checksum:
                    raise ValueError("Published export ZIP checksum mismatch")
            except (OSError, ValueError):
                target.unlink()
                raise
    return checksum


def _require_fields(record, expected, label):
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{label} has incompatible {key}")


def _pins():
    entries = dict(line.split("==") for line in (REPOSITORY / "requirements.txt").read_text().splitlines()
                   if "==" in line and not line.lstrip().startswith("#"))
    return {name: entries[name] for name in (*PACKAGES, "matplotlib")}


def _verified_local_runtime():
    pins = _pins()
    local = runtime({name: pins[name] for name in PACKAGES})
    local["packages"]["matplotlib"] = version("matplotlib")
    _require_fields(local["packages"], pins, "Local packages")
    return local


def _load_cpu_model(path, config):
    import tensorflow as tf

    from .model import signature

    with tf.device(CPU):
        model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        observed = signature(model)
        expectation = {"input_shape": [None, *config["input_shape"]], "output_shape": [None, 3],
                       "input_dtype": "float32", "output_dtype": "float32"}
        if observed != expectation or model.count_params() != config["architecture"]["trainable_parameters"]:
            raise ValueError("Reloaded checkpoint differs from the approved model signature or parameter count")
    return model, observed


def _validate_history(directory, run, training, files, *, seed=None):
    from .evaluate import best_epoch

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
        if any(not _is_sha256(record.get(key)) for key in ("checkpoint_sha256", "weights_sha256", "optimizer_sha256")):
            raise ValueError(f"Epoch {epoch} record is missing checkpoint state identities")
    best = best_epoch(records)
    _require_fields(run, {"completed_epochs": epochs, "final_epoch": epochs,
                          "best_epoch": best["epoch"], "best_macro_f1": best["validation"]["macro_f1"],
                          "best_validation": best["validation"]}, "Run record")
    _require_fields(files, {"best.keras": best["checkpoint_sha256"],
                            "final.keras": records[-1]["checkpoint_sha256"]}, "Export checkpoint hashes")


def _prediction(scores):
    if (not isinstance(scores, (list, tuple)) or len(scores) != 3
            or any(type(score) not in (float, int) or not 0 <= score <= 1 for score in scores)
            or abs(sum(scores) - 1) > 1e-6):
        raise ValueError("Reference scores must be three finite softmax probabilities")
    return max(range(3), key=scores.__getitem__)


def compare_reference(actual, expected, top_class_index):
    """Require exact class parity and a bounded delta on each unrounded score."""
    if type(top_class_index) is not int or _prediction(expected) != top_class_index:
        raise ValueError("Recorded reference top class disagrees with its scores")
    if _prediction(actual) != top_class_index:
        raise ValueError("Local CPU top class differs from the Colab CPU reference")
    maximum = max(abs(left - right) for left, right in zip(actual, expected, strict=True))
    if maximum > PARITY_TOLERANCE:
        raise ValueError(f"Local CPU score difference {maximum:.9g} exceeds {PARITY_TOLERANCE}")
    return maximum


def _verified_records(directory, manifest, *, experiment=False):
    files = manifest["files"]
    required = EXPERIMENT_EXPORT_FILES if experiment else EXPORT_FILES
    if files.keys() != required:
        raise ValueError(f"Invalid Phase {8 if experiment else 6} export membership")

    def read(name):
        return _object((directory / name).read_bytes(), name)

    approved = load_json(REPOSITORY / "configs/baseline.json")
    if json_bytes(read("baseline.json")) != json_bytes(approved):
        raise ValueError("Export configuration differs from the approved baseline")
    class_mapping = approved["class_mapping"]
    if json_bytes(read("class-mapping.json")) != json_bytes(class_mapping):
        raise ValueError("Export mapping differs from the approved class IDs")
    run = read("run.json")
    frozen = read("contract.json")
    contract = frozen.get("contract")
    if (not isinstance(contract, dict) or digest(json_bytes(contract)) != approved["contract_sha256"]
            or contract.get("class_mapping") != class_mapping):
        raise ValueError("Export preprocessing differs from the frozen contract")
    preprocessing_sha = sha256_file(REPOSITORY / "src/rps/preprocessing.py")
    split_sha256, contract_sha256 = approved["split_sha256"], approved["contract_sha256"]
    _require_fields(frozen, {
        "split_sha256": split_sha256, "contract_sha256": contract_sha256,
        "preprocessing_sha256": preprocessing_sha,
        "version": digest(json_bytes([split_sha256, contract_sha256, preprocessing_sha])),
    }, "Frozen contract record")
    _require_fields(run, {
        "status": "complete", "config_sha256": digest(json_bytes(approved)), "counts": FROZEN_COUNTS,
        "split_sha256": split_sha256, "contract_sha256": contract_sha256,
        "stage_archive_sha256": approved["stage_archive_sha256"], "best_model_sha256": files["best.keras"],
        "final_model_sha256": files["final.keras"],
    }, "Run record")
    if not isinstance(run.get("run_id"), str) or not run["run_id"].strip():
        raise ValueError("Run ID is missing")
    revision = run.get("git_revision")
    if not isinstance(revision, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision):
        raise ValueError("Run Git revision is invalid")
    if any(not _is_sha256(run.get(key)) for key in ("source_archive_sha256", "development_manifest_sha256")):
        raise ValueError("Run source or development manifest identity is missing")
    source_files = run.get("source_files")
    _check_hashes(source_files)
    _require_fields(source_files, {"configs/baseline.json": files["baseline.json"],
                                  "src/rps/preprocessing.py": preprocessing_sha}, "Source file checksums")
    recorded_runtime = run.get("runtime")
    if not isinstance(recorded_runtime, dict):
        raise ValueError("Run runtime is missing")
    training_python = recorded_runtime.get("python")
    device = recorded_runtime.get("device")
    if (not isinstance(training_python, str) or not re.fullmatch(r"3\.13\.\d+", training_python)
            or not isinstance(device, str) or not device.strip()):
        raise ValueError("Run Python version or training device is invalid")
    recorded_packages = recorded_runtime.get("packages")
    if not isinstance(recorded_packages, dict):
        raise ValueError("Run package versions are missing")
    _require_fields(recorded_packages, _pins(), "Run packages")
    recovery = json.loads((directory / "recovery.json").read_bytes(), object_pairs_hook=_unique_keys)
    if (not isinstance(recovery, list) or not recovery
            or any(not isinstance(event, dict) or not event.get("event") or not event.get("time") for event in recovery)):
        raise ValueError("Missing or incomplete recovery event history")
    reference = read("reference.json")
    _require_fields(reference, {"split": "validation", "device": CPU, "image_sha256": files["reference.png"],
                                "model_sha256": files["best.keras"]}, "Colab reference")
    if not _is_sha256(reference.get("image_id")):
        raise ValueError("Colab validation reference image identity is invalid")
    return approved, contract, run, reference


def _development_stage_rows(content, files, class_mapping):
    reader = csv.DictReader(StringIO(content.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != STAGE_FIELDS:
        raise ValueError("Filtered development manifest has incompatible columns")
    images = set()
    counts = Counter()
    rows = {name: [] for name in FROZEN_COUNTS}
    for row in reader:
        name, split = row["relative_path"], row["split"]
        if (None in row or not row["group_id"] or not _is_sha256(row["image_id"])
                or name != f"images/{row['image_id']}.png" or name in images
                or split not in FROZEN_COUNTS or row["label"] not in class_mapping
                or not _is_sha256(row["file_sha256"]) or files.get(name) != row["file_sha256"]):
            raise ValueError("Invalid filtered development assignment")
        images.add(name)
        counts[split] += 1
        rows[split].append(row)
    if files.keys() != images | STAGE_RECORDS:
        raise ValueError("Staged ZIP contains unexpected data")
    support = Counter(row["label"] for row in rows["validation"])
    ordered_classes = sorted(class_mapping, key=class_mapping.get)
    if counts != FROZEN_COUNTS or [support[label] for label in ordered_classes] != VALIDATION_SUPPORT:
        raise ValueError("Development counts or validation class support differ from the frozen split")
    return rows


def _extract_development(archive, destination, split, identities, class_mapping, file_hashes, reference=None):
    with filesystem_path(archive).open("rb") as stream:
        _check_archive_sha(stream, VALIDATION_STAGE_SHA256)
        with ZipFile(stream) as bundle:
            members = safe_members(bundle)
            if "stage.json" not in members:
                raise ValueError("Staged ZIP is missing stage.json")
            index = _object(bundle.read(members["stage.json"]), "stage.json")
            _require_fields(index, {"split_sha256": identities["split_sha256"],
                                    "contract_sha256": identities["contract_sha256"],
                                    "counts": FROZEN_COUNTS}, "Staging record")
            files = index.get("files")
            _check_hashes(files)
            if ("stage.json" in files or members.keys() != files.keys() | {"stage.json"}
                    or len(bundle.infolist()) != len(members)):
                raise ValueError("Staged ZIP membership differs from stage.json")
            _require_fields(files, file_hashes, "Staging checksums")
            content = bundle.read(members["development.csv"])
            if digest(content) != files["development.csv"]:
                raise ValueError("Filtered development manifest checksum mismatch")
            rows = _development_stage_rows(content, files, class_mapping)[split]
            if reference is not None and not any(
                row["image_id"] == reference["image_id"] and row["file_sha256"] == reference["image_sha256"]
                for row in rows
            ):
                raise ValueError("Export validation reference differs from the staged assignment")
            for row in rows:
                name = row["relative_path"]
                _copy_checked_member(bundle, members[name], destination / name, row["file_sha256"])
        _check_archive_sha(stream, VALIDATION_STAGE_SHA256)
    return rows


def _extract_validation(archive, destination, run, class_mapping, contract_file_sha256, reference):
    return _extract_development(
        archive, destination, "validation", run, class_mapping,
        {"development.csv": run["development_manifest_sha256"], "contract.json": contract_file_sha256},
        reference,
    )


def development_images(stage_zip, destination, split):
    """Extract only one partition of the approved development stage in manifest order."""
    if split not in ("train", "validation"):
        raise ValueError("Choose the train or validation partition of the development stage")
    approved = load_json(REPOSITORY / "configs/baseline.json")
    return _extract_development(
        stage_zip, filesystem_path(destination), split, approved, approved["class_mapping"], {},
    )


@contextmanager
def validation_inputs(baseline_zip, stage_zip):
    """Yield the verified CPU model, validation rows, image root, contract, run, history, and curves.

    The development archive contributes only its validation images to the temporary workspace.
    Temporary paths stay available within the context.
    """
    with TemporaryDirectory() as temp:
        directory = Path(temp) / "baseline"
        manifest = extract_verified(baseline_zip, BASELINE_EXPORT_SHA256, directory, "manifest.json")
        config, contract, run, reference = _verified_records(directory, manifest)
        _require_fields(run, {"run_id": "baseline-001", "best_epoch": 12, "best_model_sha256": BASELINE_MODEL_SHA256,
                              "stage_archive_sha256": VALIDATION_STAGE_SHA256}, "Approved baseline")
        _verified_local_runtime()
        _validate_history(directory, run, config["training"], manifest["files"])

        root = Path(temp) / "validation"
        rows = _extract_validation(stage_zip, root, run, config["class_mapping"], manifest["files"]["contract.json"],
                                   reference)
        model, _ = _load_cpu_model(directory / "best.keras", config)
        yield model, rows, root, contract, run, directory / "history.csv", directory / "learning-curves.png"


def _cpu_reference(directory, config, contract, reference):
    import tensorflow as tf

    from .model import checked_scores
    from .preprocessing import preprocess

    model, observed = _load_cpu_model(directory / "best.keras", config)
    with tf.device(CPU):
        image = preprocess(directory / "reference.png", contract)[None]
        scores = checked_scores(model, image)[0].tolist()
    difference = compare_reference(scores, reference.get("scores"), reference.get("top_class_index"))
    return model, observed, scores, difference


def _verified_experiment_record(directory, baseline, run, input_audit, experiment_id):
    from .experiments import APPROVAL_SOURCE, EXPERIMENT_MODULE, EXPERIMENT_SOURCE, require_t4
    from .train import BASELINE_SHA256, MODEL_SOURCE_SHA256, SOURCE_FILES, _experiment_record

    record = _object((directory / "experiment.json").read_bytes(), "experiment record")
    approval_json = record.get("translation_approval_json")
    if approval_json is not None and not isinstance(approval_json, str):
        raise ValueError("Experiment contains an invalid preview approval")
    expected, identities = _experiment_record(
        baseline, json_bytes(record.get("spec")), None if approval_json is None else approval_json.encode("utf-8"),
    )
    if json_bytes(record) != json_bytes(expected) or identities["experiment_id"] != experiment_id:
        raise ValueError("Export does not contain the requested registered experiment and configuration")
    config = expected["effective_config"]
    parameters = config["architecture"]["trainable_parameters"]
    _require_fields(run, identities | {
        "run_id": experiment_id, "config_sha256": BASELINE_SHA256,
        "checkpoint_rule": "highest exact whole-validation macro F1; earliest epoch on exact tie",
        "model_bytes": (directory / "best.keras").stat().st_size, "trainable_parameters": parameters,
    }, "Experiment run")
    require_t4(run["runtime"])
    required_sources = {*SOURCE_FILES, EXPERIMENT_SOURCE, EXPERIMENT_MODULE}
    if approval_json is not None:
        required_sources.add(APPROVAL_SOURCE)
        _require_fields(run["source_files"], {
            APPROVAL_SOURCE: identities["translation_approval_sha256"],
        }, "Packaged preview approval")
    if set(run["source_files"]) != required_sources:
        raise ValueError("Experiment source membership differs from the registered files")
    _require_fields(run["source_files"], {
        EXPERIMENT_SOURCE: identities["experiment_spec_sha256"], "src/rps/model.py": MODEL_SOURCE_SHA256,
    }, "Experiment source")
    audit = input_audit if isinstance(input_audit, dict) else _object(
        filesystem_path(input_audit).read_bytes(), "experiment input audit",
    )
    if identities.keys() - run.keys() or identities.keys() - audit.keys():
        raise ValueError("Experiment run or input audit is missing configuration or approval identities")
    source_keys = ("git_revision", "source_archive_sha256", "stage_archive_sha256", "counts",
                   "split_sha256", "contract_sha256", "development_manifest_sha256", "config_sha256")
    _require_fields(audit, identities | {key: run[key] for key in source_keys}
                    | {"files": run["source_files"]}, "Experiment input audit")
    return config, record


@contextmanager
def verified_experiment_inputs(bundle, expected_sha256, stage_zip, input_audit, experiment_id):
    """Yield a CPU-verified candidate and its temporary frozen validation inputs."""
    with TemporaryDirectory() as temp:
        directory = Path(temp) / "candidate"
        manifest = extract_verified(bundle, expected_sha256, directory, "manifest.json")
        baseline, contract, run, reference = _verified_records(directory, manifest, experiment=True)
        config, experiment = _verified_experiment_record(directory, baseline, run, input_audit, experiment_id)
        local = _verified_local_runtime()
        _validate_history(directory, run, config["training"], manifest["files"], seed=config["seed"])

        root = Path(temp) / "validation"
        rows = _extract_validation(
            stage_zip, root, run, config["class_mapping"], manifest["files"]["contract.json"], reference,
        )
        if reference["image_id"] != min(row["image_id"] for row in rows):
            raise ValueError("Candidate Colab CPU reference differs from the fixed validation image")
        model, observed, scores, delta = _cpu_reference(directory, config, contract, reference)
        verification = {
            "status": "passed", "run_id": run["run_id"], "bundle_sha256": expected_sha256,
            "model_sha256": run["best_model_sha256"], "model_bytes": run["model_bytes"],
            "trainable_parameters": run["trainable_parameters"], "signature": observed,
            "reference_id": reference["image_id"], "reference_image_sha256": reference["image_sha256"],
            "colab_reference_device": reference["device"], "colab_scores": reference["scores"],
            "local_runtime": local | {"os": platform.platform(), "device": CPU}, "local_scores": scores,
            "top_class_index": reference["top_class_index"], "max_abs_score_difference": delta,
            "tolerance": PARITY_TOLERANCE, "experiment": experiment,
        }
        yield model, rows, root, contract, run, directory / "history.csv", directory / "learning-curves.png", verification


def verify_cpu(bundle, expected_sha256):
    """Validate the export and write the local CPU parity record alongside the ZIP."""
    bundle = filesystem_path(bundle)
    output = bundle.with_name("local-verification.json")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"CPU verification record already exists: {output}")
    with TemporaryDirectory() as temp:
        directory = Path(temp) / "verified"
        manifest = extract_verified(bundle, expected_sha256, directory, "manifest.json")
        config, contract, run, reference = _verified_records(directory, manifest)
        local = _verified_local_runtime()
        _validate_history(directory, run, config["training"], manifest["files"])

        _, observed, scores, difference = _cpu_reference(directory, config, contract, reference)
        result = {
            "status": "passed", "check": "TP-16", "run_id": run["run_id"], "bundle_sha256": expected_sha256,
            "model_sha256": reference["model_sha256"], "reference_id": reference["image_id"],
            "reference_image_sha256": reference["image_sha256"], "split_sha256": run["split_sha256"],
            "contract_sha256": run["contract_sha256"], "local_runtime": local | {"os": platform.platform(), "device": CPU},
            "colab_training_runtime": run["runtime"], "colab_reference_device": reference["device"],
            "signature": observed, "local_scores": scores, "colab_scores": reference["scores"],
            "top_class_index": reference["top_class_index"], "max_abs_score_difference": difference,
            "tolerance": PARITY_TOLERANCE,
        }
        with output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-cpu", help="Verify all export hashes and reload best.keras on CPU")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    try:
        report = verify_cpu(args.bundle, args.expected_sha256)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Phase 6 CPU verification failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
