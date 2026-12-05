"""Verify data, approvals and model bundles shared across the local workflows."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
from io import StringIO
import json
import math
import ntpath
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import BadZipFile, ZipFile

LEGACY_STAGE_SOURCES = ("src/rps/dataset.py", "src/rps/preprocessing.py", "src/rps/phase4.py")
PACKAGES = ("tensorflow", "keras", "numpy", "Pillow")
STAGE_FIELDS = ("image_id", "relative_path", "label", "group_id", "file_sha256", "split")
CLASSES = ("rock", "paper", "scissors")
REPOSITORY = Path(__file__).resolve().parents[2]
RELEASE = Path("data/dataset/drgfreeman_rps/kaggle_release_01")
DATASET_EVIDENCE = Path("artifacts/dataset/drgfreeman_rps/kaggle_release_01")
DATA_CONFIG = Path("configs/dataset/drgfreeman_rps_v1.json")
BASELINE_CONFIG = Path("configs/training/baseline.json")
SPLIT_NAME = "grouped_70_15_15_v1"
PREPROCESSING = Path("artifacts/preprocessing") / SPLIT_NAME
CURATION = RELEASE / "curation"
DEVELOPMENT_STAGE = "development_stage.zip"
LEGACY_DEVELOPMENT_STAGE = "phase4-stage.zip"
LEGACY_APPROVAL_SOURCE = "configs/translation-preview-approval.json"
COMPARISON = Path("artifacts/experiments/registered_comparison_01")
FINAL_RESULTS = Path("artifacts/evaluation/final")
INFERENCE_CHECKS = Path("artifacts/verification/inference")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def record_name(name):
    """Translate one historical basename without changing its evidence key."""
    if not name or name in (".", "..") or ntpath.isreserved(name) or any(char in name for char in "/\\:"):
        raise ValueError(f"Unsafe evidence basename: {name!r}")
    hashed_preview = re.fullmatch(r"(preprocessing|augmentation)-[0-9a-f]{64}\.png", name)
    if hashed_preview:
        return f"{hashed_preview[1]}.png"
    return name.replace("-", "_")


def comparison_member(directory, key):
    """Resolve a comparison key inside the supplied evidence directory."""
    parts = key.split("/")
    if len(parts) not in (1, 2) or PurePosixPath(key).is_absolute():
        raise ValueError(f"Unsafe comparison key: {key!r}")
    names = [record_name(part) for part in parts]
    root = directory.resolve()
    path = root.joinpath(*names).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Comparison member escapes its directory: {key!r}")
    return path


def model_export(root, run_id):
    files = {"baseline-001": "baseline_export.zip", "gap-001": "gap_export.zip",
             "translate-001": "translation_export.zip"}
    return root / "artifacts/models" / record_name(run_id) / files[run_id]


def filesystem_path(path):
    """Use extended-length Windows paths for filesystem I/O."""
    path = Path(path)
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def sha256_file(path):
    with filesystem_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish_immutable(path, content):
    """Atomically publish complete bytes without replacing an existing identity."""
    path = filesystem_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "publish"
        staged.write_bytes(content)
        try:
            if os.name == "nt":
                os.rename(staged, path)  # Windows refuses to rename over an existing file.
            else:
                os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Existing {path.name} differs; preserve it and review the discrepancy") from None


def safe_members(archive):
    """Preflight ZIP names and directory aliases with Windows path rules."""
    entries = {}
    paths = {}
    files = {}
    for member in archive.infolist():
        name = member.filename
        parts = name.removesuffix("/").split("/")
        kind = stat.S_IFMT(member.external_attr >> 16)
        expected_kind = stat.S_IFDIR if member.is_dir() else stat.S_IFREG
        if (
            name != member.orig_filename
            or "\\" in name
            or ":" in name
            or any(not part or part in (".", "..") or ntpath.isreserved(part) for part in parts)
            or member.external_attr & 0x400
            or kind not in (0, expected_kind)
            or member.flag_bits & 1
        ):
            raise ValueError(f"Unsafe ZIP member: {name!r}")

        for length in range(1, len(parts) + 1):
            spelling = "/".join(parts[:length])
            key = unicodedata.normalize("NFC", spelling).casefold()
            is_dir = length < len(parts) or member.is_dir()
            if paths.setdefault(key, (spelling, is_dir)) != (spelling, is_dir):
                raise ValueError(f"ZIP path collision: {name!r}")
        if key in entries:
            raise ValueError(f"ZIP path collision: {name!r}")
        entries[key] = member
        if not member.is_dir():
            files[spelling] = member
    return dict(sorted(files.items()))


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


def _check_hashes(files):
    if not isinstance(files, dict) or not files:
        raise ValueError("Expected a nonempty file checksum mapping")
    for name, checksum in files.items():
        if not is_sha256(checksum):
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
    if not is_sha256(expected_sha256):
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


def _require_fields(record, expected, label):
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{label} has incompatible {key}")


IDENTITY_FIELDS = ("export_sha256", "checkpoint_sha256", "split_sha256", "contract_sha256", "class_mapping")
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


def _selection_identities(selection):
    if selection.get("schema_version") != 1 or selection.get("status") != "provisional":
        raise ValueError("Unsupported selection record")
    winner = selection.get("winner", {})
    identities = {key: winner.get(key) for key in IDENTITY_FIELDS}
    if (any(not is_sha256(identities[key]) for key in IDENTITY_FIELDS[:-1])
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


def runtime(required):
    if sys.version_info[:2] != (3, 13):
        raise ValueError("This bundle requires Python 3.13")
    packages = set(required)
    if packages not in (set(PACKAGES), {*PACKAGES, "matplotlib"}):
        raise ValueError("Incompatible required package set")
    actual = {package: version(package) for package in required}
    if actual != required:
        raise ValueError(f"Package mismatch. Expected {required}. Installed {actual}")
    return {"python": platform.python_version(), "packages": actual}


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


def _pins():
    entries = dict(line.split("==") for line in (REPOSITORY / "requirements.txt").read_text().splitlines()
                   if "==" in line and not line.lstrip().startswith("#"))
    return {name: entries[name] for name in (*PACKAGES, "matplotlib")}


def _verified_local_runtime():
    return runtime(_pins())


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

    approved = load_json(REPOSITORY / BASELINE_CONFIG)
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
    if any(not is_sha256(run.get(key)) for key in ("source_archive_sha256", "development_manifest_sha256")):
        raise ValueError("Run source or development manifest identity is missing")
    source_files = run.get("source_files")
    _check_hashes(source_files)
    baseline_source = "configs/baseline.json" if "configs/baseline.json" in source_files else BASELINE_CONFIG.as_posix()
    _require_fields(source_files, {baseline_source: files["baseline.json"],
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
    if not is_sha256(reference.get("image_id")):
        raise ValueError("Colab validation reference image identity is invalid")
    return approved, contract, run, reference


def development_stage_rows(content, files, class_mapping, counts, source_names, *, validation_support=None):
    """Check that the manifest and ZIP agree and contain only train and validation rows."""
    reader = csv.DictReader(StringIO(content.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != STAGE_FIELDS:
        raise ValueError("Filtered development manifest has incompatible columns")
    rows = {"train": [], "validation": []}
    images = set()
    for row in reader:
        name, split, file_sha = row["relative_path"], row["split"], row["file_sha256"]
        if (None in row or not row["group_id"] or not is_sha256(row["image_id"])
                or name != f"images/{row['image_id']}.png" or name in images
                or split not in rows or row["label"] not in class_mapping
                or not is_sha256(file_sha) or files.get(name) != file_sha):
            raise ValueError("Invalid filtered development assignment")
        images.add(name)
        rows[split].append(row)
    if files.keys() != images | set(source_names) | {"contract.json", "development.csv", "reference.npy"}:
        raise ValueError("Staged ZIP contains unexpected data")
    if counts != {name: len(partition) for name, partition in rows.items()} or any(
        {row["label"] for row in partition} != set(class_mapping) for partition in rows.values()
    ):
        raise ValueError("Development counts or class coverage differ from the frozen split")
    if validation_support is not None:
        support = Counter(row["label"] for row in rows["validation"])
        if [support[label] for label in sorted(class_mapping, key=class_mapping.get)] != validation_support:
            raise ValueError("Validation class support differs from the frozen split")
    return rows


def _extract_validation(archive, destination, run, class_mapping, contract_file_sha256, reference):
    from .data_staging import extract_development

    return extract_development(
        archive, destination, "validation", run, class_mapping,
        {"development.csv": run["development_manifest_sha256"], "contract.json": contract_file_sha256},
        reference,
    )


@contextmanager
def validation_inputs(baseline_zip, stage_zip):
    """Yield the verified CPU model, validation rows, image root, contract, run, history, and curves.

    The development archive contributes only its validation images to the temporary workspace.
    Temporary paths stay available within the context.
    """
    from .evaluate import validate_export_history

    with TemporaryDirectory() as temp:
        directory = Path(temp) / "baseline"
        manifest = extract_verified(baseline_zip, BASELINE_EXPORT_SHA256, directory, "manifest.json")
        config, contract, run, reference = _verified_records(directory, manifest)
        _require_fields(run, {"run_id": "baseline-001", "best_epoch": 12, "best_model_sha256": BASELINE_MODEL_SHA256,
                              "stage_archive_sha256": VALIDATION_STAGE_SHA256}, "Approved baseline")
        _verified_local_runtime()
        validate_export_history(directory, run, config["training"], manifest["files"])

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
    from .model import APPROVAL_SOURCE, EXPERIMENT_MODULE, EXPERIMENT_SOURCE, LEGACY_EXPERIMENT_MODULE, require_t4
    from .train import (
        ACTIVE_MODEL_SOURCE_SHA256, BASELINE_SHA256, LEGACY_SOURCE_FILES, MODEL_SOURCE_SHA256, SOURCE_FILES,
        _experiment_record,
    )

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
    legacy = "configs/baseline.json" in run["source_files"]
    sources = LEGACY_SOURCE_FILES if legacy else SOURCE_FILES
    approval_source = LEGACY_APPROVAL_SOURCE if legacy else APPROVAL_SOURCE
    model_sha = MODEL_SOURCE_SHA256 if legacy else ACTIVE_MODEL_SOURCE_SHA256
    required_sources = {*sources, EXPERIMENT_SOURCE, LEGACY_EXPERIMENT_MODULE if legacy else EXPERIMENT_MODULE}
    if approval_json is not None:
        required_sources.add(approval_source)
        _require_fields(run["source_files"], {
            approval_source: identities["translation_approval_sha256"],
        }, "Packaged preview approval")
    if set(run["source_files"]) != required_sources:
        raise ValueError("Experiment source membership differs from the registered files")
    _require_fields(run["source_files"], {
        EXPERIMENT_SOURCE: identities["experiment_spec_sha256"], "src/rps/model.py": model_sha,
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
    from .evaluate import validate_export_history

    with TemporaryDirectory() as temp:
        directory = Path(temp) / "candidate"
        manifest = extract_verified(bundle, expected_sha256, directory, "manifest.json")
        baseline, contract, run, reference = _verified_records(directory, manifest, experiment=True)
        config, experiment = _verified_experiment_record(directory, baseline, run, input_audit, experiment_id)
        local = _verified_local_runtime()
        validate_export_history(directory, run, config["training"], manifest["files"], seed=config["seed"])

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
    from .evaluate import validate_export_history

    bundle = filesystem_path(bundle)
    output = bundle.with_name("local_verification.json")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"CPU verification record already exists: {output}")
    with TemporaryDirectory() as temp:
        directory = Path(temp) / "verified"
        manifest = extract_verified(bundle, expected_sha256, directory, "manifest.json")
        config, contract, run, reference = _verified_records(directory, manifest)
        local = _verified_local_runtime()
        validate_export_history(directory, run, config["training"], manifest["files"])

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
