"""Verify Phase 6 ZIP bundles and check trained checkpoint portability on local CPU."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .dataset import filesystem_path, safe_members, sha256_file
from .phase4 import PACKAGES, digest, json_bytes, load_json, runtime


REPOSITORY = Path(__file__).resolve().parents[2]
EXPORT_FILES = frozenset({
    "best.keras", "final.keras", "history.csv", "learning-curves.png", "baseline.json",
    "class-mapping.json", "contract.json", "run.json", "epochs.json", "recovery.json", "reference.png",
    "reference.json",
})
HISTORY_FIELDS = {
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1",
    "train_count", "validation_count", "optimizer_iterations",
}
FROZEN_COUNTS = {"train": 1531, "validation": 329}
VALIDATION_SUPPORT = [109, 107, 113]
PARITY_TOLERANCE = 1e-5
METRIC_TOLERANCE = 1e-12
CPU = "/CPU:0"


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
                target = validated / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(members[name]) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if sha256_file(target) != checksum:
                    raise ValueError(f"Content checksum mismatch for {name}")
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


def write_bundle(path, files):
    """Publish a new export ZIP and return its SHA-256 for download verification."""
    if set(files) != EXPORT_FILES:
        raise ValueError("Invalid Phase 6 export membership")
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


def _validate_history(directory, run, training, files):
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


def _verified_records(directory, manifest):
    files = manifest["files"]
    if files.keys() != EXPORT_FILES:
        raise ValueError("Invalid Phase 6 export membership")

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
        pins = _pins()
        local = runtime({name: pins[name] for name in PACKAGES})
        local["packages"]["matplotlib"] = version("matplotlib")
        _require_fields(local["packages"], pins, "Local packages")
        _validate_history(directory, run, config["training"], manifest["files"])

        import tensorflow as tf

        from .model import checked_scores, signature
        from .preprocessing import preprocess

        with tf.device(CPU):
            model = tf.keras.models.load_model(directory / "best.keras", compile=False, safe_mode=True)
            expectation = {"input_shape": [None, *config["input_shape"]], "output_shape": [None, 3],
                           "input_dtype": "float32", "output_dtype": "float32"}
            observed = signature(model)
            if observed != expectation or model.count_params() != config["architecture"]["trainable_parameters"]:
                raise ValueError("Reloaded checkpoint differs from the approved model signature or parameter count")
            image = preprocess(directory / "reference.png", contract)[None]
            scores = checked_scores(model, image)[0].tolist()
        difference = compare_reference(scores, reference.get("scores"), reference.get("top_class_index"))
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
