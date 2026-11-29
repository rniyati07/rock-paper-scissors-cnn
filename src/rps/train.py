"""Prepare approved inputs locally and train the baseline in hosted Colab."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile, ZipInfo

from .dataset import filesystem_path, sha256_file
from .phase4 import digest, json_bytes, load_json


SOURCE_FILES = (
    "src/rps/train.py", "src/rps/evaluate.py", "src/rps/artifacts.py", "src/rps/model.py",
    "src/rps/phase4.py", "src/rps/preprocessing.py", "src/rps/dataset.py",
    "configs/baseline.json", "requirements.txt",
)
PACKAGES = ("tensorflow", "keras", "numpy", "Pillow", "matplotlib")
BASELINE_SHA256 = "63359de76afd209615482072b156ee4d480b6a1e0174fa6ad4b7db53adaa2e3b"
MODEL_SOURCE_SHA256 = "67b8a4301a4f42f7966451d72b12fbcea6312e591d351f341625cf14a604c009"
COUNTS = {"train": 1531, "validation": 329}
HISTORY_FIELDS = (
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1",
    "train_count", "validation_count", "optimizer_iterations",
)


def atomic_bytes(path, content):
    """Write snapshots with a same-directory replacement on mounted storage."""
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def prepare(config_path, stage_audit_path, output_dir):
    """Package only the training source and the approved baseline configuration."""
    config_path = filesystem_path(config_path)
    config = load_json(config_path)
    if digest(json_bytes(config)) != BASELINE_SHA256:
        raise ValueError("Configuration differs from the approved Phase 5 baseline")
    stage_audit_path = filesystem_path(stage_audit_path)
    audit = load_json(stage_audit_path)
    archive = stage_audit_path.with_name("phase4-stage.zip")
    for key in ("split_sha256", "contract_sha256"):
        if audit[key] != config[key]:
            raise ValueError(f"Phase 4 {key} differs from the baseline")
    if audit["counts"] != COUNTS or audit["archive"] != archive.name:
        raise ValueError("Expected the approved train/validation staging audit")
    if sha256_file(archive) != config["stage_archive_sha256"] or audit["archive_sha256"] != config["stage_archive_sha256"]:
        raise ValueError("Phase 4 archive checksum mismatch")
    root = Path.cwd()
    sources = {name: filesystem_path(root / name).read_bytes() for name in SOURCE_FILES if name != "configs/baseline.json"}
    sources["configs/baseline.json"] = config_path.read_bytes()
    if digest(json_bytes(json.loads(sources["configs/baseline.json"]))) != BASELINE_SHA256:
        raise ValueError("Baseline configuration changed while preparing the source bundle")
    hashes = {name: digest(content) for name, content in sources.items()}
    if (hashes["src/rps/model.py"] != MODEL_SOURCE_SHA256
            or hashes["src/rps/preprocessing.py"] != audit["source_sha256"]["src/rps/preprocessing.py"]):
        raise ValueError("Approved model or preprocessing source checksum mismatch")
    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root, text=True,
    ).strip()
    index = {
        "git_revision": revision, "files": hashes, "config_sha256": BASELINE_SHA256,
        "stage_archive_sha256": config["stage_archive_sha256"],
        "development_manifest_sha256": audit["manifest_sha256"],
    }
    output_dir = filesystem_path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    source_archive = output_dir / "phase6-source.zip"
    with ZipFile(source_archive, "x") as bundle:
        for name in sorted(sources):
            bundle.writestr(ZipInfo(name), sources[name])
        bundle.writestr(ZipInfo("source.json"), json_bytes(index))
    report = index | {"source_archive_sha256": sha256_file(source_archive), "data_archive": str(archive)}
    atomic_bytes(output_dir / "input-audit.json", json_bytes(report))
    return report


def preflight(source_root, source_sha256, archive, expected, data_root):
    from .artifacts import extract_verified
    from .phase4 import verify_stage
    from .preprocessing import validate_contract

    source = load_json(source_root / "source.json")
    if set(source["files"]) != set(SOURCE_FILES):
        raise ValueError("Unexpected source bundle membership")
    for name, checksum in source["files"].items():
        if sha256_file(source_root / name) != checksum:
            raise ValueError(f"Source file checksum mismatch: {name}")
    config = load_json(source_root / "configs/baseline.json")
    if digest(json_bytes(config)) != BASELINE_SHA256 or source["config_sha256"] != BASELINE_SHA256:
        raise ValueError("Approved baseline configuration is required")
    if source["files"]["src/rps/model.py"] != MODEL_SOURCE_SHA256:
        raise ValueError("Approved Phase 5 model source is required")
    if expected != config["stage_archive_sha256"] or expected != source["stage_archive_sha256"]:
        raise ValueError("Expected the approved Phase 4 data archive")
    if not data_root.exists():
        extract_verified(archive, expected, data_root, "stage.json")
    transfer = verify_stage(data_root, archive, expected)
    frozen = load_json(data_root / "contract.json")
    contract = frozen["contract"]
    validate_contract(contract)
    if (transfer["split_sha256"] != config["split_sha256"]
            or transfer["contract_sha256"] != config["contract_sha256"]
            or transfer["counts"] != COUNTS or contract["class_mapping"] != config["class_mapping"]
            or [contract["height"], contract["width"], 3] != config["input_shape"]
            or frozen["preprocessing_sha256"] != source["files"]["src/rps/preprocessing.py"]):
        raise ValueError("Staged data differ from the approved split or preprocessing contract")
    manifest = (data_root / "development.csv").read_bytes()
    if digest(manifest) != source["development_manifest_sha256"]:
        raise ValueError("Filtered manifest checksum mismatch")
    rows = list(csv.DictReader(io.StringIO(manifest.decode("utf-8"), newline="")))
    pins = dict(line.split("==", 1) for line in (source_root / "requirements.txt").read_text().splitlines()
                if "==" in line and not line.lstrip().startswith("#"))
    deployed = {name: version(name) for name in PACKAGES}
    if deployed != {name: pins[name] for name in PACKAGES}:
        raise ValueError(f"Colab dependencies differ from pinned versions: {deployed}")
    identity = {
        "git_revision": source["git_revision"], "source_files": source["files"],
        "source_archive_sha256": source_sha256, "config_sha256": BASELINE_SHA256,
        "stage_archive_sha256": expected, "split_sha256": config["split_sha256"],
        "contract_sha256": config["contract_sha256"], "development_manifest_sha256": digest(manifest),
        "counts": COUNTS, "runtime": transfer["runtime"] | {"packages": deployed},
    }
    return config, contract, rows, identity


def state_digest(variables):
    """Fingerprint ordered tensor values with unambiguous shape and dtype boundaries."""
    checksum = hashlib.sha256()
    for variable in variables:
        array = variable.numpy()
        checksum.update(json_bytes([list(array.shape), array.dtype.str, array.nbytes]))
        checksum.update(array.tobytes())
    return checksum.hexdigest()


def restore_checkpoint(path, record):
    import tensorflow as tf

    if sha256_file(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
    model = tf.keras.models.load_model(path, compile=True, safe_mode=True)
    optimizer = getattr(model, "optimizer", None)
    if (not isinstance(optimizer, tf.keras.optimizers.Adam)
            or int(optimizer.iterations.numpy()) != record["optimizer_iterations"]
            or state_digest(model.weights) != record["weights_sha256"]
            or state_digest(optimizer.variables) != record["optimizer_sha256"]):
        raise ValueError("Checkpoint weights or optimizer state do not match the committed epoch")
    return model


def commit_epoch(directory, model, record):
    """A published JSON record commits a verified checkpoint and its epoch metrics."""
    if int(model.optimizer.iterations.numpy()) != record["optimizer_iterations"]:
        raise ValueError("Optimizer update count differs from the epoch record")
    marker = directory / f"epoch-{record['epoch']:02}.json"
    if marker.exists():
        raise FileExistsError(f"Epoch is already committed: {marker.name}")
    path = directory / f"epoch-{record['epoch']:02}-{uuid4().hex[:10]}.keras"
    with TemporaryDirectory() as temp:
        local = Path(temp) / path.name
        model.save(local)
        checksum = sha256_file(local)
        state = {
            "checkpoint": path.name, "checkpoint_sha256": checksum,
            "weights_sha256": state_digest(model.weights),
            "optimizer_sha256": state_digest(model.optimizer.variables),
        }
        durable = record | state
        restore_checkpoint(local, durable)
        shutil.copyfile(local, path)
    if sha256_file(path) != checksum:
        raise ValueError("Checkpoint changed during persistent storage copy")
    atomic_bytes(marker, json_bytes(durable))
    return durable


def completed_epochs(directory, limit, steps):
    # An orphan .keras file is preserved for inspection and never advances the epoch.
    records = []
    for marker in sorted(directory.glob("epoch-*.json")):
        record = load_json(marker)
        epoch = len(records) + 1
        checkpoint = directory / record["checkpoint"]
        if (record["epoch"] != epoch or epoch > limit or marker.name != f"epoch-{epoch:02}.json"
                or checkpoint.name != record["checkpoint"]
                or record["optimizer_iterations"] != steps * epoch
                or sha256_file(checkpoint) != record["checkpoint_sha256"]):
            raise ValueError(f"Invalid committed epoch: {marker.name}")
        records.append(record)
    return records


def write_history(directory, records):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for record in records:
        val = record["validation"]
        writer.writerow({
            "epoch": record["epoch"], "train_loss": record["train_loss"],
            "train_accuracy": record["train_accuracy"], "val_loss": val["loss"], "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"], "train_count": record["train_count"],
            "validation_count": val["count"], "optimizer_iterations": record["optimizer_iterations"],
        })
    atomic_bytes(directory / "history.csv", buffer.getvalue().encode())


def plot_history(path, records):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 3.4), layout="constrained")
    epochs = [record["epoch"] for record in records]
    loss, accuracy, f1 = figure.subplots(1, 3)
    for axis, key, title in ((loss, "loss", "Sparse loss"), (accuracy, "accuracy", "Accuracy")):
        axis.plot(epochs, [r[f"train_{key}"] for r in records], label="Train")
        axis.plot(epochs, [r["validation"][key] for r in records], label="Validation")
        axis.set(title=title, xlabel="Epoch")
        axis.legend()
    f1.plot(epochs, [r["validation"]["macro_f1"] for r in records])
    f1.set(title="Whole-validation macro F1", xlabel="Epoch", ylim=(0, 1))
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    atomic_bytes(path, buffer.getvalue())


def export_run(directory, data_root, config_path, contract, validation_rows, records, metadata):
    import tensorflow as tf
    from .artifacts import write_bundle
    from .evaluate import best_epoch
    from .model import checked_scores
    from .preprocessing import preprocess

    best, final = best_epoch(records), records[-1]
    config = load_json(config_path)
    if sha256_file(config_path) != metadata["source_files"]["configs/baseline.json"]:
        raise ValueError("Baseline configuration changed during execution")
    run = metadata | {
        "status": "complete", "completed_epochs": len(records), "best_epoch": best["epoch"],
        "final_epoch": final["epoch"], "best_macro_f1": best["validation"]["macro_f1"],
        "best_model_sha256": best["checkpoint_sha256"], "final_model_sha256": final["checkpoint_sha256"],
        "checkpoint_rule": "highest exact whole-validation macro F1; earliest epoch on exact tie",
        "best_validation": best["validation"],
    }
    reference = min(validation_rows, key=lambda row: row["image_id"])
    image = data_root / reference["relative_path"]
    best_path = directory / "epochs" / best["checkpoint"]
    if sha256_file(image) != reference["file_sha256"] or sha256_file(best_path) != best["checkpoint_sha256"]:
        raise ValueError("Reference image or best checkpoint checksum mismatch")
    with tf.device("/CPU:0"):
        model = tf.keras.models.load_model(best_path, compile=False, safe_mode=True)
        scores = checked_scores(model, preprocess(image, contract)[None])[0]
    with TemporaryDirectory() as temp:
        work = Path(temp)
        records_to_write = {
            "run.json": run, "class-mapping.json": config["class_mapping"], "epochs.json": records,
            "reference.json": {
                "image_id": reference["image_id"], "split": "validation", "image_sha256": reference["file_sha256"],
                "scores": scores.tolist(), "top_class_index": int(scores.argmax()), "device": "/CPU:0",
                "model_sha256": best["checkpoint_sha256"],
            },
        }
        for name, value in records_to_write.items():
            (work / name).write_bytes(json_bytes(value))
        files = {name: work / name for name in records_to_write}
        files.update({
            "baseline.json": config_path,
            "best.keras": best_path, "final.keras": directory / "epochs" / final["checkpoint"],
            "history.csv": directory / "history.csv", "learning-curves.png": directory / "learning-curves.png",
            "contract.json": data_root / "contract.json", "reference.png": image,
            "recovery.json": directory / "recovery.json",
        })
        export = directory / f"{metadata['run_id']}-export.zip"
        if export.exists():
            # Preserve an earlier export if the runtime stopped before its completion record.
            export = directory / f"{metadata['run_id']}-recovered-{uuid4().hex[:10]}-export.zip"
        checksum = write_bundle(export, files)
    atomic_bytes(directory / "run.json", json_bytes(run | {"export_file": export.name, "export_sha256": checksum}))
    print(f"Best epoch {best['epoch']} with validation macro F1 {best['validation']['macro_f1']:.6f}", flush=True)
    print(f"Export {export}\nExport SHA-256 {checksum}", flush=True)


def train(source_root, source_sha256, archive, expected, data_root, directory, mode):
    if sys.platform != "linux" or not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Full training requires hosted Colab with mounted Google Drive")
    import tensorflow as tf
    from .evaluate import evaluate_validation
    from .model import build_model
    from .preprocessing import make_dataset

    config, contract, rows, identity = preflight(source_root, source_sha256, archive, expected, data_root)
    hardware = tf.config.list_physical_devices("GPU")
    identity["runtime"]["device"] = "/GPU:0" if hardware else "/CPU:0"
    if hardware:
        identity["runtime"]["accelerator"] = tf.config.experimental.get_device_details(hardware[0]).get("device_name")
    identity["run_id"] = directory.name
    settings = config["training"]
    epochs, batch = settings["epochs"], settings["batch_size"]
    steps, validation_steps = (math.ceil(COUNTS[part] / batch) for part in ("train", "validation"))
    epochs_dir = directory / "epochs"
    run_path, recovery_path = directory / "run.json", directory / "recovery.json"
    tf.keras.utils.set_random_seed(config["seed"])
    tf.config.experimental.enable_op_determinism()
    event = {"time": datetime.now(timezone.utc).isoformat(), "event": mode}
    if mode == "new":
        directory.mkdir(parents=True, exist_ok=False)
        epochs_dir.mkdir()
        records, events = [], []
        with tf.device(identity["runtime"]["device"]):
            model = build_model(config)
        options = {key: value for key, value in settings["optimizer"].items() if key != "name"}
        model.compile(optimizer=tf.keras.optimizers.Adam(**options),
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                      metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    else:
        previous = load_json(run_path)
        if any(previous[key] != value for key, value in identity.items()) or previous["status"] == "complete":
            raise ValueError("Resume requires matching source, data and runtime identities and an incomplete run")
        records = completed_epochs(epochs_dir, epochs, steps)
        if not records:
            raise ValueError("No verified completed epoch. Preserve this attempt and start a new run ID.")
        latest = records[-1]
        with tf.device(identity["runtime"]["device"]):
            model = restore_checkpoint(epochs_dir / latest["checkpoint"], latest)
        events = load_json(recovery_path)
        event.update(previous_status=previous["status"], restored_epoch=latest["epoch"],
                     checkpoint_sha256=latest["checkpoint_sha256"], optimizer_iterations=latest["optimizer_iterations"])
    events.append(event)
    atomic_bytes(recovery_path, json_bytes(events))
    metadata = identity | {"started_at": events[0]["time"]}
    atomic_bytes(run_path, json_bytes(metadata | {"status": "running"}))
    validation_rows = [row for row in rows if row["split"] == "validation"]
    expected_labels = [config["class_mapping"][row["label"]] for row in validation_rows]
    print(json.dumps(identity, indent=2), flush=True)
    try:
        validation = make_dataset(rows, data_root, contract, "validation", batch_size=batch, augment=False)
        if int(validation.cardinality().numpy()) != validation_steps:
            raise ValueError("Validation batch count differs from the staged split")
        write_history(directory, records)
        for epoch in range(len(records) + 1, epochs + 1):
            seed = config["seed"] + epoch - 1
            tf.random.set_seed(seed)
            training = make_dataset(rows, data_root, contract, "train", batch_size=batch, seed=seed, augment=False)
            if int(training.cardinality().numpy()) != steps:
                raise ValueError("Training batch count differs from the staged split")
            started = perf_counter()
            with tf.device(identity["runtime"]["device"]):
                history = model.fit(training, initial_epoch=epoch - 1, epochs=epoch, verbose=2).history
                metrics = evaluate_validation(model, validation, expected_labels)
            loss, accuracy = (float(history[key][0]) for key in ("loss", "accuracy"))
            if (metrics["count"] != COUNTS["validation"] or not all(map(math.isfinite, (loss, accuracy)))
                    or int(model.optimizer.iterations.numpy()) != epoch * steps):
                raise ValueError("Epoch coverage, optimizer iterations or training metrics are invalid")
            record = {
                "epoch": epoch, "shuffle_seed": seed, "train_loss": loss, "train_accuracy": accuracy,
                "train_count": COUNTS["train"], "validation": metrics, "optimizer_iterations": epoch * steps,
                "elapsed_seconds": perf_counter() - started,
            }
            if hardware:
                try:
                    record["gpu_peak_bytes"] = tf.config.experimental.get_memory_info("GPU:0")["peak"]
                except (ValueError, tf.errors.OpError):
                    record["gpu_peak_bytes"] = None
            records.append(commit_epoch(epochs_dir, model, record))
            write_history(directory, records)
            print(f"Epoch {epoch}: val_loss={metrics['loss']:.6f} val_accuracy={metrics['accuracy']:.6f} "
                  f"val_macro_f1={metrics['macro_f1']:.6f} ({metrics['count']} images)", flush=True)
        plot_history(directory / "learning-curves.png", records)
        export_run(directory, data_root, source_root / "configs/baseline.json", contract,
                   validation_rows, records, metadata)
    except (Exception, KeyboardInterrupt) as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        atomic_bytes(run_path, json_bytes(metadata | {
            "status": status, "completed_epochs": len(records), "error": str(error),
        }))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("prepare")
    for flag in ("config", "stage-audit", "output-dir"):
        local.add_argument(f"--{flag}", type=Path, required=True)
    hosted = commands.add_parser("run")
    for flag in ("source-root", "data-archive", "data-root", "run-dir"):
        hosted.add_argument(f"--{flag}", type=Path, required=True)
    hosted.add_argument("--source-sha256", required=True)
    hosted.add_argument("--data-sha256", required=True)
    hosted.add_argument("--mode", choices=("new", "resume"), required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.config, args.stage_audit, args.output_dir), indent=2))
    else:
        train(args.source_root, args.source_sha256, args.data_archive, args.data_sha256, args.data_root,
              args.run_dir, args.mode)


if __name__ == "__main__":
    main()
