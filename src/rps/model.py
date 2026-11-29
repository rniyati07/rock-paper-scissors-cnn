"""Build the untrained baseline and record owner-run CPU smoke evidence."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tensorflow as tf

from .dataset import filesystem_path, sha256_file
from .phase4 import digest, json_bytes, load_json
from .preprocessing import validate_contract


INPUT_SHAPE = (96, 144, 3)
CLASS_MAPPING = {"rock": 0, "paper": 1, "scissors": 2}
TOLERANCE = 1e-6


def build_model(config):
    """Accept RGB tensors normalized by the shared preprocessing pipeline."""
    if tuple(config["input_shape"]) != INPUT_SHAPE or config["class_mapping"] != CLASS_MAPPING:
        raise ValueError("Model input shape and class mapping must match the frozen Phase 4 contract")
    settings = config["architecture"]
    seed = config["seed"]
    layers = tf.keras.layers
    init = tf.keras.initializers
    stack = [tf.keras.Input(shape=INPUT_SHAPE, dtype="float32", name="normalized_rgb")]
    for layer_number, filters in enumerate(settings["filters"], start=1):
        stack.extend([
            layers.Conv2D(
                filters, 3, strides=1, padding="same", activation="relu", data_format="channels_last",
                kernel_initializer=init.HeNormal(seed=seed + layer_number), bias_initializer="zeros",
                name=f"conv_{layer_number}", dtype="float32",
            ),
            layers.MaxPooling2D(2, strides=2, padding="valid", data_format="channels_last",
                                name=f"pool_{layer_number}", dtype="float32"),
        ])
    stack.extend([
        layers.Flatten(data_format="channels_last", name="flatten", dtype="float32"),
        layers.Dense(
            settings["dense_units"], activation="relu", kernel_initializer=init.HeNormal(seed=seed + 4),
            bias_initializer="zeros", name="gesture_features", dtype="float32",
        ),
        layers.Dense(
            len(CLASS_MAPPING), activation="softmax", kernel_initializer=init.GlorotUniform(seed=seed + 5),
            bias_initializer="zeros", name="gesture_probabilities", dtype="float32",
        ),
    ])
    model = tf.keras.Sequential(stack, name="rps_baseline")
    if model.count_params() != settings["trainable_parameters"]:
        raise ValueError("Model parameter count differs from the approved configuration")
    return model


def training_reference(stage_audit_path, config):
    """Read the verified Phase 4 training tensor without opening local dataset files."""
    stage_audit_path = filesystem_path(stage_audit_path)
    audit = load_json(stage_audit_path)
    archive = stage_audit_path.with_name("phase4-stage.zip")
    if (audit["archive"] != archive.name or audit["archive_sha256"] != config["stage_archive_sha256"]
            or audit["split_sha256"] != config["split_sha256"]
            or audit["contract_sha256"] != config["contract_sha256"]):
        raise ValueError("Staging audit differs from the approved Phase 4 identities")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != audit["archive_sha256"]:
            raise ValueError("Phase 4 staging ZIP checksum mismatch")
        stream.seek(0)
        with ZipFile(stream) as bundle:
            index = json.loads(bundle.read("stage.json"))
            approved = json.loads(bundle.read("contract.json"))
            manifest = bundle.read("development.csv")
            reference = bundle.read("reference.npy")
    contract = approved["contract"]
    validate_contract(contract)
    if (digest(json_bytes(contract)) != config["contract_sha256"]
            or approved["contract_sha256"] != config["contract_sha256"]
            or index["contract_sha256"] != config["contract_sha256"]
            or approved["split_sha256"] != config["split_sha256"]
            or index["split_sha256"] != config["split_sha256"]
            or (contract["height"], contract["width"], 3) != tuple(config["input_shape"])
            or contract["class_mapping"] != config["class_mapping"]):
        raise ValueError("Staged preprocessing contract or split differs from the approved identities")
    if (digest(manifest) != audit["manifest_sha256"]
            or digest(manifest) != index["files"]["development.csv"]
            or digest(reference) != index["files"]["reference.npy"]):
        raise ValueError("Staged manifest or reference tensor checksum mismatch")
    rows = list(csv.DictReader(io.StringIO(manifest.decode("utf-8"), newline="")))
    ref_rows = [row for row in rows if row["image_id"] == index["reference_id"]]
    if (any(row["split"] not in {"train", "validation"} for row in rows)
            or len(ref_rows) != 1 or ref_rows[0]["split"] != "train"):
        raise ValueError("Expected a unique training reference in the development-only manifest")
    array = np.load(io.BytesIO(reference), allow_pickle=False)
    if (array.shape != INPUT_SHAPE or array.dtype != np.float32 or not np.isfinite(array).all()
            or array.min() < 0 or array.max() > 1):
        raise ValueError("Expected a finite 96 × 144 × 3 float32 reference tensor in [0, 1]")
    return array[None], CLASS_MAPPING[ref_rows[0]["label"]], index["reference_id"]


def signature(model):
    return {
        "input_shape": list(model.input_shape), "output_shape": list(model.output_shape),
        "input_dtype": tf.as_dtype(model.inputs[0].dtype).name,
        "output_dtype": tf.as_dtype(model.outputs[0].dtype).name,
    }


def checked_scores(model, inputs):
    scores = model(inputs, training=False).numpy()
    if (scores.shape != (len(inputs), 3) or scores.dtype != np.float32 or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1
            or np.max(np.abs(scores.sum(axis=1) - 1)) > TOLERANCE):
        raise ValueError("Model scores fail the Phase 5 softmax contract")
    return scores


def smoke(config_path, stage_audit_path, output_dir):
    """Verify one fixed development input and publish an untrained .keras artifact."""
    config = load_json(filesystem_path(config_path))
    inputs, label, reference_id = training_reference(stage_audit_path, config)
    evidence_dir = filesystem_path(output_dir)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    if evidence_dir.exists():
        raise FileExistsError(f"Evidence already exists at {output_dir}. Use a new output directory.")
    with TemporaryDirectory(dir=evidence_dir.parent) as work:
        staged = Path(work) / "evidence"
        staged.mkdir()
        model_path = staged / "untrained.keras"
        with tf.device("/CPU:0"):
            model = build_model(config)
            repeated = build_model(config)
            if any(not np.array_equal(left, right)
                   for left, right in zip(model.get_weights(), repeated.get_weights(), strict=True)):
                raise ValueError("Baseline initialization differs for the same seed")
            before = checked_scores(model, inputs)
            loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
            loss_value = float(loss(np.array([label], dtype=np.int32), before))
            if not np.isfinite(loss_value):
                raise ValueError("Sparse categorical cross-entropy returned a non-finite value")
            model.save(model_path)
            restored = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
            after = checked_scores(restored, inputs)
        delta = float(np.max(np.abs(before - after)))
        if (signature(model) != signature(restored) or not np.array_equal(before.argmax(1), after.argmax(1))
                or delta > TOLERANCE):
            raise ValueError(f"Saved untrained model failed reload parity. Maximum score difference {delta}")
        summary = ["Untrained baseline serialization smoke artifact"]
        model.summary(print_fn=summary.append)
        (staged / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        report = {
            "artifact": model_path.name, "artifact_type": "untrained_serialization_smoke",
            "artifact_sha256": sha256_file(model_path), "config_sha256": digest(json_bytes(config)),
            "model_source_sha256": sha256_file(Path(__file__)), "git_head": revision,
            "split_sha256": config["split_sha256"], "contract_sha256": config["contract_sha256"],
            "stage_archive_sha256": config["stage_archive_sha256"], "reference_id": reference_id,
            "seed": config["seed"], "class_mapping": config["class_mapping"],
            "runtime": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": tf.keras.version(),
                        "numpy": np.__version__, "device": "/CPU:0"},
            "TP-12": {"signatures": signature(model), "trainable_parameters": model.count_params(),
                      "reproducible_initialization": True, "reference_scores": before[0].tolist(),
                      "reference_sparse_loss": loss_value, "softmax_sum_tolerance": TOLERANCE},
            "TP-13": {"max_abs_score_difference": delta, "tolerance": TOLERANCE,
                      "top_class_index": int(after[0].argmax()), "reload_signatures": signature(restored)},
        }
        (staged / "smoke.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(evidence_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("smoke", help="Save and reload an untrained CPU model")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--stage-audit", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(smoke(args.config, args.stage_audit, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
