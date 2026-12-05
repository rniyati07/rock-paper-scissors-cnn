"""Build and validate the baseline and registered experiment models."""

from copy import deepcopy
import re

import numpy as np
import tensorflow as tf

from .artifacts import json_bytes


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


GAP_ID = "gap-001"
TRANSLATION_ID = "translate-001"
GAP_PARAMETERS = 11739
TRANSLATION_SETTINGS = {
    "rotation_degrees": 0,
    "translation_fraction": 0.04,
    "zoom_fraction": 0,
    "brightness_delta": 0,
    "horizontal_flip": False,
}
_REGISTERED = {
    GAP_ID: {"experiment_id": GAP_ID, "factor": "pooling", "value": "global_average"},
    TRANSLATION_ID: {
        "experiment_id": TRANSLATION_ID, "factor": "translation_fraction",
        "value": TRANSLATION_SETTINGS["translation_fraction"],
    },
}
EXPERIMENT_SOURCE = "configs/experiment.json"
APPROVAL_SOURCE = "configs/translation_preview_approval.json"
LEGACY_EXPERIMENT_MODULE = "src/rps/experiments.py"
EXPERIMENT_MODULE = "src/rps/model.py"


def experiment_spec(spec):
    """Require one registered experiment with no additional settings."""
    if not isinstance(spec, dict) or not isinstance(spec.get("experiment_id"), str):
        raise ValueError("Expected a registered Phase 8 experiment specification")
    expected = _REGISTERED.get(spec["experiment_id"])
    if expected is None or json_bytes(spec) != json_bytes(expected):
        raise ValueError("Phase 8 experiment differs from its registered factor and value")
    return expected.copy()


def effective_config(baseline, spec):
    """Resolve the only approved changes against the frozen configuration."""
    resolved = deepcopy(baseline)
    if experiment_spec(spec)["experiment_id"] == GAP_ID:
        resolved["architecture"].update(pooling="global_average", trainable_parameters=GAP_PARAMETERS)
    else:
        resolved["training"].update(augmentation=True, augmentation_settings=TRANSLATION_SETTINGS.copy())
    return resolved


def translation_approval(approval, baseline):
    """Verify the immutable preview approval and its development identities."""
    if not isinstance(approval, dict):
        raise ValueError("Translation requires an approved train-only preview record")
    preview = approval.get("preview_sha256")
    note = approval.get("approval_ref")
    if (not isinstance(preview, str) or re.fullmatch(r"[0-9a-f]{64}", preview) is None
            or not isinstance(note, str) or not note.strip()):
        raise ValueError("Translation approval requires a preview SHA-256 and approval reference")
    expected = {
        "schema_version": 1, "experiment_id": TRANSLATION_ID,
        "preview_sha256": preview, "stage_sha256": baseline["stage_archive_sha256"],
        "contract_sha256": baseline["contract_sha256"], "split_sha256": baseline["split_sha256"],
        "settings": TRANSLATION_SETTINGS.copy(), "approval_ref": note,
    }
    if json_bytes(approval) != json_bytes(expected):
        raise ValueError("Translation approval differs from the registered settings or frozen identities")
    return expected


def require_t4(runtime):
    if runtime.get("device") != "/GPU:0" or runtime.get("accelerator") not in ("Tesla T4", "NVIDIA T4", "T4"):
        raise ValueError("Phase 8 experiments require the hosted Colab T4 GPU")


def build_experiment_model(baseline, spec):
    """Build from scratch, replacing the baseline's Flatten only for GAP."""
    baseline_model = build_model(baseline)
    if experiment_spec(spec)["experiment_id"] == TRANSLATION_ID:
        return baseline_model

    def clone_layer(layer):
        if isinstance(layer, tf.keras.layers.Flatten):
            return tf.keras.layers.GlobalAveragePooling2D(
                data_format="channels_last", name="global_average", dtype="float32",
            )
        return layer.__class__.from_config(layer.get_config())

    model = tf.keras.models.clone_model(baseline_model, clone_function=clone_layer)
    if model.count_params() != GAP_PARAMETERS:
        raise ValueError("GAP parameter count differs from its registered architecture")
    return model
