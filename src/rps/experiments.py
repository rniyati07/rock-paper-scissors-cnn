"""Registered Phase 8 interventions and their frozen baseline controls."""

from copy import deepcopy
import re

from .phase4 import json_bytes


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
APPROVAL_SOURCE = "configs/translation-preview-approval.json"
EXPERIMENT_MODULE = "src/rps/experiments.py"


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
    import tensorflow as tf

    from .model import build_model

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
