"""Check the training runtime, baseline architecture, serialization, and recovery."""

import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import tensorflow as tf

from src.rps.artifacts import digest, json_bytes, load_json
from src.rps.model import build_model, checked_scores, signature
from src.rps.train import commit_epoch, completed_epochs, restore_checkpoint, state_digest, write_history


ROOT = Path(__file__).resolve().parents[1]
SMOKE_INPUT = [[1.0, 2.0]]


def test_python_and_tensorflow_can_use_local_cpu():
    assert sys.version_info[:2] == (3, 13)
    assert tf.config.list_physical_devices("CPU")
    assert tf.keras.version() == version("keras")


def test_colab_export_loads_on_windows_cpu():
    artifact_dir = os.environ.get("RPS_COLAB_SMOKE_DIR")
    if not artifact_dir:
        pytest.skip("Set RPS_COLAB_SMOKE_DIR to the downloaded smoke artifact directory")

    model_path = Path(artifact_dir) / "smoke.keras"
    reference = json.loads(
        (model_path.parent / "reference.json").read_text(encoding="utf-8")
    )
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == reference["model_sha256"]
    assert reference["python"].split(".")[:2] == ["3", "13"]
    for dependency in ("tensorflow", "keras", "numpy"):
        assert reference[dependency] == version(dependency)

    with tf.device("/CPU:0"):
        model = tf.keras.models.load_model(model_path, compile=False)
        local_scores = model(tf.constant(SMOKE_INPUT, dtype=tf.float32), training=False).numpy()

    reference_scores = np.asarray(reference["scores"], dtype=np.float32)
    assert local_scores.shape == reference_scores.shape == (1, 2)
    assert np.isfinite(local_scores).all() and np.isfinite(reference_scores).all()
    np.testing.assert_allclose(local_scores, reference_scores, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(local_scores.argmax(axis=1), reference_scores.argmax(axis=1))
    print(f"TP-01 portability maximum absolute score difference: {np.max(np.abs(local_scores - reference_scores)):.9g}")


@pytest.fixture
def config():
    return load_json(ROOT / "configs/training/baseline.json")


@pytest.fixture
def model(config):
    with tf.device("/CPU:0"):
        return build_model(config)


def example_batch(size):
    image = np.linspace(0, 1, 96 * 144 * 3, dtype=np.float32).reshape(96, 144, 3)
    return np.stack([np.roll(image, shift, axis=1) for shift in range(size)])


def test_tp12_architecture_and_frozen_contract(model, config):
    contract = load_json(ROOT / "configs/dataset/drgfreeman_rps_v1.json")["contract"]
    assert config["contract_sha256"] == digest(json_bytes(contract))
    assert config["class_mapping"] == contract["class_mapping"] == {"rock": 0, "paper": 1, "scissors": 2}
    assert (contract["height"], contract["width"], 3) == tuple(config["input_shape"])
    assert config["training"]["augmentation"] is False
    assert signature(model) == {
        "input_shape": [None, 96, 144, 3], "output_shape": [None, 3],
        "input_dtype": "float32", "output_dtype": "float32",
    }
    layers = [
        ("Conv2D", (96, 144, 16), 448), ("MaxPooling2D", (48, 72, 16), 0),
        ("Conv2D", (48, 72, 24), 3480), ("MaxPooling2D", (24, 36, 24), 0),
        ("Conv2D", (24, 36, 32), 6944), ("MaxPooling2D", (12, 18, 32), 0),
        ("Flatten", (6912,), 0), ("Dense", (24,), 165912), ("Dense", (3,), 75),
    ]
    # The exact layer sequence also guards against a second input normalization.
    assert [(type(layer).__name__, tuple(layer.output.shape[1:]), layer.count_params())
            for layer in model.layers] == layers
    for conv in model.layers[0:6:2]:
        assert (conv.kernel_size, conv.strides, conv.padding) == ((3, 3), (1, 1), "same")
        assert tf.keras.activations.serialize(conv.activation) == "relu"
    for pool in model.layers[1:6:2]:
        assert (pool.pool_size, pool.strides, pool.padding) == ((2, 2), (2, 2), "valid")
    assert tf.keras.activations.serialize(model.layers[-2].activation) == "relu"
    assert tf.keras.activations.serialize(model.layers[-1].activation) == "softmax"
    assert model.count_params() == sum(int(np.prod(weight.shape)) for weight in model.trainable_weights) == 176859


@pytest.mark.parametrize("size", [1, 3])
def test_tp12_probabilities_and_sparse_loss(model, config, size):
    with tf.device("/CPU:0"):
        probabilities = checked_scores(model, example_batch(size))
        labels = np.arange(size, dtype=np.int32)
        training = config["training"]
        assert training["loss"] == "sparse_categorical_crossentropy" and training["from_logits"] is False
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=training["from_logits"])
        value = float(loss(labels, probabilities))
    assert probabilities.shape == (size, 3)
    assert np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
    assert np.isfinite(value)
    np.testing.assert_allclose(value, -np.log(probabilities[np.arange(size), labels]).mean(), atol=1e-6, rtol=0)


def test_tp12_rejects_incompatible_inputs(model, config):
    with pytest.raises(ValueError, match="expected shape|incompatible"):
        model(np.zeros((1, 95, 144, 3), dtype=np.float32), training=False)
    with pytest.raises(ValueError, match="frozen Phase 4"):
        build_model(config | {"class_mapping": {"rock": 1, "paper": 0, "scissors": 2}})
    with pytest.raises(ValueError, match="frozen Phase 4"):
        build_model(config | {"input_shape": [144, 96, 3]})


def test_tp12_initialization_is_reproducible(model, config):
    with tf.device("/CPU:0"):
        same = build_model(config)
        different = build_model(config | {"seed": config["seed"] + 1})
    for original, rebuilt in zip(model.get_weights(), same.get_weights(), strict=True):
        np.testing.assert_array_equal(original, rebuilt)
    assert not np.array_equal(model.get_weights()[0], different.get_weights()[0])


def test_tp13_untrained_keras_reload_on_cpu(model, tmp_path):
    inputs = example_batch(3)
    path = tmp_path / "untrained.keras"
    with tf.device("/CPU:0"):
        before = checked_scores(model, inputs)
        model.save(path)
        restored = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        after = checked_scores(restored, inputs)
    assert signature(model) == signature(restored)
    np.testing.assert_array_equal(before.argmax(axis=1), after.argmax(axis=1))
    np.testing.assert_allclose(before, after, atol=1e-6, rtol=0)


@pytest.fixture
def checkpoint(tmp_path):
    with tf.device("/CPU:0"):
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(2,)),
            tf.keras.layers.Dense(3, activation="softmax"),
        ])
        optimizer = tf.keras.optimizers.Adam()
        model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy")
        optimizer.build(model.trainable_variables)
        optimizer.iterations.assign(2)
        for variable in optimizer.variables[2:]:
            variable.assign(tf.ones_like(variable) * 0.125)
        record = commit_epoch(tmp_path, model, {
            "epoch": 1, "optimizer_iterations": 2, "train_loss": 0.9, "train_accuracy": 0.5,
            "train_count": 5, "validation": {"loss": 0.8, "accuracy": 2 / 3, "macro_f1": 5 / 9, "count": 3},
        })
    return model, record


def test_tp14_interrupt_ignores_incomplete_next_epoch_and_restores_state(tmp_path, checkpoint):
    model, record = checkpoint
    orphan = tmp_path / "epoch_02_uncommitted.keras"
    orphan.write_bytes(b"unfinished copy")
    records = completed_epochs(tmp_path, limit=3, steps=2)
    assert records == [record]
    with tf.device("/CPU:0"):
        restored = restore_checkpoint(tmp_path / record["checkpoint"], record)
    for expected, actual in zip(model.weights, restored.weights, strict=True):
        np.testing.assert_array_equal(expected.numpy(), actual.numpy())
    assert state_digest(restored.optimizer.variables) == state_digest(model.optimizer.variables)
    assert int(restored.optimizer.iterations.numpy()) == 2
    write_history(tmp_path, records)
    with (tmp_path / "history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["epoch"], row["train_count"], row["validation_count"]) for row in rows] == [("1", "5", "3")]
    assert orphan.read_bytes() == b"unfinished copy"


@pytest.mark.parametrize("key", ["optimizer_sha256", "weights_sha256"])
def test_tp14_rejects_incorrect_state(tmp_path, checkpoint, key):
    _, record = checkpoint
    with pytest.raises(ValueError, match="weights or optimizer state"):
        restore_checkpoint(tmp_path / record["checkpoint"], record | {key: "0" * 64})


def test_tp14_resume_rejects_wrong_checkpoint_hash_and_epoch_gap(tmp_path, checkpoint):
    _, record = checkpoint
    (tmp_path / "epoch_01.json").write_bytes(json_bytes(record | {"checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="Invalid committed epoch"):
        completed_epochs(tmp_path, limit=3, steps=2)
    (tmp_path / "epoch_01.json").rename(tmp_path / "epoch_02.json")
    with pytest.raises(ValueError, match="Invalid committed epoch"):
        completed_epochs(tmp_path, limit=3, steps=2)


def test_legacy_markers_require_archived_training_source(tmp_path):
    (tmp_path / "epoch-01.json").touch()
    with pytest.raises(ValueError, match="archived training source"):
        completed_epochs(tmp_path, limit=3, steps=2)
