"""TP-12 and TP-13 checks for the untrained baseline."""

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.rps.model import build_model, checked_scores, signature
from src.rps.phase4 import digest, json_bytes, load_json


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_json(ROOT / "configs/baseline.json")


@pytest.fixture
def model(config):
    with tf.device("/CPU:0"):
        return build_model(config)


def example_batch(size):
    image = np.linspace(0, 1, 96 * 144 * 3, dtype=np.float32).reshape(96, 144, 3)
    return np.stack([np.roll(image, shift, axis=1) for shift in range(size)])


def test_tp12_architecture_and_frozen_contract(model, config):
    contract = load_json(ROOT / "configs/data.json")["contract"]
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
