"""Owner-run TP-14 checks with a small compiled checkpoint fixture."""

import csv

import numpy as np
import pytest
import tensorflow as tf

from src.rps.phase4 import json_bytes
from src.rps.train import commit_epoch, completed_epochs, restore_checkpoint, state_digest, write_history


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
    orphan = tmp_path / "epoch-02-uncommitted.keras"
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
    (tmp_path / "epoch-01.json").write_bytes(json_bytes(record | {"checkpoint_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="Invalid committed epoch"):
        completed_epochs(tmp_path, limit=3, steps=2)
    (tmp_path / "epoch-01.json").rename(tmp_path / "epoch-02.json")
    with pytest.raises(ValueError, match="Invalid committed epoch"):
        completed_epochs(tmp_path, limit=3, steps=2)
