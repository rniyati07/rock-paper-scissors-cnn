"""TP-15 checks using hand-counted validation predictions."""

import math

import numpy as np
import pytest
import tensorflow as tf

from src.rps.evaluate import best_epoch, evaluate_validation


LABELS = np.array([0, 0, 1, 2, 2], dtype=np.int32)
SCORES = np.array([
    [0.625, 0.25, 0.125],
    [0.25, 0.625, 0.125],
    [0.125, 0.75, 0.125],
    [0.5, 0.375, 0.125],
    [0.25, 0.75, 0.0],
], dtype=np.float32)
CONFUSION = [[1, 1, 0], [0, 1, 0], [1, 1, 0]]
METRIC_TOLERANCE = {"abs": 1e-12, "rel": 0}


@pytest.fixture
def probability_model():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(3,), dtype="float32"),
        tf.keras.layers.Activation("linear", dtype="float32"),
    ])


@pytest.mark.parametrize("groups", [
    [[0, 1, 2], [3, 4]],
    [[0, 1], [2, 3], [4]],
    [[3, 4], [0, 1, 2]],
])
def test_tp15_metrics_match_whole_split_reference_for_unequal_or_reordered_batches(probability_model, groups):
    batches = [(SCORES[group], LABELS[group]) for group in groups]
    order = [index for group in groups for index in group]
    result = evaluate_validation(probability_model, batches, LABELS[order])

    assert result["count"] == 5
    assert result["confusion_matrix"] == CONFUSION
    assert result["accuracy"] == pytest.approx(2 / 5, **METRIC_TOLERANCE)
    assert result["macro_precision"] == pytest.approx(5 / 18, **METRIC_TOLERANCE)
    assert result["macro_recall"] == pytest.approx(1 / 2, **METRIC_TOLERANCE)
    assert result["macro_f1"] == pytest.approx(1 / 3, **METRIC_TOLERANCE)
    expected_loss = -sum(math.log(p) for p in (0.625, 0.25, 0.75, 0.125, tf.keras.backend.epsilon())) / 5
    assert result["loss"] == pytest.approx(expected_loss, **METRIC_TOLERANCE)

    assert list(result["per_class"]) == ["rock", "paper", "scissors"]
    assert [metrics["support"] for metrics in result["per_class"].values()] == [2, 1, 2]
    assert result["per_class"]["rock"] == pytest.approx(
        {"precision": 1 / 2, "recall": 1 / 2, "f1": 1 / 2, "support": 2}, **METRIC_TOLERANCE,
    )
    assert result["per_class"]["paper"] == pytest.approx(
        {"precision": 1 / 3, "recall": 1, "f1": 1 / 2, "support": 1}, **METRIC_TOLERANCE,
    )
    assert result["per_class"]["scissors"] == {"precision": 0, "recall": 0, "f1": 0, "support": 2}


@pytest.mark.parametrize(("labels", "message"), [
    (LABELS[:-1], "count"),
    (LABELS[[0, 2, 1, 3, 4]], "order"),
    (np.array([0, 0, 1, 2, 3], dtype=np.int32), "class IDs"),
])
def test_tp15_rejects_manifest_mismatch(probability_model, labels, message):
    with pytest.raises(ValueError, match=message):
        evaluate_validation(probability_model, [(SCORES, labels)], LABELS)


def test_tp15_rejects_missing_samples_in_an_aligned_batch(probability_model):
    with pytest.raises(ValueError, match="count"):
        evaluate_validation(probability_model, [(SCORES[:-1], LABELS[:-1])], LABELS)


def test_tp15_rejects_nonfinite_scores(probability_model):
    scores = SCORES.copy()
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="scores"):
        evaluate_validation(probability_model, [(scores, LABELS)], LABELS)


def test_tp15_rejects_empty_validation(probability_model):
    with pytest.raises(ValueError, match="empty"):
        evaluate_validation(probability_model, [], [])


def test_tp15_checkpoint_uses_highest_full_split_macro_f1():
    lower = {"epoch": 1, "validation": {"macro_f1": 1 / 3, "confusion_matrix": CONFUSION}}
    higher = {"epoch": 2, "validation": {
        "macro_f1": 5 / 9, "confusion_matrix": [[2, 0, 0], [0, 1, 0], [2, 0, 0]],
    }}
    assert best_epoch([lower, higher]) is higher


def test_tp15_checkpoint_uses_earliest_epoch_for_exact_f1_tie():
    early = {"epoch": 2, "validation": {"macro_f1": 1 / 3, "confusion_matrix": CONFUSION}}
    late = {"epoch": 3, "validation": {
        "macro_f1": 1 / 3, "confusion_matrix": [[2, 0, 0], [0, 0, 1], [0, 2, 0]],
    }}
    assert best_epoch([late, early]) is early


def test_tp15_checkpoint_distinguishes_scores_with_the_same_float_representation():
    count = 10**17
    almost_perfect = {"epoch": 1, "validation": {
        "macro_f1": 1.0, "confusion_matrix": [[count - 1, 1, 0], [0, count, 0], [0, 0, count]],
    }}
    perfect = {"epoch": 2, "validation": {
        "macro_f1": 1.0, "confusion_matrix": [[count, 0, 0], [0, count, 0], [0, 0, count]],
    }}
    assert best_epoch([almost_perfect, perfect]) is perfect
