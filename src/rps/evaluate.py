"""Evaluate the ordered validation split and rank completed epochs."""

from fractions import Fraction

import numpy as np
import tensorflow as tf

from .model import CLASS_MAPPING, checked_scores


CLASS_NAMES = tuple(sorted(CLASS_MAPPING, key=CLASS_MAPPING.get))
CLASS_COUNT = len(CLASS_NAMES)


def _labels(values):
    labels = np.asarray(values)
    if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < 0) | (labels >= CLASS_COUNT))):
        raise ValueError("Validation labels must be a vector of integer class IDs in [0, 2]")
    return labels


def _class_counts(confusion):
    for index in range(CLASS_COUNT):
        true_positives = int(confusion[index, index])
        support = sum(map(int, confusion[index]))
        predicted = sum(map(int, confusion[:, index]))
        yield true_positives, support, predicted


def _f1(true_positives, support, predicted):
    return Fraction(2 * true_positives, (support + predicted) or 1)


def _macro_f1(confusion):
    return sum(_f1(*counts) for counts in _class_counts(confusion)) / CLASS_COUNT


def evaluate_validation(model, dataset, expected_labels):
    """Score each batch once and compute metrics from the full confusion matrix.

    Rows are true classes and columns are predicted classes in frozen ID order.
    ``expected_labels`` contains the validation labels in manifest order.
    """
    if np.asarray(expected_labels).size == 0:
        raise ValueError("Expected validation labels are empty")
    expected = _labels(expected_labels)
    confusion = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    loss_total = 0.0
    count = 0
    epsilon = tf.keras.backend.epsilon()
    for inputs, batch_labels in dataset:
        labels = _labels(batch_labels)
        end = count + len(labels)
        if len(inputs) != len(labels) or end > len(expected):
            raise ValueError("Validation sample count does not match expected labels")
        if not np.array_equal(labels, expected[count:end]):
            raise ValueError(f"Validation label order differs from the manifest at batch offset {count}")
        scores = checked_scores(model, inputs)
        np.add.at(confusion, (labels, scores.argmax(axis=1)), 1)
        true_scores = scores[np.arange(len(labels)), labels].astype(np.float64)
        loss_total -= float(np.log(np.clip(true_scores, epsilon, 1 - epsilon)).sum())
        count = end
    if count != len(expected):
        raise ValueError(f"Validation sample count is {count}, expected {len(expected)}")

    per_class = {}
    for name, (true_positives, support, predicted) in zip(CLASS_NAMES, _class_counts(confusion), strict=True):
        per_class[name] = {
            "precision": true_positives / predicted if predicted else 0.0,
            "recall": true_positives / support if support else 0.0,
            "f1": float(_f1(true_positives, support, predicted)),
            "support": support,
        }
    return {
        "count": count,
        "loss": loss_total / count,
        "accuracy": int(np.trace(confusion)) / count,
        "macro_precision": sum(metrics["precision"] for metrics in per_class.values()) / CLASS_COUNT,
        "macro_recall": sum(metrics["recall"] for metrics in per_class.values()) / CLASS_COUNT,
        "macro_f1": float(_macro_f1(confusion)),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def best_epoch(records):
    """Return the record with highest exact macro F1, preferring the earliest tie."""
    def selection_key(record):
        confusion = np.asarray(record["validation"]["confusion_matrix"])
        if (confusion.shape != (CLASS_COUNT, CLASS_COUNT)
                or not np.issubdtype(confusion.dtype, np.integer) or np.any(confusion < 0)):
            raise ValueError("Checkpoint confusion matrix must contain 3 × 3 nonnegative integer counts")
        return _macro_f1(confusion), -record["epoch"]

    return max(records, key=selection_key)
