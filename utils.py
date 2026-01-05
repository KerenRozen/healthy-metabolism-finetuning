"""
Shared utilities for training/evaluation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if missing, returning it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# Backward-compatible alias used across your codebase
def create_directory(directory_path: str | Path) -> Optional[str]:
    """
    Create a directory if it doesn't exist.

    Returns the directory path as a string if it was created,
    otherwise returns None (keeps the old behavior).
    """
    p = Path(directory_path)
    if p.exists():
        return None
    try:
        p.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return None
    return str(p)


def setup_logger(save_dir: str | Path, level: int = logging.INFO, name: str = "train") -> logging.Logger:
    """
    Configure a file+console logger.

    Note: Uses a dedicated logger name to avoid mutating the root logger.
    """
    save_dir = ensure_dir(save_dir)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Avoid duplicate handlers (e.g., notebook re-runs)
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s:%(lineno)d — %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(save_dir / "train.log", mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def _positive_class(y: tf.Tensor) -> tf.Tensor:
    """Return the positive class column assuming binary one-hot / probs shape (N, 2)."""
    return y[..., 1]


@keras.saving.register_keras_serializable()
class CustomAUROC(keras.metrics.Metric):
    """Binary AUROC assuming one-hot y_true and probability y_pred with shape (N, 2)."""

    def __init__(self, name: str = "auroc", **kwargs: Any):
        super().__init__(name=name, **kwargs)
        self._auc = keras.metrics.AUC(curve="ROC")

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight: tf.Tensor | None = None):
        self._auc.update_state(_positive_class(y_true), _positive_class(y_pred), sample_weight)

    def result(self):
        return self._auc.result()

    def reset_states(self):
        self._auc.reset_states()

    def get_config(self):
        return {**super().get_config()}


@keras.saving.register_keras_serializable()
class CustomAUPRC(keras.metrics.Metric):
    """Binary AUPRC (Average Precision) assuming shape (N, 2)."""

    def __init__(self, name: str = "auprc", **kwargs: Any):
        super().__init__(name=name, **kwargs)
        self._auc = keras.metrics.AUC(curve="PR")

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight: tf.Tensor | None = None):
        self._auc.update_state(_positive_class(y_true), _positive_class(y_pred), sample_weight)

    def result(self):
        return self._auc.result()

    def reset_states(self):
        self._auc.reset_states()

    def get_config(self):
        return {**super().get_config()}


@keras.saving.register_keras_serializable()
class CustomTP(keras.metrics.Metric):
    """True positives for binary one-hot labels, using argmax on predictions."""

    def __init__(self, name: str = "tp", **kwargs: Any):
        super().__init__(name=name, **kwargs)
        self._tp = keras.metrics.TruePositives()

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight: tf.Tensor | None = None):
        pred_labels = tf.reshape(tf.argmax(y_pred, axis=-1), (-1, 1))
        true_labels = tf.reshape(tf.argmax(y_true, axis=-1), (-1, 1))
        self._tp.update_state(true_labels, pred_labels, sample_weight)

    def result(self):
        return self._tp.result()

    def reset_states(self):
        self._tp.reset_states()

    def get_config(self):
        return {**super().get_config()}


@keras.saving.register_keras_serializable()
class CustomF1Score(keras.metrics.Metric):
    """F1 score for binary classification, using argmax labels."""

    def __init__(self, name: str = "f1_score", **kwargs: Any):
        super().__init__(name=name, **kwargs)
        self._f1 = keras.metrics.F1Score()

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight: tf.Tensor | None = None):
        pred_labels = tf.reshape(tf.argmax(y_pred, axis=-1), (-1, 1))
        true_labels = tf.reshape(tf.argmax(y_true, axis=-1), (-1, 1))
        self._f1.update_state(true_labels, pred_labels, sample_weight)

    def result(self):
        return self._f1.result()

    def reset_states(self):
        self._f1.reset_states()

    def get_config(self):
        return {**super().get_config()}


def evaluate_model(model, X: np.ndarray, y_onehot: np.ndarray, *, verbose: int = 0) -> Dict[str, Any]:
    """
    Evaluate a binary classifier.

    Assumptions:
    - y_onehot is shape (N, 2)
    - model.predict returns probabilities of shape (N, 2) or (N,)
    """
    y_prob = model.predict(X, verbose=verbose)
    y_true = np.argmax(y_onehot, axis=1)

    if y_prob.ndim == 2 and y_prob.shape[1] == 2:
        y_score = y_prob[:, 1]
        y_pred_label = np.argmax(y_prob, axis=1)
    else:
        y_score = y_prob.reshape(-1)
        y_pred_label = (y_score >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred_label),
        "precision": precision_score(y_true, y_pred_label, zero_division=0),
        "recall": recall_score(y_true, y_pred_label, zero_division=0),
        "f1": f1_score(y_true, y_pred_label, zero_division=0),
        "auroc": roc_auc_score(y_true, y_score),
        "auprc": average_precision_score(y_true, y_score),
        "conf_matrix": confusion_matrix(y_true, y_pred_label),
    }
