import logging
import os
import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, \
    average_precision_score, confusion_matrix


def create_directory(directory_path):
    if os.path.exists(directory_path):
        return None
    else:
        try:
            os.makedirs(directory_path)
        except:
            return None
        return directory_path


def setup_logger(save_dir, level=logging.INFO):
    os.makedirs(save_dir, exist_ok=True)
    root = logging.getLogger()  # root logger
    root.setLevel(level)

    # avoid duplicate handlers when re-running
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s:%(lineno)d — %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    fh = logging.FileHandler(os.path.join(save_dir, "train.log"), mode='w')
    fh.setFormatter(fmt)
    root.addHandler(fh)


@keras.saving.register_keras_serializable()
class CustomAUROC(keras.metrics.Metric):
    def __init__(self, name='auroc', **kwargs):
        super(CustomAUROC, self).__init__(name=name, **kwargs)
        self.auc = keras.metrics.AUC(curve="ROC")  # AUC metric instantiated once

    def update_state(self, y_true, y_pred, sample_weight=None):
        pos_probs = y_pred[:, 1]
        true_labels = y_true[:, 1]

        # Update the state of the internal AUC metric
        self.auc.update_state(true_labels, pos_probs, sample_weight)

    def result(self):
        return self.auc.result()

    def reset_states(self):
        # Reset the state of the internal AUC metric
        self.auc.reset_states()


@keras.saving.register_keras_serializable()
class CustomAUPRC(keras.metrics.Metric):
    def __init__(self, name='auprc', **kwargs):
        super(CustomAUPRC, self).__init__(name=name, **kwargs)
        self.auc = keras.metrics.AUC(curve="PR")  # AUC metric instantiated once

    def update_state(self, y_true, y_pred, sample_weight=None):
        pos_probs = y_pred[:, 1]
        true_labels = y_true[:, 1]

        # Update the state of the internal AUC metric
        self.auc.update_state(true_labels, pos_probs, sample_weight)

    def result(self):
        return self.auc.result()

    def reset_states(self):
        # Reset the state of the internal AUC metric
        self.auc.reset_states()


@keras.saving.register_keras_serializable()
class CustomTP(keras.metrics.Metric):
    def __init__(self, name='tp', **kwargs):
        super(CustomTP, self).__init__(name=name, **kwargs)
        self.tp = keras.metrics.TruePositives()

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Extract probabilities for the positive class (class 1)
        predicted_labels = tf.reshape(tf.argmax(y_pred, axis=-1), (-1, 1))
        # Extract the actual labels for the positive class
        true_labels = tf.reshape(tf.argmax(y_true, axis=-1), (-1, 1))

        # Update the state of the internal AUC metric
        self.tp.update_state(true_labels, predicted_labels)

    def result(self):
        return self.tp.result()

    def reset_states(self):
        # Reset the state of the internal AUC metric
        self.tp.reset_states()


@keras.saving.register_keras_serializable()
class CustomF1Score(keras.metrics.Metric):
    def __init__(self, name='f1_score', **kwargs):
        super(CustomF1Score, self).__init__(name=name, **kwargs)
        self.f1 = keras.metrics.F1Score()  # AUC metric instantiated once

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Extract probabilities for the positive class (class 1)
        pos_probs = tf.reshape(tf.argmax(y_pred, axis=-1), (-1, 1))
        # Extract the actual labels for the positive class
        true_labels = tf.reshape(tf.argmax(y_true, axis=-1), (-1, 1))
        # Update the state of the internal AUC metric
        self.f1.update_state(true_labels, pos_probs, sample_weight)

    def result(self):
        return self.f1.result()

    def reset_states(self):
        # Reset the state of the internal AUC metric
        self.f1.reset_states()


def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    y_pred_label = np.argmax(y_pred, axis=1)
    y = np.argmax(y, axis=1)
    y_pred = y_pred[:, 1]  # Assuming binary classification, get probabilities for the positive class

    return {
        "accuracy": accuracy_score(y, y_pred_label),
        "precision": precision_score(y, y_pred_label, zero_division=0),
        "recall": recall_score(y, y_pred_label, zero_division=0),
        "f1": f1_score(y, y_pred_label, zero_division=0),
        "auroc": roc_auc_score(y, y_pred),
        "auprc": average_precision_score(y, y_pred),
        "conf_matrix": confusion_matrix(y, y_pred_label)
    }
