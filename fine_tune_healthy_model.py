"""
Fine-tune a pretrained Keras model on a target dataset.
"""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import Counter

from utils import (
    CustomAUROC,
    CustomAUPRC,
    CustomTP,
    CustomF1Score,
    create_directory,
    setup_logger,
    evaluate_model,
)

LDL_LENGTH = 10  # first 10 "time-steps" are LDL branch; remaining are HDL branch
FINAL_BLOCK_TRAINABLE_LAYERS = {"fcn": 10, "resnet": 50}


@dataclass(frozen=True)
class FineTuneConfig:
    data_dir: Path
    output_dir: Path
    log_path: Path | None

    pre_trained_model_path: Path
    model_arch: str  # "resnet" | "fcn"
    method: str      # "output_head" | "final_block"

    batch_size: int
    epochs: int
    optimizer: str
    learning_rate: float
    momentum: float
    seed: int


# -----------------------------
# IO + data shaping
# -----------------------------

def _load_npy(data_dir: Path, filename: str) -> np.ndarray:
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.load(path)


def _split_ldl_hdl(x: np.ndarray, ldl_len: int = LDL_LENGTH) -> Dict[str, np.ndarray]:
    """
    Convert a single tensor (N, T, F) into a two-input dict:
      - ts1: LDL part (N, ldl_len, F)
      - ts2: HDL part (N, T-ldl_len, F)
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x to have shape (N, T, F). Got ndim={x.ndim} shape={x.shape}")
    if x.shape[1] < ldl_len + 1:
        raise ValueError(f"Expected time dimension T>={ldl_len+1}. Got T={x.shape[1]}")

    return {
        "ts1": x[:, :ldl_len, :],
        "ts2": x[:, ldl_len:, :],
    }


def load_dataset(
        data_dir: Path,
        logger: logging.Logger,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """
    Load numpy arrays from disk and return dict inputs ready for a two-input Keras model.

    Required files in data_dir:
      x_train.npy, y_train.npy, x_val.npy, y_val.npy
    """
    x_train = _load_npy(data_dir, "x_train.npy")
    y_train = _load_npy(data_dir, "y_train.npy")
    x_val = _load_npy(data_dir, "x_val.npy")
    y_val = _load_npy(data_dir, "y_val.npy")

    logger.info("Training number of samples: %d", x_train.shape[0])
    logger.info("Validation number of samples: %d", x_val.shape[0])

    try:
        train_counts = Counter(np.argmax(y_train, axis=1))
        val_counts = Counter(np.argmax(y_val, axis=1))
        logger.info("Training label distribution: %s", train_counts)
        logger.info("Validation label distribution: %s", val_counts)
    except Exception:  # label format might not be one-hot
        logger.warning("Could not compute label distribution (labels may not be one-hot).", exc_info=True)

    return _split_ldl_hdl(x_train), y_train, _split_ldl_hdl(x_val), y_val


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


# -----------------------------
# Model utilities
# -----------------------------

def custom_objects() -> Dict[str, object]:
    """
    Objects needed for keras.models.load_model when custom metrics are used.
    """
    return {
        "CustomAUROC": CustomAUROC,
        "CustomAUPRC": CustomAUPRC,
        "CustomTP": CustomTP,
        "CustomF1Score": CustomF1Score,
    }


def freeze_for_transfer(
        model: keras.Model,
        *,
        method: str,
        model_arch: str,
        logger: logging.Logger,
) -> keras.Model:
    """
    Apply transfer-learning strategy:
    - output_head: freeze all layers, replace final classifier head
    - final_block: freeze all but last N layers (N depends on architecture)
    """
    if method not in {"output_head", "final_block"}:
        raise ValueError(f"Unknown method: {method}")

    if method == "output_head":
        for layer in model.layers:
            layer.trainable = False

        # Keep original features up to the penultimate layer
        features = model.layers[-2].output
        num_classes = model.output_shape[-1]
        new_output = keras.layers.Dense(num_classes, activation="softmax", name="new_output")(features)
        model = keras.models.Model(inputs=model.inputs, outputs=new_output)

    elif method == "final_block":
        n_trainable = FINAL_BLOCK_TRAINABLE_LAYERS.get(model_arch)
        if n_trainable is None:
            raise ValueError(f"Unsupported model_arch for final_block: {model_arch}")

        for layer in model.layers[:-n_trainable]:
            layer.trainable = False
        for layer in model.layers[-n_trainable:]:
            layer.trainable = True

    trainable_layers = [layer.name for layer in model.layers if layer.trainable]
    logger.info("Trainable layers (%d): %s", len(trainable_layers), trainable_layers)

    return model


def build_optimizer(config: FineTuneConfig) -> keras.optimizers.Optimizer:
    if config.optimizer == "adam":
        return keras.optimizers.Adam(learning_rate=config.learning_rate)
    if config.optimizer == "sgd":
        return keras.optimizers.SGD(learning_rate=config.learning_rate, momentum=config.momentum)
    raise ValueError(f"Unknown optimizer: {config.optimizer}")


def compile_model(model: keras.Model, optimizer: keras.optimizers.Optimizer) -> None:
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision", class_id=1),
            keras.metrics.Recall(name="recall", class_id=1),
            CustomAUROC(),
            CustomAUPRC(),
            CustomTP(),
            CustomF1Score(),
        ],
    )


def callbacks_for_training(output_dir: Path) -> Tuple[keras.callbacks.Callback, ...]:
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    )

    checkpoint_path = output_dir / "best_model.keras"
    best_model_checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )

    return reduce_lr, best_model_checkpoint


# -----------------------------
# Training / evaluation
# -----------------------------

def fine_tune(config: FineTuneConfig, logger: logging.Logger) -> Dict[str, float]:
    model = keras.models.load_model(str(config.pre_trained_model_path), custom_objects=custom_objects())

    x_train, y_train, x_val, y_val = load_dataset(config.data_dir, logger)

    model = freeze_for_transfer(
        model,
        method=config.method,
        model_arch=config.model_arch,
        logger=logger,
    )

    optimizer = build_optimizer(config)
    compile_model(model, optimizer)

    cb = callbacks_for_training(config.output_dir)

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=config.batch_size,
        epochs=config.epochs,
        callbacks=list(cb),
    )

    best_model_path = config.output_dir / "best_model.keras"
    best_model = keras.models.load_model(str(best_model_path), custom_objects=custom_objects())

    train_metrics = evaluate_model(best_model, x_train, y_train)
    val_metrics = evaluate_model(best_model, x_val, y_val)

    # Drop confusion matrix from logs
    run_result: Dict[str, float] = {
        **{f"train_{k}": float(v) for k, v in train_metrics.items() if k != "conf_matrix"},
        **{f"validation_{k}": float(v) for k, v in val_metrics.items() if k != "conf_matrix"},
    }

    logger.info("Run results: %s", run_result)
    return run_result


# -----------------------------
# CLI
# -----------------------------

def parse_args(argv: list[str] | None = None) -> FineTuneConfig:
    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained model on a target dataset using transfer learning."
    )

    parser.add_argument("--data_dir", type=Path, required=True, help="Directory containing the dataset")
    parser.add_argument("--log_path", type=Path, default=None, help="Path to save logs to (defaults to output_dir)")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to save outputs")

    parser.add_argument(
        "--model",
        dest="model_arch",
        type=str,
        default="resnet",
        choices=["resnet", "fcn"],
        help="Model architecture (used to select final-block size)",
    )
    parser.add_argument(
        "--pre_trained_model_path",
        type=Path,
        required=True,
        help="Path to the pretrained model (.keras file)",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["output_head", "final_block"],
        required=True,
        help="Transfer learning method",
    )

    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"], help="Optimizer")
    parser.add_argument("--learning_rate", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum (SGD only)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args(argv)

    return FineTuneConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        log_path=args.log_path,
        pre_trained_model_path=args.pre_trained_model_path,
        model_arch=args.model_arch,
        method=args.method,
        batch_size=args.batch_size,
        epochs=args.epochs,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)

    create_directory(str(config.output_dir))
    logger = setup_logger(
        str(config.log_path) if config.log_path is not None else str(config.output_dir),
        name="train",
    )

    logger.info("Starting fine-tuning")
    logger.info("Config: %s", config)

    set_seed(config.seed)

    try:
        fine_tune(config, logger)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Configuration/data error: %s", e, exc_info=True)
        return 2
    except Exception:
        logger.exception("Training failed")
        return 1

    create_directory(str(config.output_dir / "DONE"))
    logger.info("Training finished successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
