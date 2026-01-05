"""
Generate multivariate time-series arrays (X/Y) from split CSV files.

Expected input files inside --data_dir:
- train.csv
- val.csv
- test.csv

Assumptions (configurable):
- First `label_col` columns are features
- Label is in column index `label_col` (0-based, after reading with pandas)
- Features are reshaped into (N, n_steps, n_features)
- Labels are converted to one-hot with `n_classes`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GenConfig:
    data_dir: Path
    n_steps: int
    n_features: int
    label_col: int
    n_classes: int
    index_col: int | None


def parse_args() -> GenConfig:
    p = argparse.ArgumentParser(description="Generate multivariate time-series .npy files from CSV splits")
    p.add_argument("--data_dir", type=Path, required=True, help="Directory containing train.csv/val.csv/test.csv")
    p.add_argument("--n_steps", type=int, default=14, help="Number of time steps")
    p.add_argument("--n_features", type=int, default=7, help="Features per time step")
    p.add_argument("--label_col", type=int, default=98, help="0-based column index of the label (after reading CSV)")
    p.add_argument("--n_classes", type=int, default=2, help="Number of classes for one-hot encoding")
    p.add_argument("--index_col", type=int, default=0, help="CSV index_col passed to pandas; use -1 for None")
    a = p.parse_args()

    index_col = None if a.index_col == -1 else a.index_col
    return GenConfig(
        data_dir=a.data_dir,
        n_steps=a.n_steps,
        n_features=a.n_features,
        label_col=a.label_col,
        n_classes=a.n_classes,
        index_col=index_col,
    )


def _read_split_csv(path: Path, *, index_col: int | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    return pd.read_csv(path, index_col=index_col)


def _to_timeseries_features(df: pd.DataFrame, cfg: GenConfig) -> np.ndarray:
    X = df.iloc[:, : cfg.label_col].to_numpy()
    expected = cfg.n_steps * cfg.n_features
    if X.shape[1] != expected:
        raise ValueError(f"Expected {expected} feature columns, got {X.shape[1]} (n_steps*n_features).")
    return X.reshape(-1, cfg.n_steps, cfg.n_features)


def _to_onehot_labels(df: pd.DataFrame, cfg: GenConfig) -> np.ndarray:
    y = df.iloc[:, cfg.label_col].to_numpy()
    y = y.astype(int)
    if y.min() < 0 or y.max() >= cfg.n_classes:
        raise ValueError(f"Labels must be in [0, {cfg.n_classes - 1}], got range [{y.min()}, {y.max()}].")
    return np.eye(cfg.n_classes, dtype=np.float32)[y]


def process_split(split_name: str, cfg: GenConfig) -> tuple[np.ndarray, np.ndarray]:
    df = _read_split_csv(cfg.data_dir / f"{split_name}.csv", index_col=cfg.index_col)
    X = _to_timeseries_features(df, cfg)
    y = _to_onehot_labels(df, cfg)
    return X, y


def save_arrays(cfg: GenConfig, *, split: str, X: np.ndarray, y: np.ndarray) -> None:
    np.save(cfg.data_dir / f"x_{split}.npy", X)
    np.save(cfg.data_dir / f"y_{split}.npy", y)


def main() -> None:
    cfg = parse_args()

    for split in ("train", "val", "test"):
        X, y = process_split(split, cfg)
        save_arrays(cfg, split=split, X=X, y=y)

    print(f"Saved x_*.npy and y_*.npy to {cfg.data_dir}")


if __name__ == "__main__":
    main()
