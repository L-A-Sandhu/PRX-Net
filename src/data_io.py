#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import PROCESS_DATA_DIR, TARGET_COL, SPLITS


@dataclass
class DatasetBundle:
    name: str
    path: Path
    metadata: dict
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray

    @property
    def input_columns(self) -> List[str]:
        return list(self.metadata["input_columns"])

    @property
    def column_map(self) -> Dict[str, int]:
        return dict(self.metadata["column_map"])

    @property
    def target_index(self) -> int:
        return int(self.column_map[TARGET_COL])

    @property
    def target_mean(self) -> float:
        return float(self.metadata["normalization"]["target_mean"])

    @property
    def target_std(self) -> float:
        return float(self.metadata["normalization"]["target_std_used"])

    @property
    def train_mean_raw_target(self) -> float:
        return self.target_mean


def _load_npy(dataset_dir: Path, name: str) -> np.ndarray:
    path = dataset_dir / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing array: {path}")
    arr = np.load(path)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values found in: {path}")
    return arr.astype(np.float32)


def load_dataset(dataset_dir: Path) -> DatasetBundle:
    meta_path = dataset_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    bundle = DatasetBundle(
        name=dataset_dir.name,
        path=dataset_dir,
        metadata=metadata,
        X_train=_load_npy(dataset_dir, "X_train"),
        Y_train=_load_npy(dataset_dir, "Y_train"),
        X_val=_load_npy(dataset_dir, "X_val"),
        Y_val=_load_npy(dataset_dir, "Y_val"),
        X_test=_load_npy(dataset_dir, "X_test"),
        Y_test=_load_npy(dataset_dir, "Y_test"),
    )

    validate_dataset(bundle)
    return bundle


def load_all_datasets(process_dir: Path = PROCESS_DATA_DIR) -> List[DatasetBundle]:
    if not process_dir.exists():
        raise FileNotFoundError(f"Missing Process_data directory: {process_dir}")

    datasets = []
    for d in sorted(process_dir.iterdir()):
        if d.is_dir() and (d / "metadata.json").exists():
            datasets.append(load_dataset(d))

    if not datasets:
        raise RuntimeError(f"No datasets found inside {process_dir}")

    return datasets


def validate_dataset(ds: DatasetBundle) -> None:
    arrays = {
        "X_train": ds.X_train,
        "Y_train": ds.Y_train,
        "X_val": ds.X_val,
        "Y_val": ds.Y_val,
        "X_test": ds.X_test,
        "Y_test": ds.Y_test,
    }

    for name, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"{ds.name}/{name} contains NaN or Inf")

    n_features = len(ds.input_columns)
    for split in SPLITS:
        X = getattr(ds, f"X_{split}")
        Y = getattr(ds, f"Y_{split}")

        if X.ndim != 3:
            raise ValueError(f"{ds.name}/X_{split} must be 3D, got {X.shape}")
        if Y.ndim != 3:
            raise ValueError(f"{ds.name}/Y_{split} must be 3D, got {Y.shape}")

        if X.shape[2] != n_features:
            raise ValueError(
                f"{ds.name}/X_{split} feature mismatch. "
                f"X has {X.shape[2]}, metadata has {n_features}"
            )

        if Y.shape[2] != 1:
            raise ValueError(f"{ds.name}/Y_{split} must have last dimension 1, got {Y.shape}")

        y_den = denormalize_target(ds, Y)
        if np.any(~np.isfinite(y_den)) or np.any(y_den <= 0):
            raise ValueError(f"{ds.name}/Y_{split} has non-positive denormalized demand")

        x_demand_den = denormalize_target(ds, X[:, :, ds.target_index])
        if np.any(~np.isfinite(x_demand_den)) or np.any(x_demand_den <= 0):
            raise ValueError(f"{ds.name}/X_{split} has non-positive denormalized past demand")


def denormalize_target(ds: DatasetBundle, y_norm: np.ndarray) -> np.ndarray:
    return y_norm.astype(np.float64) * ds.target_std + ds.target_mean


def get_split(ds: DatasetBundle, split: str) -> Tuple[np.ndarray, np.ndarray]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return getattr(ds, f"X_{split}"), getattr(ds, f"Y_{split}")


def flatten_y(Y: np.ndarray) -> np.ndarray:
    """
    Convert Y from [N, H, 1] to [N, H].
    """
    if Y.ndim != 3 or Y.shape[-1] != 1:
        raise ValueError(f"Expected Y shape [N, H, 1], got {Y.shape}")
    return Y[:, :, 0].astype(np.float32)


def make_global_split(
    datasets: List[DatasetBundle],
    split: str,
    feature_fn,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Concatenate all datasets for global hyperparameter search.

    Returns:
        X_feat: [N_total, D]
        Y:      [N_total, H]
        group:  integer dataset index for each sample
    """
    xs, ys, groups = [], [], []

    for i, ds in enumerate(datasets):
        X, Y = get_split(ds, split)
        Xf = feature_fn(ds, X)
        Yf = flatten_y(Y)

        xs.append(Xf)
        ys.append(Yf)
        groups.append(np.full((Xf.shape[0],), i, dtype=np.int32))

    return (
        np.concatenate(xs, axis=0).astype(np.float32),
        np.concatenate(ys, axis=0).astype(np.float32),
        np.concatenate(groups, axis=0),
    )


def save_inventory(datasets: List[DatasetBundle], out_csv: Path) -> pd.DataFrame:
    rows = []

    for ds in datasets:
        row = {
            "dataset": ds.name,
            "n_features": len(ds.input_columns),
            "target_col": TARGET_COL,
            "target_idx": ds.target_index,
            "target_mean": ds.target_mean,
            "target_std": ds.target_std,
            "X_train": list(ds.X_train.shape),
            "Y_train": list(ds.Y_train.shape),
            "X_val": list(ds.X_val.shape),
            "Y_val": list(ds.Y_val.shape),
            "X_test": list(ds.X_test.shape),
            "Y_test": list(ds.Y_test.shape),
            "input_columns": "|".join(ds.input_columns),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
