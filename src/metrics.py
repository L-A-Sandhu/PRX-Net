#!/usr/bin/env python3
from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def nrmse_mean(y_true: np.ndarray, y_pred: np.ndarray, train_mean: float) -> float:
    return float(100.0 * rmse(y_true, y_pred) / train_mean)


def nmae_mean(y_true: np.ndarray, y_pred: np.ndarray, train_mean: float) -> float:
    return float(100.0 * mae(y_true, y_pred) / train_mean)


def horizon_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_mean: float) -> dict:
    """
    Args:
        y_true: [N, H]
        y_pred: [N, H]
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: true={y_true.shape}, pred={y_pred.shape}")

    out = {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "NRMSE_percent": nrmse_mean(y_true, y_pred, train_mean),
        "NMAE_percent": nmae_mean(y_true, y_pred, train_mean),
    }

    for h in range(y_true.shape[1]):
        out[f"H{h + 1}_RMSE"] = rmse(y_true[:, h], y_pred[:, h])
        out[f"H{h + 1}_MAE"] = mae(y_true[:, h], y_pred[:, h])
        out[f"H{h + 1}_R2"] = r2_score(y_true[:, h], y_pred[:, h])

    return out
