#!/usr/bin/env python3
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import optuna

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import RANDOM_SEED
from data_io import load_all_datasets, flatten_y, denormalize_target
from metrics import horizon_metrics, rmse
from prr_edrvfl_core import PRREDRVFL
from hedge_error_gate import HedgePreviousErrorGate


ROOT_RESULTS = Path("./Results/PRR_LSTM_Hedge_FullTPE")
HYP_DIR = ROOT_RESULTS / "Hyperparameters"
FINAL_DIR = ROOT_RESULTS / "Final"
EPS = 1e-8

CALENDAR_COLS = {"Year", "Month", "Day", "Hour", "Minute"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["search", "final", "all", "check"], default="all")
    p.add_argument("--n_trials", type=int, default=20)
    p.add_argument("--max_epochs_search", type=int, default=30)
    p.add_argument("--patience_search", type=int, default=6)
    p.add_argument("--max_epochs_final", type=int, default=60)
    p.add_argument("--patience_final", type=int, default=10)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--study_name", default="Full_PRR_edRVFL_LSTM_Hedge_TPE")
    p.add_argument("--best_json", default="")
    return p.parse_args()


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_std(x: np.ndarray, axis=None, keepdims=False):
    s = np.std(x, axis=axis, keepdims=keepdims)
    return np.where(s < EPS, 1.0, s)


def linear_slope(X: np.ndarray) -> np.ndarray:
    n, t, f = X.shape
    tau = np.arange(t, dtype=np.float32)
    tau = (tau - tau.mean()) / (tau.std() + EPS)
    num = np.sum(X * tau[None, :, None], axis=1)
    den = np.sum(tau ** 2) + EPS
    return (num / den).astype(np.float32)


def fft_dynamic(X: np.ndarray, dynamic_indices: List[int], top_k: int) -> np.ndarray:
    if top_k <= 0 or len(dynamic_indices) == 0:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    feats = []
    for idx in dynamic_indices:
        z = X[:, :, idx]
        spec = np.fft.rfft(z, axis=1)
        mag = np.abs(spec).astype(np.float32)
        mag = mag[:, 1:top_k + 1]
        if mag.shape[1] < top_k:
            pad = np.zeros((mag.shape[0], top_k - mag.shape[1]), dtype=np.float32)
            mag = np.concatenate([mag, pad], axis=1)
        feats.append(mag)

    return np.concatenate(feats, axis=1).astype(np.float32)


def calendar_cyclic(ds, X: np.ndarray, use_cyclic: bool) -> np.ndarray:
    if not use_cyclic:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    out = []
    col_map = ds.column_map

    if "Hour" in col_map:
        hour_norm = X[:, -1, col_map["Hour"]]
        mean = ds.metadata["normalization"]["mean"]["Hour"]
        std = ds.metadata["normalization"]["std_used"]["Hour"]
        hour = np.mod(hour_norm * std + mean, 24.0)
        out.append(np.sin(2 * np.pi * hour / 24.0)[:, None])
        out.append(np.cos(2 * np.pi * hour / 24.0)[:, None])

    if "Month" in col_map:
        month_norm = X[:, -1, col_map["Month"]]
        mean = ds.metadata["normalization"]["mean"]["Month"]
        std = ds.metadata["normalization"]["std_used"]["Month"]
        month = np.mod(month_norm * std + mean - 1.0, 12.0) + 1.0
        out.append(np.sin(2 * np.pi * month / 12.0)[:, None])
        out.append(np.cos(2 * np.pi * month / 12.0)[:, None])

    if not out:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    return np.concatenate(out, axis=1).astype(np.float32)


def make_tuned_features(ds, X: np.ndarray, feature_params: dict) -> np.ndarray:
    """
    Input:
        X: [N, 96, 11], already normalized.

    Tuned feature construction for PRR-edRVFL base.
    LSTM residual receives the direct raw sequence X, not this vector.
    """
    input_cols = ds.input_columns
    dynamic_indices = [i for i, c in enumerate(input_cols) if c not in CALENDAR_COLS]

    blocks = []

    # Flattened history is kept because it preserves the autoregressive sequence.
    if feature_params["use_flat"]:
        blocks.append(X.reshape(X.shape[0], -1).astype(np.float32))

    if feature_params["use_mean"]:
        blocks.append(X.mean(axis=1).astype(np.float32))

    if feature_params["use_std"]:
        blocks.append(X.std(axis=1).astype(np.float32))

    if feature_params["use_minmax"]:
        blocks.append(X.min(axis=1).astype(np.float32))
        blocks.append(X.max(axis=1).astype(np.float32))

    if feature_params["use_last"]:
        blocks.append(X[:, -1, :].astype(np.float32))

    if feature_params["use_slope"]:
        blocks.append(linear_slope(X))

    fft = fft_dynamic(X, dynamic_indices, int(feature_params["fft_top_k"]))
    if fft.shape[1] > 0:
        blocks.append(fft)

    cyc = calendar_cyclic(ds, X, bool(feature_params["use_cyclic"]))
    if cyc.shape[1] > 0:
        blocks.append(cyc)

    if not blocks:
        raise RuntimeError("No feature block was selected.")

    Phi = np.concatenate(blocks, axis=1).astype(np.float32)

    if not np.isfinite(Phi).all():
        raise ValueError("Feature matrix contains NaN or Inf.")

    return Phi


def fit_standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd = np.where(sd < EPS, 1.0, sd).astype(np.float32)
    return mu, sd


def apply_standardizer(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)


def activation_layer(name: str):
    if name == "identity":
        return nn.Identity()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(name)


class LSTMResidualLearner(nn.Module):
    """
    Direct-X residual learner.

    Input:
        X_seq: [N, 96, 11]

    Output:
        residual_hat: [N, 6]

    It predicts signed residual through two heads:
        direction in [-1, 1]
        magnitude >= 0
    """
    def __init__(
        self,
        input_dim: int,
        horizon: int,
        hidden_units: List[int],
        activations: List[str],
        dropout: float,
    ):
        super().__init__()

        self.hidden_units = [int(u) for u in hidden_units]
        self.activations = list(activations)
        self.dropout = float(dropout)

        self.lstm_layers = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()

        in_dim = int(input_dim)
        for u, act in zip(self.hidden_units, self.activations):
            self.lstm_layers.append(nn.LSTM(input_size=in_dim, hidden_size=u, num_layers=1, batch_first=True))
            self.acts.append(activation_layer(act))
            self.drops.append(nn.Dropout(self.dropout))
            in_dim = u

        self.direction_head = nn.Linear(self.hidden_units[-1], horizon)
        self.magnitude_head = nn.Linear(self.hidden_units[-1], horizon)

    def forward(self, x):
        z = x
        for lstm, act, drop in zip(self.lstm_layers, self.acts, self.drops):
            z, _ = lstm(z)
            z = act(z)
            z = drop(z)

        last = z[:, -1, :]
        direction = torch.tanh(self.direction_head(last))
        magnitude = torch.nn.functional.softplus(self.magnitude_head(last))
        residual = direction * magnitude
        return residual, direction, magnitude


def residual_loss(pred, direction, magnitude, target, direction_w: float, magnitude_w: float):
    target_dir = torch.sign(target)
    target_mag = torch.abs(target)

    main = torch.mean((pred - target) ** 2)
    dloss = torch.mean((direction - target_dir) ** 2)
    mloss = torch.mean((magnitude - target_mag) ** 2)

    return main + float(direction_w) * dloss + float(magnitude_w) * mloss


def train_lstm_residual(
    X_train,
    R_train,
    X_val,
    R_val,
    params: dict,
    max_epochs: int,
    patience: int,
    seed: int,
    device,
):
    set_all_seeds(seed)

    n_layers = int(params["lstm_layers"])
    units = [int(params[f"lstm_units_l{i+1}"]) for i in range(n_layers)]
    acts = [str(params[f"lstm_activation_l{i+1}"]) for i in range(n_layers)]

    model = LSTMResidualLearner(
        input_dim=X_train.shape[2],
        horizon=R_train.shape[1],
        hidden_units=units,
        activations=acts,
        dropout=float(params["lstm_dropout"]),
    ).to(device)

    batch_size = int(params["batch_size"])

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(R_train, dtype=torch.float32),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    val_x = torch.tensor(X_val, dtype=torch.float32).to(device)
    val_y = torch.tensor(R_val, dtype=torch.float32).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )

    best_state = None
    best_val = float("inf")
    bad = 0
    hist = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            pred, direction, magnitude = model(xb)
            loss = residual_loss(
                pred,
                direction,
                magnitude,
                yb,
                direction_w=float(params["direction_loss_weight"]),
                magnitude_w=float(params["magnitude_loss_weight"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            pred, direction, magnitude = model(val_x)
            vloss = residual_loss(
                pred,
                direction,
                magnitude,
                val_y,
                direction_w=float(params["direction_loss_weight"]),
                magnitude_w=float(params["magnitude_loss_weight"]),
            )
            vloss_f = float(vloss.detach().cpu())

        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": vloss_f})

        if vloss_f < best_val:
            best_val = vloss_f
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, pd.DataFrame(hist)


def predict_lstm(model, X, device, batch_size: int = 256) -> dict:
    model.eval()
    loader = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32)), batch_size=batch_size, shuffle=False)

    preds, dirs, mags = [], [], []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            p, d, m = model(xb)
            preds.append(p.cpu().numpy())
            dirs.append(d.cpu().numpy())
            mags.append(m.cpu().numpy())

    return {
        "residual": np.concatenate(preds, axis=0).astype(np.float32),
        "direction": np.concatenate(dirs, axis=0).astype(np.float32),
        "magnitude": np.concatenate(mags, axis=0).astype(np.float32),
    }


def run_hedge(
    ds,
    Y_norm,
    base_norm,
    residual_norm,
    router_weights,
    params: dict,
    warm_gate=None,
) -> dict:
    Y_den = denormalize_target(ds, Y_norm)
    base_den = denormalize_target(ds, base_norm)

    residual_den = residual_norm * ds.target_std
    residual_den = float(params["residual_candidate_scale"]) * residual_den

    if warm_gate is None:
        gate = HedgePreviousErrorGate(
            n_regimes=router_weights.shape[1],
            horizon=Y_norm.shape[1],
            eta=float(params["hedge_eta"]),
            loss_power=float(params["hedge_loss_power"]),
            error_scale=ds.target_std,
            prior_mix=float(params["hedge_prior_mix"]),
        )
    else:
        gate = warm_gate

    out = gate.run_sequence(
        y_true=Y_den,
        y_base=base_den,
        residual_hat=residual_den,
        router_weights=router_weights,
    )

    out["prediction_den"] = out["prediction"]
    out["prediction_norm"] = ((out["prediction"] - ds.target_mean) / ds.target_std).astype(np.float32)
    out["gate_object"] = gate
    return out


def suggest_all_params(trial: optuna.Trial) -> dict:
    n_prototypes = trial.suggest_int("n_prototypes", 3, 7)
    top_k = trial.suggest_int("top_k", 1, min(3, n_prototypes))
    lstm_layers = trial.suggest_int("lstm_layers", 1, 3)

    params = {
        # Feature construction for PRR-edRVFL base.
        "use_flat": True,
        "use_mean": trial.suggest_categorical("use_mean", [True, False]),
        "use_std": trial.suggest_categorical("use_std", [True, False]),
        "use_minmax": trial.suggest_categorical("use_minmax", [True, False]),
        "use_last": trial.suggest_categorical("use_last", [True, False]),
        "use_slope": trial.suggest_categorical("use_slope", [True, False]),
        "fft_top_k": trial.suggest_categorical("fft_top_k", [0, 4, 8, 12, 16]),
        "use_cyclic": trial.suggest_categorical("use_cyclic", [True, False]),

        # PRR-edRVFL base.
        "n_prototypes": n_prototypes,
        "top_k": top_k,
        "n_layers": trial.suggest_int("n_layers", 3, 12),
        "hidden_dim": trial.suggest_categorical("hidden_dim", [64, 96, 128, 192, 256, 384]),
        "ridge": trial.suggest_float("ridge", 1e-2, 1e2, log=True),
        "activation": trial.suggest_categorical("activation", ["sigmoid", "tanh", "relu", "tribas", "gelu"]),
        "input_scale": trial.suggest_float("input_scale", 0.05, 2.0, log=True),
        "boosting_factor": trial.suggest_float("boosting_factor", 0.05, 3.0, log=True),
        "router_temperature": trial.suggest_float("router_temperature", 0.2, 20.0, log=True),
        "router_max_iter": trial.suggest_categorical("router_max_iter", [40, 60, 80]),
        "global_weight": trial.suggest_float("global_weight", 0.0, 0.7),
        "skip_mode": trial.suggest_categorical("skip_mode", ["sc", "rsc"]),
        "aggregation": "median",

        # LSTM residual.
        "lstm_layers": lstm_layers,
        "lstm_dropout": trial.suggest_categorical("lstm_dropout", [0.0, 0.1, 0.2, 0.3]),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "direction_loss_weight": trial.suggest_categorical("direction_loss_weight", [0.0, 0.01, 0.03, 0.05]),
        "magnitude_loss_weight": trial.suggest_categorical("magnitude_loss_weight", [0.0, 0.01, 0.03, 0.05]),

        # Recoverable online Hedge gate.
        "hedge_eta": trial.suggest_categorical("hedge_eta", [0.5, 1.0, 2.0, 4.0, 8.0]),
        "hedge_loss_power": trial.suggest_categorical("hedge_loss_power", [1.0, 1.5, 2.0]),
        "residual_candidate_scale": trial.suggest_categorical("residual_candidate_scale", [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]),
        "hedge_prior_mix": trial.suggest_categorical("hedge_prior_mix", [0.001, 0.003, 0.005, 0.01, 0.02]),
    }

    for i in range(1, 4):
        if i <= lstm_layers:
            params[f"lstm_units_l{i}"] = trial.suggest_categorical(f"lstm_units_l{i}", [16, 32, 64, 128])
            params[f"lstm_activation_l{i}"] = trial.suggest_categorical(
                f"lstm_activation_l{i}",
                ["identity", "tanh", "relu", "gelu"],
            )
        else:
            params[f"lstm_units_l{i}"] = 0
            params[f"lstm_activation_l{i}"] = "identity"

    return params


def split_param_groups(params: dict) -> Tuple[dict, dict, dict]:
    feature_keys = [
        "use_flat", "use_mean", "use_std", "use_minmax", "use_last", "use_slope",
        "fft_top_k", "use_cyclic",
    ]
    base_keys = [
        "n_prototypes", "top_k", "n_layers", "hidden_dim", "ridge", "activation",
        "input_scale", "boosting_factor", "router_temperature", "router_max_iter",
        "global_weight", "skip_mode", "aggregation",
    ]
    lstm_keys = [
        "lstm_layers", "lstm_dropout", "lr", "weight_decay", "batch_size",
        "direction_loss_weight", "magnitude_loss_weight",
        "hedge_eta", "hedge_loss_power", "residual_candidate_scale", "hedge_prior_mix",
        "lstm_units_l1", "lstm_activation_l1",
        "lstm_units_l2", "lstm_activation_l2",
        "lstm_units_l3", "lstm_activation_l3",
    ]

    feature_params = {k: params[k] for k in feature_keys}
    base_params = {k: params[k] for k in base_keys}
    lstm_params = {k: params[k] for k in lstm_keys}
    return feature_params, base_params, lstm_params


def fit_base_for_dataset(ds, feature_params: dict, base_params: dict, seed: int) -> dict:
    Xtr_seq = ds.X_train.astype(np.float32)
    Xva_seq = ds.X_val.astype(np.float32)
    Xte_seq = ds.X_test.astype(np.float32)

    Ytr = flatten_y(ds.Y_train).astype(np.float32)
    Yva = flatten_y(ds.Y_val).astype(np.float32)
    Yte = flatten_y(ds.Y_test).astype(np.float32)

    Phi_tr_raw = make_tuned_features(ds, Xtr_seq, feature_params)
    Phi_va_raw = make_tuned_features(ds, Xva_seq, feature_params)
    Phi_te_raw = make_tuned_features(ds, Xte_seq, feature_params)

    mu, sd = fit_standardizer(Phi_tr_raw)
    Phi_tr = apply_standardizer(Phi_tr_raw, mu, sd)
    Phi_va = apply_standardizer(Phi_va_raw, mu, sd)
    Phi_te = apply_standardizer(Phi_te_raw, mu, sd)

    model = PRREDRVFL(
        input_dim=Phi_tr.shape[1],
        output_dim=Ytr.shape[1],
        n_prototypes=int(base_params["n_prototypes"]),
        top_k=int(base_params["top_k"]),
        n_layers=int(base_params["n_layers"]),
        hidden_dim=int(base_params["hidden_dim"]),
        ridge=float(base_params["ridge"]),
        activation=base_params["activation"],
        input_scale=float(base_params["input_scale"]),
        boosting_factor=float(base_params["boosting_factor"]),
        router_temperature=float(base_params["router_temperature"]),
        router_max_iter=int(base_params["router_max_iter"]),
        global_weight=float(base_params["global_weight"]),
        skip_mode=base_params["skip_mode"],
        aggregation=base_params["aggregation"],
        seed=seed,
    )

    model.fit(Phi_tr, Ytr)

    tr_comp = model.predict_components(Phi_tr)
    va_comp = model.predict_components(Phi_va)
    te_comp = model.predict_components(Phi_te)

    return {
        "ds": ds,
        "Xtr_seq": Xtr_seq,
        "Xva_seq": Xva_seq,
        "Xte_seq": Xte_seq,
        "Ytr": Ytr,
        "Yva": Yva,
        "Yte": Yte,
        "feature_dim": int(Phi_tr.shape[1]),
        "feature_mean": mu,
        "feature_std": sd,
        "base_model": model,
        "train_comp": tr_comp,
        "val_comp": va_comp,
        "test_comp": te_comp,
        "base_train": tr_comp["prediction"],
        "base_val": va_comp["prediction"],
        "base_test": te_comp["prediction"],
        "residual_train": (Ytr - tr_comp["prediction"]).astype(np.float32),
        "residual_val": (Yva - va_comp["prediction"]).astype(np.float32),
    }


def evaluate_trial_on_dataset(ctx: dict, lstm_params: dict, max_epochs: int, patience: int, seed: int, device) -> Tuple[dict, pd.DataFrame]:
    ds = ctx["ds"]

    lstm_model, history = train_lstm_residual(
        X_train=ctx["Xtr_seq"],
        R_train=ctx["residual_train"],
        X_val=ctx["Xva_seq"],
        R_val=ctx["residual_val"],
        params=lstm_params,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=device,
    )

    pred_pack = predict_lstm(lstm_model, ctx["Xva_seq"], device, batch_size=int(lstm_params["batch_size"]))

    dyn = run_hedge(
        ds=ds,
        Y_norm=ctx["Yva"],
        base_norm=ctx["base_val"],
        residual_norm=pred_pack["residual"],
        router_weights=ctx["val_comp"]["router_weights"],
        params=lstm_params,
    )

    y_true_den = denormalize_target(ds, ctx["Yva"])
    base_den = denormalize_target(ds, ctx["base_val"])
    full_den = dyn["prediction_den"]

    base_m = horizon_metrics(y_true_den, base_den, ds.train_mean_raw_target)
    full_m = horizon_metrics(y_true_den, full_den, ds.train_mean_raw_target)

    row = {
        "dataset": ds.name,
        "feature_dim": ctx["feature_dim"],
        "base_NRMSE_percent": float(base_m["NRMSE_percent"]),
        "full_NRMSE_percent": float(full_m["NRMSE_percent"]),
        "full_RMSE": float(full_m["RMSE"]),
        "base_RMSE": float(base_m["RMSE"]),
        "mean_gamma": float(dyn["gamma_trace"].mean()),
        "last_gamma": float(dyn["gamma_trace"][-1].mean()),
        "epochs_ran": int(len(history)),
    }

    return row, history


def run_search(args, device):
    HYP_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_all_datasets()
    run_dir = HYP_DIR / f"{args.study_name}_trials{args.n_trials}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SEARCH DIR] {run_dir}")
    print(f"[DEVICE] {device}")
    print("[OBJECTIVE] mean validation NRMSE across all locations")
    print("[TUNING] feature blocks + PRR-edRVFL + LSTM residual + recoverable Hedge gate")

    def objective(trial: optuna.Trial):
        t0 = time.time()
        params = suggest_all_params(trial)
        feature_params, base_params, lstm_params = split_param_groups(params)

        site_rows = []
        histories = []

        for i, ds in enumerate(datasets):
            ctx = fit_base_for_dataset(
                ds=ds,
                feature_params=feature_params,
                base_params=base_params,
                seed=args.seed + trial.number * 1000 + i * 101,
            )

            row, hist = evaluate_trial_on_dataset(
                ctx=ctx,
                lstm_params=lstm_params,
                max_epochs=args.max_epochs_search,
                patience=args.patience_search,
                seed=args.seed + trial.number * 2000 + i * 211,
                device=device,
            )

            site_rows.append(row)
            hist["dataset"] = ds.name
            hist["trial"] = trial.number
            histories.append(hist)

        site_df = pd.DataFrame(site_rows)
        mean_obj = float(site_df["full_NRMSE_percent"].mean())
        mean_base = float(site_df["base_NRMSE_percent"].mean())
        elapsed = time.time() - t0

        trial.set_user_attr("mean_full_val_NRMSE_percent", mean_obj)
        trial.set_user_attr("mean_base_val_NRMSE_percent", mean_base)
        trial.set_user_attr("mean_val_gain_vs_base_percent", 100.0 * (mean_base - mean_obj) / mean_base)
        trial.set_user_attr("elapsed_sec", float(elapsed))
        trial.set_user_attr("feature_dim_mean", float(site_df["feature_dim"].mean()))

        for _, r in site_df.iterrows():
            trial.set_user_attr(f"{r['dataset']}_base_NRMSE", float(r["base_NRMSE_percent"]))
            trial.set_user_attr(f"{r['dataset']}_full_NRMSE", float(r["full_NRMSE_percent"]))
            trial.set_user_attr(f"{r['dataset']}_mean_gamma", float(r["mean_gamma"]))

        site_df.to_csv(run_dir / f"trial_{trial.number:03d}_site_val_metrics.csv", index=False)
        pd.concat(histories, ignore_index=True).to_csv(run_dir / f"trial_{trial.number:03d}_lstm_histories.csv", index=False)

        print(
            f"[TRIAL {trial.number:03d}] full={mean_obj:.5f}, base={mean_base:.5f}, "
            f"gain={100.0 * (mean_base - mean_obj) / mean_base:.3f}%, "
            f"Fdim={site_df['feature_dim'].mean():.0f}, L={base_params['n_layers']}, "
            f"lstm={lstm_params['lstm_layers']}, elapsed={elapsed:.1f}s"
        )

        return mean_obj

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True)

    # In-memory Optuna storage avoids SQLite read-only failures on external drives.
    # The script still saves trial CSV files, per-trial site metrics, histories, and best JSON.
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
    )

    study.optimize(objective, n_trials=args.n_trials, n_jobs=1, gc_after_trial=True)

    trials_df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    trials_df.to_csv(run_dir / "full_tpe_trials.csv", index=False)

    best_params = dict(study.best_trial.params)
    best_params["use_flat"] = True
    best_params["aggregation"] = "median"

    for i in range(1, 4):
        best_params.setdefault(f"lstm_units_l{i}", 0)
        best_params.setdefault(f"lstm_activation_l{i}", "identity")

    feature_params, base_params, lstm_params = split_param_groups(best_params)

    best = {
        "study_name": args.study_name,
        "objective": "mean validation NRMSE_percent across all locations",
        "best_value": float(study.best_value),
        "best_trial_number": int(study.best_trial.number),
        "best_all_params": best_params,
        "feature_params": feature_params,
        "base_params": base_params,
        "lstm_hedge_params": lstm_params,
        "datasets": [d.name for d in datasets],
        "policy": "Joint global TPE over feature construction, PRR-edRVFL base, direct-X LSTM residual, and online Hedge gate. Final training is done separately per location.",
    }

    with open(run_dir / "best_full_model_hyperparameters.json", "w") as f:
        json.dump(best, f, indent=4)

    print("\n[BEST FULL MODEL]")
    print(json.dumps(best, indent=4))
    print(f"\n[SAVED] {run_dir}")

    return run_dir / "best_full_model_hyperparameters.json"


def find_best_json(path_str: str) -> Path:
    if path_str:
        p = Path(path_str)
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    candidates = sorted(
        HYP_DIR.rglob("best_full_model_hyperparameters.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No best_full_model_hyperparameters.json found. Run --mode search first.")
    return candidates[0]


def save_prediction_long(path: Path, y_true_den: np.ndarray, y_pred_den: np.ndarray):
    rows = []
    n, h = y_true_den.shape
    for i in range(n):
        for j in range(h):
            err = float(y_pred_den[i, j] - y_true_den[i, j])
            rows.append({
                "sample_id": i,
                "horizon": j + 1,
                "y_true": float(y_true_den[i, j]),
                "y_pred": float(y_pred_den[i, j]),
                "error": err,
                "abs_error": abs(err),
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def final_one_dataset(ds, params_pack: dict, args, device, seed: int) -> pd.DataFrame:
    feature_params = params_pack["feature_params"]
    base_params = params_pack["base_params"]
    lstm_params = params_pack["lstm_hedge_params"]

    out_dir = FINAL_DIR / ds.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 100)
    print(f"[FINAL DATASET] {ds.name}")
    print(f"[OUT] {out_dir}")

    ctx = fit_base_for_dataset(ds, feature_params, base_params, seed)

    lstm_model, hist = train_lstm_residual(
        X_train=ctx["Xtr_seq"],
        R_train=ctx["residual_train"],
        X_val=ctx["Xva_seq"],
        R_val=ctx["residual_val"],
        params=lstm_params,
        max_epochs=args.max_epochs_final,
        patience=args.patience_final,
        seed=seed + 777,
        device=device,
    )

    hist.to_csv(out_dir / "local_lstm_training_history.csv", index=False)
    torch.save(lstm_model.state_dict(), out_dir / "local_lstm_residual_model.pt")

    train_pack = predict_lstm(lstm_model, ctx["Xtr_seq"], device, int(lstm_params["batch_size"]))
    val_pack = predict_lstm(lstm_model, ctx["Xva_seq"], device, int(lstm_params["batch_size"]))
    test_pack = predict_lstm(lstm_model, ctx["Xte_seq"], device, int(lstm_params["batch_size"]))

    val_dyn = run_hedge(
        ds=ds,
        Y_norm=ctx["Yva"],
        base_norm=ctx["base_val"],
        residual_norm=val_pack["residual"],
        router_weights=ctx["val_comp"]["router_weights"],
        params=lstm_params,
    )

    warm_gate = val_dyn["gate_object"]

    test_dyn = run_hedge(
        ds=ds,
        Y_norm=ctx["Yte"],
        base_norm=ctx["base_test"],
        residual_norm=test_pack["residual"],
        router_weights=ctx["test_comp"]["router_weights"],
        params=lstm_params,
        warm_gate=warm_gate,
    )

    yva_den = denormalize_target(ds, ctx["Yva"])
    yte_den = denormalize_target(ds, ctx["Yte"])

    base_val_den = denormalize_target(ds, ctx["base_val"])
    base_test_den = denormalize_target(ds, ctx["base_test"])

    full_val_den = val_dyn["prediction_den"]
    full_test_den = test_dyn["prediction_den"]

    rows = []
    for split, yt, yp, model_tag, dyn in [
        ("val", yva_den, base_val_den, "PRR_edRVFL_base", None),
        ("test", yte_den, base_test_den, "PRR_edRVFL_base", None),
        ("val", yva_den, full_val_den, "Full_PRR_edRVFL_LSTM_Hedge", val_dyn),
        ("test", yte_den, full_test_den, "Full_PRR_edRVFL_LSTM_Hedge", test_dyn),
    ]:
        m = horizon_metrics(yt, yp, ds.train_mean_raw_target)
        m["dataset"] = ds.name
        m["split"] = split
        m["model"] = model_tag
        m["feature_dim"] = int(ctx["feature_dim"])
        if dyn is None:
            m["mean_gamma"] = np.nan
            m["last_gamma"] = np.nan
            m["final_alpha_mean"] = np.nan
        else:
            m["mean_gamma"] = float(dyn["gamma_trace"].mean())
            m["last_gamma"] = float(dyn["gamma_trace"][-1].mean())
            m["final_alpha_mean"] = float(dyn["final_alpha"].mean())
        rows.append(m)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)

    # Save normalized outputs
    np.save(out_dir / "val_base_prediction_norm.npy", ctx["base_val"])
    np.save(out_dir / "test_base_prediction_norm.npy", ctx["base_test"])
    np.save(out_dir / "val_lstm_residual_hat_norm.npy", val_pack["residual"])
    np.save(out_dir / "test_lstm_residual_hat_norm.npy", test_pack["residual"])
    np.save(out_dir / "val_lstm_direction_norm.npy", val_pack["direction"])
    np.save(out_dir / "test_lstm_direction_norm.npy", test_pack["direction"])
    np.save(out_dir / "val_lstm_magnitude_norm.npy", val_pack["magnitude"])
    np.save(out_dir / "test_lstm_magnitude_norm.npy", test_pack["magnitude"])
    np.save(out_dir / "val_full_prediction_norm.npy", val_dyn["prediction_norm"])
    np.save(out_dir / "test_full_prediction_norm.npy", test_dyn["prediction_norm"])

    # Save denormalized outputs
    np.save(out_dir / "val_true_denorm.npy", yva_den)
    np.save(out_dir / "test_true_denorm.npy", yte_den)
    np.save(out_dir / "val_base_prediction_denorm.npy", base_val_den)
    np.save(out_dir / "test_base_prediction_denorm.npy", base_test_den)
    np.save(out_dir / "val_full_prediction_denorm.npy", full_val_den)
    np.save(out_dir / "test_full_prediction_denorm.npy", full_test_den)
    np.save(out_dir / "val_lstm_residual_hat_denorm.npy", val_pack["residual"] * ds.target_std)
    np.save(out_dir / "test_lstm_residual_hat_denorm.npy", test_pack["residual"] * ds.target_std)

    # Save online gate traces
    np.save(out_dir / "val_gamma.npy", val_dyn["gamma_trace"])
    np.save(out_dir / "test_gamma.npy", test_dyn["gamma_trace"])
    np.save(out_dir / "val_alpha_trace.npy", val_dyn["alpha_trace"])
    np.save(out_dir / "test_alpha_trace.npy", test_dyn["alpha_trace"])

    save_prediction_long(out_dir / "val_predictions.csv", yva_den, full_val_den)
    save_prediction_long(out_dir / "test_predictions.csv", yte_den, full_test_den)

    ctx["base_model"].save(out_dir / "prr_edrvfl_base_model.pkl")
    np.save(out_dir / "feature_mean.npy", ctx["feature_mean"])
    np.save(out_dir / "feature_std.npy", ctx["feature_std"])

    run_config = {
        "dataset": ds.name,
        "model_name": "Full_PRR_edRVFL_LSTM_Hedge",
        "feature_params": feature_params,
        "base_params": base_params,
        "lstm_hedge_params": lstm_params,
        "input_shapes": {
            "X_train_seq": list(ctx["Xtr_seq"].shape),
            "X_val_seq": list(ctx["Xva_seq"].shape),
            "X_test_seq": list(ctx["Xte_seq"].shape),
            "feature_dim_to_edrvfl": int(ctx["feature_dim"]),
            "residual_output_dim": int(ctx["Ytr"].shape[1]),
        },
        "normalization": {
            "inputs_are_normalized": True,
            "residual_targets_are_normalized": True,
            "metrics_are_denormalized": True,
            "normalized_and_denormalized_arrays_are_saved": True,
        },
        "online_gate": "validation warms the local Hedge gate, then test continues causally from previous matured errors",
    }
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(run_config, f, indent=4)

    test_row = metrics_df[(metrics_df["split"] == "test") & (metrics_df["model"] == "Full_PRR_edRVFL_LSTM_Hedge")].iloc[0]
    print(
        f"[TEST FULL] RMSE={test_row['RMSE']:.4f}, MAE={test_row['MAE']:.4f}, "
        f"R2={test_row['R2']:.4f}, NRMSE={test_row['NRMSE_percent']:.4f}%, "
        f"gamma={test_row['mean_gamma']:.3f}"
    )

    return metrics_df


def run_final(args, device):
    best_path = find_best_json(args.best_json)
    print(f"[BEST JSON] {best_path}")
    with open(best_path, "r") as f:
        best = json.load(f)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_all_datasets()
    all_metrics = []

    for i, ds in enumerate(datasets):
        all_metrics.append(final_one_dataset(ds, best, args, device, args.seed + i * 101))

    summary = pd.concat(all_metrics, ignore_index=True)
    summary_path = FINAL_DIR / "final_all_dataset_metrics.csv"
    summary.to_csv(summary_path, index=False)

    base_test = summary[(summary["split"] == "test") & (summary["model"] == "PRR_edRVFL_base")].copy()
    full_test = summary[(summary["split"] == "test") & (summary["model"] == "Full_PRR_edRVFL_LSTM_Hedge")].copy()
    base_val = summary[(summary["split"] == "val") & (summary["model"] == "PRR_edRVFL_base")].copy()
    full_val = summary[(summary["split"] == "val") & (summary["model"] == "Full_PRR_edRVFL_LSTM_Hedge")].copy()

    aggregate = {
        "mean_base_val_NRMSE_percent": float(base_val["NRMSE_percent"].mean()),
        "mean_full_val_NRMSE_percent": float(full_val["NRMSE_percent"].mean()),
        "mean_val_gain_vs_base_percent": float(
            100.0 * (base_val["NRMSE_percent"].mean() - full_val["NRMSE_percent"].mean())
            / base_val["NRMSE_percent"].mean()
        ),
        "mean_base_test_NRMSE_percent": float(base_test["NRMSE_percent"].mean()),
        "mean_full_test_NRMSE_percent": float(full_test["NRMSE_percent"].mean()),
        "mean_test_gain_vs_base_percent": float(
            100.0 * (base_test["NRMSE_percent"].mean() - full_test["NRMSE_percent"].mean())
            / base_test["NRMSE_percent"].mean()
        ),
        "mean_full_test_RMSE": float(full_test["RMSE"].mean()),
        "mean_full_test_MAE": float(full_test["MAE"].mean()),
        "mean_full_test_R2": float(full_test["R2"].mean()),
        "best_hyperparameter_file": str(best_path),
        "datasets": [d.name for d in datasets],
    }

    with open(FINAL_DIR / "final_aggregate_metrics.json", "w") as f:
        json.dump(aggregate, f, indent=4)

    compare = base_test.merge(full_test, on=["dataset", "split"], suffixes=("_base", "_full"))
    compare["NRMSE_gain_percent"] = 100.0 * (
        compare["NRMSE_percent_base"] - compare["NRMSE_percent_full"]
    ) / compare["NRMSE_percent_base"]
    compare["RMSE_gain_percent"] = 100.0 * (
        compare["RMSE_base"] - compare["RMSE_full"]
    ) / compare["RMSE_base"]
    compare.to_csv(FINAL_DIR / "base_vs_full_test_comparison.csv", index=False)

    print("\n[FINAL TEST COMPARISON]")
    cols = [
        "dataset",
        "RMSE_base", "RMSE_full", "RMSE_gain_percent",
        "NRMSE_percent_base", "NRMSE_percent_full", "NRMSE_gain_percent",
        "mean_gamma_full", "last_gamma_full",
    ]
    print(compare[cols].to_string(index=False))

    print("\n[AGGREGATE]")
    print(json.dumps(aggregate, indent=4))
    print(f"\n[SAVED] {FINAL_DIR}")


def run_check():
    p = FINAL_DIR / "final_all_dataset_metrics.csv"
    if not p.exists():
        raise FileNotFoundError(p)

    df = pd.read_csv(p)
    base = df[df["model"] == "PRR_edRVFL_base"].copy()
    full = df[df["model"] == "Full_PRR_edRVFL_LSTM_Hedge"].copy()

    merged = base.merge(full, on=["dataset", "split"], suffixes=("_base", "_full"))
    merged["RMSE_gain_percent"] = 100.0 * (merged["RMSE_base"] - merged["RMSE_full"]) / merged["RMSE_base"]
    merged["NRMSE_gain_percent"] = 100.0 * (
        merged["NRMSE_percent_base"] - merged["NRMSE_percent_full"]
    ) / merged["NRMSE_percent_base"]

    out = FINAL_DIR / "base_vs_full_all_splits_comparison.csv"
    merged.to_csv(out, index=False)

    print("\n[BASE VS FULL ALL SPLITS]")
    cols = [
        "dataset", "split",
        "RMSE_base", "RMSE_full", "RMSE_gain_percent",
        "NRMSE_percent_base", "NRMSE_percent_full", "NRMSE_gain_percent",
        "mean_gamma_full", "last_gamma_full", "final_alpha_mean_full",
    ]
    print(merged[cols].to_string(index=False))

    print("\n[MEAN GAIN BY SPLIT]")
    print(
        merged.groupby("split")[["RMSE_gain_percent", "NRMSE_gain_percent"]]
        .mean()
        .reset_index()
        .to_string(index=False)
    )

    agg = FINAL_DIR / "final_aggregate_metrics.json"
    if agg.exists():
        print("\n[AGGREGATE JSON]")
        print(json.dumps(json.load(open(agg)), indent=4))

    print(f"\n[SAVED] {out}")


def main():
    args = parse_args()

    torch.set_num_threads(1)
    set_all_seeds(args.seed)
    device = get_device()

    ROOT_RESULTS.mkdir(parents=True, exist_ok=True)

    if args.mode == "search":
        run_search(args, device)
    elif args.mode == "final":
        run_final(args, device)
    elif args.mode == "check":
        run_check()
    elif args.mode == "all":
        best_json = run_search(args, device)
        args.best_json = str(best_json)
        run_final(args, device)
        run_check()
    else:
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
