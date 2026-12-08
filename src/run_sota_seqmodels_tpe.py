#!/usr/bin/env python3
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import importlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import RANDOM_SEED
from data_io import load_all_datasets, flatten_y, denormalize_target
from metrics import horizon_metrics


RESULTS_ROOT = Path("./Results/SOTA_SeqModels")
MODEL_NAMES = ["crossformer", "itransformer", "patchtst", "timexer", "lstm", "tcn"]

# Fixed optimizer settings copied from the proposed LSTM residual learner.
# These are not optimized in SOTA TPE, so the search focuses on architecture.
FIXED_LR = 0.0013524612562098156
FIXED_WEIGHT_DECAY = 2.2776510574279767e-07
FIXED_BATCH_SIZE = 256

def add_fixed_optimizer_params(params: dict) -> dict:
    """Attach fixed optimizer settings and recover derived architecture keys."""
    params = dict(params)

    # Optuna stores only suggested parameters. d_ff is derived inside
    # suggest_params() as d_model * ff_mult, so recover it here for final runs,
    # checkpoint rebuilding, and complexity computation.
    if "d_ff" not in params and "d_model" in params:
        ff_mult = int(params.get("ff_mult", 4))
        params["d_ff"] = int(params["d_model"]) * ff_mult

    params["lr"] = FIXED_LR
    params["weight_decay"] = FIXED_WEIGHT_DECAY
    params["batch_size"] = FIXED_BATCH_SIZE
    return params



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["search", "final", "all", "check"], default="all")
    p.add_argument("--models", default="crossformer,itransformer,patchtst,timexer,lstm,tcn")
    p.add_argument("--n_trials", type=int, default=20)
    p.add_argument("--max_epochs_search", type=int, default=30)
    p.add_argument("--patience_search", type=int, default=6)
    p.add_argument("--max_epochs_final", type=int, default=60)
    p.add_argument("--patience_final", type=int, default=10)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_models(s: str) -> List[str]:
    out = [x.strip().lower() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in MODEL_NAMES]
    if bad:
        raise ValueError(f"Unknown models: {bad}. Valid: {MODEL_NAMES}")
    return out


def get_target_idx(ds) -> int:
    if hasattr(ds, "target_idx"):
        return int(ds.target_idx)
    if hasattr(ds, "column_map") and hasattr(ds, "target_column"):
        return int(ds.column_map[ds.target_column])
    if hasattr(ds, "input_columns"):
        return int(list(ds.input_columns).index("Load_Demand_MW"))
    return 5


def build_global_arrays(datasets):
    xs_tr, ys_tr, gs_tr = [], [], []
    xs_va, ys_va, gs_va = [], [], []

    for i, ds in enumerate(datasets):
        xs_tr.append(ds.X_train.astype(np.float32))
        ys_tr.append(flatten_y(ds.Y_train).astype(np.float32))
        gs_tr.append(np.full((ds.X_train.shape[0],), i, dtype=np.int32))

        xs_va.append(ds.X_val.astype(np.float32))
        ys_va.append(flatten_y(ds.Y_val).astype(np.float32))
        gs_va.append(np.full((ds.X_val.shape[0],), i, dtype=np.int32))

    return {
        "X_train": np.concatenate(xs_tr, axis=0),
        "Y_train": np.concatenate(ys_tr, axis=0),
        "G_train": np.concatenate(gs_tr, axis=0),
        "X_val": np.concatenate(xs_va, axis=0),
        "Y_val": np.concatenate(ys_va, axis=0),
        "G_val": np.concatenate(gs_va, axis=0),
    }


def make_loader(X, Y, batch_size: int, shuffle: bool):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(Y, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def metric_by_dataset(datasets, y_true_norm, y_pred_norm, groups):
    rows = []
    for i, ds in enumerate(datasets):
        mask = groups == i
        if not np.any(mask):
            continue
        yt = denormalize_target(ds, y_true_norm[mask])
        yp = denormalize_target(ds, y_pred_norm[mask])
        m = horizon_metrics(yt, yp, ds.train_mean_raw_target)
        m["dataset"] = ds.name
        rows.append(m)
    df = pd.DataFrame(rows)
    return float(df["NRMSE_percent"].mean()), df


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


def divisor_heads(d_model: int) -> List[int]:
    return [h for h in [1, 2, 4, 8] if d_model % h == 0]


def make_common_config(model_name: str, params: dict, seq_len: int, pred_len: int, enc_in: int):
    d_model = int(params["d_model"])
    n_heads = int(params["n_heads"])
    return SimpleNamespace(
        task_name="short_term_forecast",
        features="M",
        seq_len=seq_len,
        label_len=0,
        pred_len=pred_len,
        enc_in=enc_in,
        dec_in=enc_in,
        c_out=enc_in,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=int(params["d_ff"]),
        e_layers=int(params["e_layers"]),
        d_layers=1,
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        output_attention=False,
        factor=int(params["factor"]),
        embed="timeF",
        freq="h",
        no_zero_norm=bool(params.get("no_zero_norm", False)),
        no_skip=bool(params.get("no_skip", False)),
        fuse_decoder=False,
        decoder_type="conv2d",
        use_norm=not bool(params.get("no_zero_norm", False)),
        patch_len=int(params.get("patch_len", 16)),
    )


class TorchForecastWrapper(nn.Module):
    def __init__(self, model_name: str, params: dict, seq_len: int, pred_len: int, enc_in: int, target_idx: int):
        super().__init__()
        self.model_name = model_name
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.target_idx = int(target_idx)

        if model_name == "crossformer":
            cfg = make_common_config(model_name, params, seq_len, pred_len, enc_in)
            mod = importlib.import_module("models.Crossformer")
            self.net = mod.Model(cfg)

        elif model_name == "itransformer":
            cfg = make_common_config(model_name, params, seq_len, pred_len, enc_in)
            mod = importlib.import_module("models.iTransformer")
            self.net = mod.Model(cfg)

        elif model_name == "patchtst":
            cfg = make_common_config(model_name, params, seq_len, pred_len, enc_in)
            mod = importlib.import_module("models.PatchTST")
            self.net = mod.Model(
                cfg,
                patch_len=int(params["patch_len"]),
                stride=int(params["stride"]),
            )

        elif model_name == "timexer":
            cfg = make_common_config(model_name, params, seq_len, pred_len, enc_in)
            mod = importlib.import_module("models.TimeXer")
            self.net = mod.Model(cfg)

        elif model_name == "lstm":
            self.net = LSTMForecaster(
                input_dim=enc_in,
                horizon=pred_len,
                hidden_units=[int(params[f"lstm_units_l{i+1}"]) for i in range(int(params["lstm_layers"]))],
                activations=[params[f"lstm_activation_l{i+1}"] for i in range(int(params["lstm_layers"]))],
                dropout=float(params["dropout"]),
            )

        elif model_name == "tcn":
            self.net = TCNForecaster(
                input_dim=enc_in,
                horizon=pred_len,
                channels=[int(params[f"tcn_channels_l{i+1}"]) for i in range(int(params["tcn_layers"]))],
                kernel_size=int(params["kernel_size"]),
                dropout=float(params["dropout"]),
                activation=str(params["activation"]),
            )

        else:
            raise ValueError(model_name)

    def forward(self, x):
        if self.model_name in ["lstm", "tcn"]:
            return self.net(x)

        b = x.shape[0]
        x_dec = torch.zeros((b, self.pred_len, self.enc_in), dtype=x.dtype, device=x.device)
        out = self.net(x, None, x_dec, None)

        if isinstance(out, tuple):
            out = out[0]

        if out.ndim == 3:
            return out[:, -self.pred_len:, self.target_idx]
        if out.ndim == 2:
            return out[:, -self.pred_len:]
        raise RuntimeError(f"Unexpected output shape from {self.model_name}: {tuple(out.shape)}")


def act_layer(name: str):
    if name == "identity":
        return nn.Identity()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(name)


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_units: List[int], activations: List[str], dropout: float):
        super().__init__()
        self.layers = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()

        in_dim = input_dim
        for u, a in zip(hidden_units, activations):
            self.layers.append(nn.LSTM(input_size=in_dim, hidden_size=u, num_layers=1, batch_first=True))
            self.acts.append(act_layer(a))
            self.drops.append(nn.Dropout(dropout))
            in_dim = u

        self.head = nn.Linear(hidden_units[-1], horizon)

    def forward(self, x):
        z = x
        for lstm, act, drop in zip(self.layers, self.acts, self.drops):
            z, _ = lstm(z)
            z = act(z)
            z = drop(z)
        return self.head(z[:, -1, :])


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout, activation):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            act_layer(activation),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            act_layer(activation),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.downsample(x)


class TCNForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, channels: List[int], kernel_size: int, dropout: float, activation: str):
        super().__init__()
        layers = []
        in_ch = input_dim
        for i, ch in enumerate(channels):
            layers.append(TemporalBlock(in_ch, ch, kernel_size, dilation=2 ** i, dropout=dropout, activation=activation))
            in_ch = ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(channels[-1], horizon)

    def forward(self, x):
        z = x.transpose(1, 2)
        z = self.tcn(z)
        return self.head(z[:, :, -1])


def suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    p = {}

    if model_name in ["crossformer", "itransformer", "patchtst", "timexer"]:
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
        p["n_heads"] = trial.suggest_categorical("n_heads", divisor_heads(p["d_model"]))
        ff_mult = trial.suggest_categorical("ff_mult", [2, 4])
        p["d_ff"] = int(p["d_model"] * ff_mult)
        p["e_layers"] = trial.suggest_int("e_layers", 1, 3)
        p["dropout"] = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3])
        p["activation"] = trial.suggest_categorical("activation", ["relu", "gelu"])
        p["factor"] = trial.suggest_categorical("factor", [1, 3, 5])
        p["no_zero_norm"] = trial.suggest_categorical("no_zero_norm", [False, True])
        p["no_skip"] = trial.suggest_categorical("no_skip", [False, True])
        p["lr"] = FIXED_LR
        p["weight_decay"] = FIXED_WEIGHT_DECAY
        p["batch_size"] = FIXED_BATCH_SIZE

        if model_name == "patchtst":
            p["patch_len"] = trial.suggest_categorical("patch_len", [8, 12, 16, 24])
            p["stride"] = trial.suggest_categorical("stride", [4, 6, 8, 12])
        elif model_name == "timexer":
            p["patch_len"] = trial.suggest_categorical("patch_len", [8, 12, 16, 24])

    elif model_name == "lstm":
        layers = trial.suggest_int("lstm_layers", 1, 3)
        p["lstm_layers"] = layers
        p["dropout"] = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3])
        for i in range(1, 4):
            if i <= layers:
                p[f"lstm_units_l{i}"] = trial.suggest_categorical(f"lstm_units_l{i}", [32, 64, 128, 256])
                p[f"lstm_activation_l{i}"] = trial.suggest_categorical(
                    f"lstm_activation_l{i}", ["identity", "tanh", "relu", "gelu"]
                )
            else:
                p[f"lstm_units_l{i}"] = 0
                p[f"lstm_activation_l{i}"] = "identity"
        p["lr"] = FIXED_LR
        p["weight_decay"] = FIXED_WEIGHT_DECAY
        p["batch_size"] = FIXED_BATCH_SIZE

    elif model_name == "tcn":
        layers = trial.suggest_int("tcn_layers", 1, 4)
        p["tcn_layers"] = layers
        p["kernel_size"] = trial.suggest_categorical("kernel_size", [2, 3, 5])
        p["dropout"] = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3])
        p["activation"] = trial.suggest_categorical("activation", ["relu", "gelu", "tanh"])
        for i in range(1, 5):
            if i <= layers:
                p[f"tcn_channels_l{i}"] = trial.suggest_categorical(f"tcn_channels_l{i}", [32, 64, 128, 256])
            else:
                p[f"tcn_channels_l{i}"] = 0
        p["lr"] = FIXED_LR
        p["weight_decay"] = FIXED_WEIGHT_DECAY
        p["batch_size"] = FIXED_BATCH_SIZE

    else:
        raise ValueError(model_name)

    return p


def build_model(model_name, params, seq_len, pred_len, enc_in, target_idx, seed, device):
    set_all_seeds(seed)
    model = TorchForecastWrapper(model_name, params, seq_len, pred_len, enc_in, target_idx)
    return model.to(device)


def train_model(model, X_train, Y_train, X_val, Y_val, params, max_epochs, patience, device):
    batch_size = int(params["batch_size"])
    train_loader = make_loader(X_train, Y_train, batch_size=batch_size, shuffle=True)

    val_x = torch.tensor(X_val, dtype=torch.float32).to(device)
    val_y = torch.tensor(Y_val, dtype=torch.float32).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    loss_fn = nn.MSELoss()

    best_state = None
    best_val = float("inf")
    bad = 0
    hist = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            pred_val = model(val_x)
            val_loss = float(loss_fn(pred_val, val_y).detach().cpu())

        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return pd.DataFrame(hist)


def predict_model(model, X, params, device):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=int(params["batch_size"]),
        shuffle=False,
        drop_last=False,
    )
    outs = []
    with torch.no_grad():
        for (xb,) in loader:
            outs.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def search_one_model(model_name, args, datasets, global_data, device):
    out_dir = RESULTS_ROOT / model_name / "Hyperparameters"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_path = out_dir / "best_hyperparameters.json"
    if best_path.exists() and not args.force:
        print(f"[SKIP SEARCH] {model_name}: {best_path} exists. Use --force to rerun.")
        return

    seq_len = global_data["X_train"].shape[1]
    enc_in = global_data["X_train"].shape[2]
    pred_len = global_data["Y_train"].shape[1]
    target_idx = get_target_idx(datasets[0])

    print("\n" + "=" * 100)
    print(f"[GLOBAL TPE SEARCH] {model_name}")
    print(f"[TRAIN] X={global_data['X_train'].shape}, Y={global_data['Y_train'].shape}")
    print(f"[VAL]   X={global_data['X_val'].shape}, Y={global_data['Y_val'].shape}")

    def objective(trial: optuna.Trial):
        t0 = time.time()
        params = add_fixed_optimizer_params(suggest_params(trial, model_name))

        try:
            model = build_model(
                model_name=model_name,
                params=params,
                seq_len=seq_len,
                pred_len=pred_len,
                enc_in=enc_in,
                target_idx=target_idx,
                seed=args.seed + trial.number * 17,
                device=device,
            )

            hist = train_model(
                model=model,
                X_train=global_data["X_train"],
                Y_train=global_data["Y_train"],
                X_val=global_data["X_val"],
                Y_val=global_data["Y_val"],
                params=params,
                max_epochs=args.max_epochs_search,
                patience=args.patience_search,
                device=device,
            )

            pred_val = predict_model(model, global_data["X_val"], params, device)
            obj, site_df = metric_by_dataset(
                datasets=datasets,
                y_true_norm=global_data["Y_val"],
                y_pred_norm=pred_val,
                groups=global_data["G_val"],
            )

            elapsed = time.time() - t0
            trial.set_user_attr("mean_val_NRMSE_percent", float(obj))
            trial.set_user_attr("epochs_ran", int(len(hist)))
            trial.set_user_attr("elapsed_sec", float(elapsed))

            for _, r in site_df.iterrows():
                trial.set_user_attr(f"{r['dataset']}_val_NRMSE_percent", float(r["NRMSE_percent"]))

            hist.to_csv(out_dir / f"trial_{trial.number:03d}_history.csv", index=False)
            site_df.to_csv(out_dir / f"trial_{trial.number:03d}_site_val_metrics.csv", index=False)

            print(
                f"[{model_name} TRIAL {trial.number:03d}] "
                f"NRMSE={obj:.5f}, epochs={len(hist)}, elapsed={elapsed:.1f}s"
            )
            return float(obj)

        except Exception as e:
            print(f"[{model_name} TRIAL {trial.number:03d} FAILED] {type(e).__name__}: {e}")
            raise

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True)
    study = optuna.create_study(direction="minimize", study_name=f"{model_name}_global_tpe", sampler=sampler)
    study.optimize(objective, n_trials=args.n_trials, n_jobs=1, gc_after_trial=True)

    trials_df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    trials_df.to_csv(out_dir / "tpe_trials.csv", index=False)

    best_params = add_fixed_optimizer_params(dict(study.best_trial.params))

    best = {
        "model": model_name,
        "objective": "mean validation NRMSE_percent across all datasets",
        "best_value": float(study.best_value),
        "best_trial_number": int(study.best_trial.number),
        "best_params": best_params,
        "train_shape": list(global_data["X_train"].shape),
        "val_shape": list(global_data["X_val"].shape),
        "datasets": [d.name for d in datasets],
        "policy": "Global TPE over all datasets, then local final training per dataset.",
        "fixed_optimizer": {
            "lr": FIXED_LR,
            "weight_decay": FIXED_WEIGHT_DECAY,
            "batch_size": FIXED_BATCH_SIZE,
            "source": "proposed LSTM residual learner"
        },
    }

    with open(best_path, "w") as f:
        json.dump(best, f, indent=4)

    print("\n[BEST]")
    print(json.dumps(best, indent=4))
    print(f"[SAVED] {best_path}")


def final_one_model(model_name, args, datasets, device):
    best_path = RESULTS_ROOT / model_name / "Hyperparameters" / "best_hyperparameters.json"
    if not best_path.exists():
        raise FileNotFoundError(f"Missing best params for {model_name}: {best_path}")

    best = json.load(open(best_path))
    params = add_fixed_optimizer_params(best["best_params"])

    all_rows = []
    print("\n" + "=" * 100)
    print(f"[FINAL LOCAL TRAINING] {model_name}")
    print(f"[BEST PARAMS] {best_path}")

    for i, ds in enumerate(datasets):
        out_dir = RESULTS_ROOT / model_name / ds.name
        out_dir.mkdir(parents=True, exist_ok=True)

        Xtr = ds.X_train.astype(np.float32)
        Xva = ds.X_val.astype(np.float32)
        Xte = ds.X_test.astype(np.float32)

        Ytr = flatten_y(ds.Y_train).astype(np.float32)
        Yva = flatten_y(ds.Y_val).astype(np.float32)
        Yte = flatten_y(ds.Y_test).astype(np.float32)

        model = build_model(
            model_name=model_name,
            params=params,
            seq_len=Xtr.shape[1],
            pred_len=Ytr.shape[1],
            enc_in=Xtr.shape[2],
            target_idx=get_target_idx(ds),
            seed=args.seed + i * 101,
            device=device,
        )

        hist = train_model(
            model=model,
            X_train=Xtr,
            Y_train=Ytr,
            X_val=Xva,
            Y_val=Yva,
            params=params,
            max_epochs=args.max_epochs_final,
            patience=args.patience_final,
            device=device,
        )

        pred_val = predict_model(model, Xva, params, device)
        pred_test = predict_model(model, Xte, params, device)

        yva_den = denormalize_target(ds, Yva)
        yte_den = denormalize_target(ds, Yte)
        pva_den = denormalize_target(ds, pred_val)
        pte_den = denormalize_target(ds, pred_test)

        rows = []
        for split, yt, yp in [
            ("val", yva_den, pva_den),
            ("test", yte_den, pte_den),
        ]:
            m = horizon_metrics(yt, yp, ds.train_mean_raw_target)
            m["model"] = model_name
            m["dataset"] = ds.name
            m["split"] = split
            rows.append(m)

        metrics = pd.DataFrame(rows)
        metrics.to_csv(out_dir / "metrics.csv", index=False)
        hist.to_csv(out_dir / "training_history.csv", index=False)

        np.save(out_dir / "val_prediction_norm.npy", pred_val)
        np.save(out_dir / "test_prediction_norm.npy", pred_test)
        np.save(out_dir / "val_prediction_denorm.npy", pva_den.astype(np.float32))
        np.save(out_dir / "test_prediction_denorm.npy", pte_den.astype(np.float32))
        np.save(out_dir / "val_true_denorm.npy", yva_den.astype(np.float32))
        np.save(out_dir / "test_true_denorm.npy", yte_den.astype(np.float32))

        save_prediction_long(out_dir / "val_predictions.csv", yva_den, pva_den)
        save_prediction_long(out_dir / "test_predictions.csv", yte_den, pte_den)

        torch.save(model.state_dict(), out_dir / "model.pt")
        with open(out_dir / "run_config.json", "w") as f:
            json.dump({
                "model": model_name,
                "dataset": ds.name,
                "best_global_params": params,
                "input_shape_train": list(Xtr.shape),
                "output_shape_train": list(Ytr.shape),
                "fixed_optimizer": {
                    "lr": FIXED_LR,
                    "weight_decay": FIXED_WEIGHT_DECAY,
                    "batch_size": FIXED_BATCH_SIZE,
                    "source": "proposed LSTM residual learner"
                },
                "normalization": {
                    "inputs_are_normalized": True,
                    "targets_are_normalized": True,
                    "metrics_are_denormalized": True,
                    "predictions_saved_as_normalized_and_denormalized_numpy": True,
                },
            }, f, indent=4)

        all_rows.append(metrics)

        test_row = metrics[metrics["split"] == "test"].iloc[0]
        print(
            f"[{model_name} | {ds.name}] "
            f"RMSE={test_row['RMSE']:.4f}, "
            f"MAE={test_row['MAE']:.4f}, "
            f"R2={test_row['R2']:.4f}, "
            f"NRMSE={test_row['NRMSE_percent']:.4f}%"
        )

    all_df = pd.concat(all_rows, ignore_index=True)
    all_df.to_csv(RESULTS_ROOT / model_name / "final_all_dataset_metrics.csv", index=False)

    val = all_df[all_df["split"] == "val"]
    test = all_df[all_df["split"] == "test"]

    agg = {
        "model": model_name,
        "mean_val_RMSE": float(val["RMSE"].mean()),
        "mean_val_MAE": float(val["MAE"].mean()),
        "mean_val_R2": float(val["R2"].mean()),
        "mean_val_NRMSE_percent": float(val["NRMSE_percent"].mean()),
        "mean_test_RMSE": float(test["RMSE"].mean()),
        "mean_test_MAE": float(test["MAE"].mean()),
        "mean_test_R2": float(test["R2"].mean()),
        "mean_test_NRMSE_percent": float(test["NRMSE_percent"].mean()),
        "datasets": [d.name for d in datasets],
        "best_hyperparameters": str(best_path),
    }

    with open(RESULTS_ROOT / model_name / "final_aggregate_metrics.json", "w") as f:
        json.dump(agg, f, indent=4)

    print("\n[AGGREGATE]")
    print(json.dumps(agg, indent=4))


def run_check(models: List[str]):
    rows = []

    for model_name in models:
        p = RESULTS_ROOT / model_name / "final_aggregate_metrics.json"
        if not p.exists():
            print(f"[SKIP CHECK] Missing {p}")
            continue
        j = json.load(open(p))
        rows.append(j)

    if not rows:
        raise FileNotFoundError("No final aggregate metrics found.")

    df = pd.DataFrame(rows)
    df = df.sort_values("mean_test_NRMSE_percent")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_ROOT / "sota_seqmodels_aggregate_summary.csv", index=False)

    print("\n[SOTA SEQUENCE MODEL SUMMARY]")
    cols = [
        "model",
        "mean_test_RMSE",
        "mean_test_MAE",
        "mean_test_R2",
        "mean_test_NRMSE_percent",
        "mean_test_NMAE_percent",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string(index=False))
    print(f"\n[SAVED] {RESULTS_ROOT / 'sota_seqmodels_aggregate_summary.csv'}")


def main():
    args = parse_args()
    models = parse_models(args.models)

    set_all_seeds(args.seed)
    torch.set_num_threads(1)
    device = get_device()

    print(f"[DEVICE] {device}")
    print(f"[MODELS] {models}")
    print(f"[RESULTS] {RESULTS_ROOT}")

    # Verify uploaded SOTA model code exists.
    for folder in ["models", "layers"]:
        if not (Path("./src") / folder).exists():
            raise FileNotFoundError(
                f"Missing ./src/{folder}. Extract your uploaded SOTA code into ./src first."
            )

    datasets = load_all_datasets()

    if args.mode in ["search", "all"]:
        global_data = build_global_arrays(datasets)
        for m in models:
            search_one_model(m, args, datasets, global_data, device)

    if args.mode in ["final", "all"]:
        for m in models:
            final_one_model(m, args, datasets, device)

    if args.mode in ["check", "all"]:
        run_check(models)


if __name__ == "__main__":
    main()
