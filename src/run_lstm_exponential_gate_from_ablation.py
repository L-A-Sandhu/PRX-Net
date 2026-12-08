#!/usr/bin/env python3
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import load_all_datasets, denormalize_target
from metrics import horizon_metrics


SRC_A5 = Path("./Abalation/A5_PRR_edRVFL_RSC_BF_LSTM")
OUT_ROOT = Path("./Abalation/A6_EXP_PRR_edRVFL_RSC_BF_LSTM_ExpGate")
VARIANT_ID = "A6_EXP"
VARIANT_NAME = "PRR-edRVFL-RSC-BF-LSTM-ExpGate"


class RecoverableExponentialErrorGate:
    """
    Online previous-error exponential confidence gate.

    It compares:
        base forecast
        base + scaled LSTM residual candidate

    gamma_h = exp(-beta E_corr,h) / [exp(-beta E_corr,h) + exp(-beta E_base,h)]
            = sigmoid(beta * (E_base,h - E_corr,h))

    If the residual candidate has lower previous error, gamma rises.
    If it has higher previous error, gamma falls.
    prior_mix softly returns the error memories toward neutral evidence.
    """

    def __init__(
        self,
        horizon: int,
        beta: float,
        decay: float,
        error_power: float,
        error_scale: float,
        prior_mix: float,
    ):
        self.horizon = int(horizon)
        self.beta = float(beta)
        self.decay = float(decay)
        self.error_power = float(error_power)
        self.error_scale = max(float(error_scale), 1e-8)
        self.prior_mix = float(prior_mix)

        self.E_base = np.ones((self.horizon,), dtype=np.float64)
        self.E_corr = np.ones((self.horizon,), dtype=np.float64)

    def gamma(self) -> np.ndarray:
        logits = self.beta * (self.E_base - self.E_corr)
        logits = np.clip(logits, -40.0, 40.0)
        g = 1.0 / (1.0 + np.exp(-logits))
        return g.astype(np.float32)

    def _loss(self, err: np.ndarray) -> np.ndarray:
        x = np.abs(err) / self.error_scale
        return np.power(x, self.error_power).astype(np.float64)

    def update_one(self, y_true, y_base, y_corr_candidate):
        lb = self._loss(y_true - y_base)
        lc = self._loss(y_true - y_corr_candidate)

        a = self.decay
        self.E_base = a * self.E_base + (1.0 - a) * lb
        self.E_corr = a * self.E_corr + (1.0 - a) * lc

        # Recovery toward neutral evidence. This prevents permanent collapse.
        rho = np.clip(self.prior_mix, 0.0, 0.5)
        self.E_base = (1.0 - rho) * self.E_base + rho * 1.0
        self.E_corr = (1.0 - rho) * self.E_corr + rho * 1.0

    def run_sequence(self, y_true, y_base, residual_candidate):
        n, h = y_true.shape
        if h != self.horizon:
            raise ValueError(f"Expected horizon={self.horizon}, got {h}")

        pred = np.zeros_like(y_base, dtype=np.float32)
        gamma_trace = np.zeros_like(y_base, dtype=np.float32)

        for i in range(n):
            g = self.gamma()
            y_corr = y_base[i] + residual_candidate[i]
            y_final = y_base[i] + g * residual_candidate[i]

            pred[i] = y_final.astype(np.float32)
            gamma_trace[i] = g.astype(np.float32)

            # Update after this window matures.
            self.update_one(y_true[i], y_base[i], y_corr)

        return {
            "prediction_den": pred,
            "gamma_trace": gamma_trace,
            "final_gamma": self.gamma(),
            "E_base": self.E_base.astype(np.float32),
            "E_corr": self.E_corr.astype(np.float32),
            "gate_object": self,
        }


def save_prediction_long(path: Path, y_true: np.ndarray, y_pred: np.ndarray):
    rows = []
    n, h = y_true.shape
    for i in range(n):
        for j in range(h):
            err = float(y_pred[i, j] - y_true[i, j])
            rows.append({
                "sample_id": i,
                "horizon": j + 1,
                "y_true": float(y_true[i, j]),
                "y_pred": float(y_pred[i, j]),
                "error": err,
                "abs_error": abs(err),
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def run_gate_for_split(ds, y_true_den, base_den, residual_hat_den, params, warm_gate=None):
    residual_candidate = float(params["candidate_scale"]) * residual_hat_den

    if warm_gate is None:
        gate = RecoverableExponentialErrorGate(
            horizon=y_true_den.shape[1],
            beta=float(params["beta"]),
            decay=float(params["decay"]),
            error_power=float(params["error_power"]),
            error_scale=ds.target_std,
            prior_mix=float(params["prior_mix"]),
        )
    else:
        gate = warm_gate

    out = gate.run_sequence(
        y_true=y_true_den,
        y_base=base_den,
        residual_candidate=residual_candidate,
    )
    out["gate_object"] = gate
    out["prediction_norm"] = ((out["prediction_den"] - ds.target_mean) / ds.target_std).astype(np.float32)
    return out


def evaluate_params(ds, y_val, base_val, residual_val, params):
    out = run_gate_for_split(ds, y_val, base_val, residual_val, params)
    m = horizon_metrics(y_val, out["prediction_den"], ds.train_mean_raw_target)
    return float(m["NRMSE_percent"]), float(m["RMSE"]), out


def load_a5_arrays(ds):
    d = SRC_A5 / ds.name
    if not d.exists():
        raise FileNotFoundError(f"Missing A5 folder: {d}")

    y_val = np.load(d / "val_true_denorm.npy")
    y_test = np.load(d / "test_true_denorm.npy")

    base_val_norm = np.load(d / "val_base_prediction_norm.npy")
    base_test_norm = np.load(d / "test_base_prediction_norm.npy")

    base_val = denormalize_target(ds, base_val_norm)
    base_test = denormalize_target(ds, base_test_norm)

    residual_val = np.load(d / "val_lstm_residual_hat_denorm.npy")
    residual_test = np.load(d / "test_lstm_residual_hat_denorm.npy")

    return {
        "y_val": y_val,
        "y_test": y_test,
        "base_val": base_val,
        "base_test": base_test,
        "base_val_norm": base_val_norm,
        "base_test_norm": base_test_norm,
        "residual_val": residual_val,
        "residual_test": residual_test,
    }


def tune_exp_gate(ds, arrays):
    grid = {
        "beta": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0],
        "decay": [0.80, 0.85, 0.90, 0.95, 0.98],
        "error_power": [1.0, 1.5, 2.0],
        "candidate_scale": [0.10, 0.25, 0.50, 0.75, 1.00, 1.25],
        "prior_mix": [0.0, 0.001, 0.003, 0.005, 0.01, 0.02],
    }

    rows = []
    best = None

    keys = list(grid.keys())
    for vals in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        nrmse, rmse_val, out = evaluate_params(
            ds=ds,
            y_val=arrays["y_val"],
            base_val=arrays["base_val"],
            residual_val=arrays["residual_val"],
            params=params,
        )

        row = dict(params)
        row["val_NRMSE_percent"] = nrmse
        row["val_RMSE"] = rmse_val
        row["mean_gamma"] = float(out["gamma_trace"].mean())
        row["last_gamma"] = float(out["gamma_trace"][-1].mean())
        rows.append(row)

        if best is None or nrmse < best["val_NRMSE_percent"]:
            best = dict(row)

    grid_df = pd.DataFrame(rows).sort_values("val_NRMSE_percent")
    best_params = {k: best[k] for k in keys}
    return best_params, grid_df


def save_outputs(ds, out_dir, split, y_true, base_den, residual_hat_den, gate_out):
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_den = gate_out["prediction_den"]
    pred_norm = gate_out["prediction_norm"]

    np.save(out_dir / f"{split}_true_denorm.npy", y_true.astype(np.float32))
    np.save(out_dir / f"{split}_base_prediction_denorm.npy", base_den.astype(np.float32))
    np.save(out_dir / f"{split}_lstm_residual_hat_denorm.npy", residual_hat_den.astype(np.float32))
    np.save(out_dir / f"{split}_prediction_denorm.npy", pred_den.astype(np.float32))
    np.save(out_dir / f"{split}_prediction_norm.npy", pred_norm.astype(np.float32))
    np.save(out_dir / f"{split}_gamma_exp_gate.npy", gate_out["gamma_trace"].astype(np.float32))
    save_prediction_long(out_dir / f"{split}_predictions.csv", y_true, pred_den)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    datasets = load_all_datasets()
    all_rows = []

    for ds in datasets:
        print("\n" + "=" * 100)
        print(f"[DATASET] {ds.name}")
        arrays = load_a5_arrays(ds)

        out_dir = OUT_ROOT / ds.name
        out_dir.mkdir(parents=True, exist_ok=True)

        print("[TUNE] exponential previous-error gate on validation")
        best_params, grid_df = tune_exp_gate(ds, arrays)
        grid_df.to_csv(out_dir / "exp_gate_validation_grid.csv", index=False)

        print("[BEST PARAMS]")
        print(json.dumps(best_params, indent=4))

        with open(out_dir / "best_exp_gate_config.json", "w") as f:
            json.dump({
                "Variant": VARIANT_ID,
                "Model variant": VARIANT_NAME,
                "dataset": ds.name,
                "best_params": best_params,
                "selection": "validation NRMSE_percent",
                "source_residual": str(SRC_A5 / ds.name),
                "policy": "LSTM residual candidate with causal recoverable exponential previous-error confidence gate.",
            }, f, indent=4)

        val_out = run_gate_for_split(
            ds=ds,
            y_true_den=arrays["y_val"],
            base_den=arrays["base_val"],
            residual_hat_den=arrays["residual_val"],
            params=best_params,
        )

        test_out = run_gate_for_split(
            ds=ds,
            y_true_den=arrays["y_test"],
            base_den=arrays["base_test"],
            residual_hat_den=arrays["residual_test"],
            params=best_params,
            warm_gate=val_out["gate_object"],
        )

        for split, y_true, base_den, residual, gate_out in [
            ("val", arrays["y_val"], arrays["base_val"], arrays["residual_val"], val_out),
            ("test", arrays["y_test"], arrays["base_test"], arrays["residual_test"], test_out),
        ]:
            save_outputs(ds, out_dir, split, y_true, base_den, residual, gate_out)

            m = horizon_metrics(y_true, gate_out["prediction_den"], ds.train_mean_raw_target)
            m["Variant"] = VARIANT_ID
            m["Model variant"] = VARIANT_NAME
            m["dataset"] = ds.name
            m["split"] = split
            m["mean_gamma"] = float(gate_out["gamma_trace"].mean())
            m["last_gamma"] = float(gate_out["gamma_trace"][-1].mean())
            m["final_gamma_mean"] = float(gate_out["final_gamma"].mean())
            for k, v in best_params.items():
                m[k] = v
            all_rows.append(m)

        print(
            f"[TEST] RMSE={all_rows[-1]['RMSE']:.4f}, "
            f"NRMSE={all_rows[-1]['NRMSE_percent']:.4f}%, "
            f"gamma={all_rows[-1]['mean_gamma']:.3f}"
        )

    exp_df = pd.DataFrame(all_rows)
    exp_df.to_csv(OUT_ROOT / "exp_gate_metrics_all.csv", index=False)

    # Merge with existing ablation table if available.
    old_path = Path("./Abalation/ablation_metrics_all.csv")
    if old_path.exists():
        old = pd.read_csv(old_path)
        combined = pd.concat([old, exp_df], ignore_index=True)
    else:
        combined = exp_df.copy()

    combined.to_csv(Path("./Abalation/ablation_metrics_with_exp_gate.csv"), index=False)

    mean_summary = (
        combined
        .groupby(["Variant", "Model variant", "split"], as_index=False)
        [["RMSE", "MAE", "R2", "NRMSE_percent", "NMAE_percent"]]
        .mean()
    )

    test_summary = mean_summary[mean_summary["split"] == "test"].copy()
    ref = test_summary[test_summary["Variant"] == "A4"]
    if not ref.empty:
        ref_nrmse = float(ref.iloc[0]["NRMSE_percent"])
        test_summary["Gain_vs_A4_percent"] = 100.0 * (ref_nrmse - test_summary["NRMSE_percent"]) / ref_nrmse
    else:
        test_summary["Gain_vs_A4_percent"] = np.nan

    test_summary.to_csv(Path("./Abalation/ablation_test_summary_with_exp_gate.csv"), index=False)

    # Component table with new exponential gate row.
    comp_path = Path("./Abalation/ablation_component_table.csv")
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
    else:
        comp = pd.DataFrame()

    exp_row = {
        "Variant": VARIANT_ID,
        "Model variant": VARIANT_NAME,
        "Purpose": "Effect of exponential previous-error confidence correction",
        "Selected features": "✓",
        "Prototype routing": "✓",
        "RSC": "✓",
        "BF": "✓",
        "LSTM residual": "✓",
        "Recoverable Hedge": "—",
        "Exponential confidence gate": "✓",
    }

    if not comp.empty:
        if "Exponential confidence gate" not in comp.columns:
            comp["Exponential confidence gate"] = "—"
        comp = comp[comp["Variant"] != VARIANT_ID]
        comp = pd.concat([comp, pd.DataFrame([exp_row])], ignore_index=True)
    else:
        comp = pd.DataFrame([exp_row])

    comp.to_csv(Path("./Abalation/ablation_component_table_with_exp_gate.csv"), index=False)

    table = comp.merge(
        test_summary[["Variant", "RMSE", "MAE", "R2", "NRMSE_percent", "NMAE_percent", "Gain_vs_A4_percent"]],
        on="Variant",
        how="left",
    )
    table.to_csv(Path("./Abalation/ablation_component_metrics_table_with_exp_gate.csv"), index=False)

    print("\n[EXP-GATE TEST SUMMARY]")
    print(test_summary.to_string(index=False))

    print("\n[COMPONENT METRICS WITH EXP-GATE]")
    print(table.to_string(index=False))

    print(f"\n[SAVED] {OUT_ROOT}")


if __name__ == "__main__":
    main()
