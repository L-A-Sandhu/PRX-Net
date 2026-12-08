#!/usr/bin/env python3
from __future__ import annotations

import numpy as np


class HedgePreviousErrorGate:
    """
    Recoverable causal multiplicative-weights residual gate.

    Two candidates compete:
        base forecast
        base + residual forecast

    Initial correction strength is 0.5.

    If residual correction is harmful, gamma decreases.
    If residual correction later becomes useful, gamma can recover.
    The recovery is enabled by prior_mix, which softly pulls weights
    back toward the neutral 0.5 prior after each update.
    """

    def __init__(
        self,
        n_regimes: int,
        horizon: int,
        eta: float = 2.0,
        loss_power: float = 1.0,
        error_scale: float = 1.0,
        floor: float = 1e-8,
        prior_mix: float = 0.005,
    ):
        self.n_regimes = int(n_regimes)
        self.horizon = int(horizon)
        self.eta = float(eta)
        self.loss_power = float(loss_power)
        self.error_scale = max(float(error_scale), 1e-8)
        self.floor = float(floor)
        self.prior_mix = float(prior_mix)

        self.w_base = np.ones((self.n_regimes, self.horizon), dtype=np.float64)
        self.w_corr = np.ones((self.n_regimes, self.horizon), dtype=np.float64)

    def alpha_matrix(self) -> np.ndarray:
        denom = self.w_base + self.w_corr + 1e-12
        alpha = self.w_corr / denom
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)

    def _loss(self, err: np.ndarray) -> np.ndarray:
        x = np.abs(err) / self.error_scale
        return np.power(x, self.loss_power).astype(np.float64)

    def update_one(self, y_true, y_base, y_corr_candidate, router_weight):
        loss_base = self._loss(y_true - y_base)
        loss_corr = self._loss(y_true - y_corr_candidate)

        rw = router_weight.astype(np.float64).reshape(-1, 1)

        self.w_base *= np.exp(-self.eta * rw * loss_base.reshape(1, -1))
        self.w_corr *= np.exp(-self.eta * rw * loss_corr.reshape(1, -1))

        self.w_base = np.maximum(self.w_base, self.floor)
        self.w_corr = np.maximum(self.w_corr, self.floor)

        scale = self.w_base + self.w_corr
        self.w_base /= scale
        self.w_corr /= scale

        # Recovery term. This prevents permanent collapse and lets correction
        # regain strength if later examples show lower corrected error.
        rho = np.clip(self.prior_mix, 0.0, 0.5)
        self.w_base = (1.0 - rho) * self.w_base + rho * 0.5
        self.w_corr = (1.0 - rho) * self.w_corr + rho * 0.5

        scale = self.w_base + self.w_corr
        self.w_base /= scale
        self.w_corr /= scale

    def run_sequence(self, y_true, y_base, residual_hat, router_weights):
        n, h = y_true.shape
        if h != self.horizon:
            raise ValueError(f"Horizon mismatch: expected {self.horizon}, got {h}")

        y_final = np.zeros_like(y_base, dtype=np.float32)
        gamma_trace = np.zeros_like(y_base, dtype=np.float32)
        alpha_trace = np.zeros((n, self.n_regimes, self.horizon), dtype=np.float32)

        for i in range(n):
            alpha_i = self.alpha_matrix()
            gamma_i = router_weights[i].astype(np.float32) @ alpha_i

            y_corr_candidate = y_base[i] + residual_hat[i]
            y_final_i = y_base[i] + gamma_i * residual_hat[i]

            y_final[i] = y_final_i.astype(np.float32)
            gamma_trace[i] = gamma_i.astype(np.float32)
            alpha_trace[i] = alpha_i.astype(np.float32)

            self.update_one(
                y_true=y_true[i],
                y_base=y_base[i],
                y_corr_candidate=y_corr_candidate,
                router_weight=router_weights[i],
            )

        return {
            "prediction": y_final,
            "gamma_trace": gamma_trace,
            "alpha_trace": alpha_trace,
            "final_alpha": self.alpha_matrix(),
            "w_base": self.w_base.astype(np.float32),
            "w_corr": self.w_corr.astype(np.float32),
        }
