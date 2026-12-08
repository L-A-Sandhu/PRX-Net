#!/usr/bin/env python3
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np


ActivationName = Literal["tanh", "relu", "sigmoid", "sin", "gelu", "tribas"]
SkipMode = Literal["plain", "sc", "rsc"]


def activation_fn(x: np.ndarray, name: ActivationName) -> np.ndarray:
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    if name == "sin":
        return np.sin(x)
    if name == "gelu":
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))
    if name == "tribas":
        return np.maximum(0.0, 1.0 - np.abs(x))
    raise ValueError(f"Unknown activation: {name}")


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X, np.ones((X.shape[0], 1), dtype=X.dtype)], axis=1)


def solve_ridge(
    Z: np.ndarray,
    Y: np.ndarray,
    ridge: float,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    Z = Z.astype(np.float64)
    Y = Y.astype(np.float64)

    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        w = np.clip(w, 0.0, None)
        if np.sum(w) <= 1e-12:
            w = np.ones_like(w)
        w = w / (np.mean(w) + 1e-12)
        sw = np.sqrt(w)[:, None]
        Z = Z * sw
        Y = Y * sw

    d = Z.shape[1]
    A = Z.T @ Z
    A.flat[:: d + 1] += ridge
    B = Z.T @ Y

    try:
        beta = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(A) @ B

    return beta.astype(np.float32)


@dataclass
class LayerPack:
    W: np.ndarray
    beta: np.ndarray
    input_dim: int
    skip_indices: list[int]


class PaperEDRVFLRegressor:
    """
    Paper-faithful edRVFL-SC/RSC-BF regressor.

    Key differences from dRVFL:
        each hidden layer has its own output beta;
        each layer produces its own prediction;
        final regression output is median/mean over layer predictions.

    D_l = [A_l, H_l], where A_l contains the direct link and selected
    skip inputs. The layer output beta_l is solved independently.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        n_layers: int = 6,
        hidden_dim: int = 128,
        ridge: float = 1.0,
        activation: ActivationName = "sigmoid",
        input_scale: float = 0.5,
        boosting_factor: float = 1.0,
        skip_mode: SkipMode = "rsc",
        aggregation: Literal["median", "mean"] = "median",
        seed: int = 42,
    ) -> None:
        if n_layers < 3:
            raise ValueError("edRVFL must use at least 3 layers in this implementation.")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.ridge = float(ridge)
        self.activation = activation
        self.input_scale = float(input_scale)
        self.boosting_factor = float(boosting_factor)
        self.skip_mode = skip_mode
        self.aggregation = aggregation
        self.seed = int(seed)

        self.layers_: list[LayerPack] = []
        self.random_skip_plan_: list[list[int]] = []

    def _boost_scale(self, layer_idx: int) -> float:
        # layer_idx is zero-based. Paper uses stronger lower-layer boosting and
        # layer-dependent scaling for deeper layers.
        if layer_idx == 0:
            return self.boosting_factor
        return self.boosting_factor / max(self.n_layers - layer_idx, 1)

    def _make_next_A(
        self,
        A1: np.ndarray,
        H_store: list[np.ndarray],
        next_layer_idx: int,
        skip_indices: Optional[list[int]] = None,
    ) -> tuple[np.ndarray, list[int]]:
        """
        Build A_l for the next hidden layer.

        For SC:
            A_{l+1} = [A1, H_l] for early layers
            A_{l+1} = [A1, H_l, H_{l-2}] for later layers

        For RSC:
            A_{l+1} = [A1, H_l, randomly selected previous hidden states]
        """
        last_H = H_store[-1]

        if self.skip_mode == "plain":
            return np.concatenate([A1, last_H], axis=1), []

        if self.skip_mode == "sc":
            if len(H_store) >= 3:
                return np.concatenate([A1, last_H, H_store[-3]], axis=1), [len(H_store) - 3]
            return np.concatenate([A1, last_H], axis=1), []

        if self.skip_mode == "rsc":
            if skip_indices is None:
                rng = np.random.default_rng(self.seed + 1000 + next_layer_idx)
                available = list(range(max(0, len(H_store) - 1)))
                if available:
                    n_take = int(rng.integers(1, min(3, len(available)) + 1))
                    skip_indices = sorted(rng.choice(available, size=n_take, replace=False).tolist())
                else:
                    skip_indices = []

            parts = [A1, last_H] + [H_store[j] for j in skip_indices]
            return np.concatenate(parts, axis=1), skip_indices

        raise ValueError(f"Unknown skip_mode: {self.skip_mode}")

    def _forward_train(self, X: np.ndarray, Y: np.ndarray, sample_weight: Optional[np.ndarray]):
        rng = np.random.default_rng(self.seed)
        A1 = add_bias(X.astype(np.float32))
        A = A1
        H_store: list[np.ndarray] = []
        self.layers_.clear()
        self.random_skip_plan_.clear()

        for layer_idx in range(self.n_layers):
            input_dim = A.shape[1]
            W = rng.normal(
                0.0,
                self.input_scale / np.sqrt(max(input_dim, 1)),
                size=(input_dim, self.hidden_dim),
            ).astype(np.float32)

            H = activation_fn(A @ W, self.activation).astype(np.float32)
            H = (H * self._boost_scale(layer_idx)).astype(np.float32)

            D = np.concatenate([A, H], axis=1).astype(np.float32)
            beta = solve_ridge(D, Y, ridge=self.ridge, sample_weight=sample_weight)

            H_store.append(H)

            if layer_idx < self.n_layers - 1:
                A_next, skip_indices = self._make_next_A(A1, H_store, layer_idx + 1)
            else:
                skip_indices = []

            self.layers_.append(
                LayerPack(
                    W=W,
                    beta=beta,
                    input_dim=input_dim,
                    skip_indices=skip_indices,
                )
            )
            self.random_skip_plan_.append(skip_indices)

            if layer_idx < self.n_layers - 1:
                A = A_next

    def _layer_predictions(self, X: np.ndarray) -> np.ndarray:
        if not self.layers_:
            raise RuntimeError("Model must be fitted before prediction.")

        A1 = add_bias(X.astype(np.float32))
        A = A1
        H_store: list[np.ndarray] = []
        preds = []

        for layer_idx, layer in enumerate(self.layers_):
            if A.shape[1] != layer.input_dim:
                raise RuntimeError(
                    f"Layer {layer_idx} input dimension mismatch. "
                    f"Expected {layer.input_dim}, got {A.shape[1]}"
                )

            H = activation_fn(A @ layer.W, self.activation).astype(np.float32)
            H = (H * self._boost_scale(layer_idx)).astype(np.float32)

            D = np.concatenate([A, H], axis=1).astype(np.float32)
            preds.append((D @ layer.beta).astype(np.float32))
            H_store.append(H)

            if layer_idx < self.n_layers - 1:
                A, _ = self._make_next_A(
                    A1,
                    H_store,
                    layer_idx + 1,
                    skip_indices=layer.skip_indices,
                )

        return np.stack(preds, axis=1).astype(np.float32)  # [N, L, H]

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "PaperEDRVFLRegressor":
        self._forward_train(X.astype(np.float32), Y.astype(np.float32), sample_weight)
        return self

    def predict_layers(self, X: np.ndarray) -> np.ndarray:
        return self._layer_predictions(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        P = self.predict_layers(X)
        if self.aggregation == "median":
            return np.median(P, axis=1).astype(np.float32)
        if self.aggregation == "mean":
            return np.mean(P, axis=1).astype(np.float32)
        raise ValueError(f"Unknown aggregation: {self.aggregation}")


class SoftKMeansRouter:
    def __init__(
        self,
        n_prototypes: int = 6,
        top_k: int = 2,
        temperature: float = 1.0,
        max_iter: int = 80,
        seed: int = 42,
    ) -> None:
        self.n_prototypes = int(n_prototypes)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.centers_: Optional[np.ndarray] = None
        self.inertia_history_: list[float] = []

    @staticmethod
    def _squared_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
        X2 = np.sum(X**2, axis=1, keepdims=True)
        C2 = np.sum(C**2, axis=1, keepdims=True).T
        return np.maximum(X2 + C2 - 2.0 * X @ C.T, 0.0).astype(np.float32)

    def _init_centers(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        centers = [X[rng.integers(0, n)]]

        for _ in range(1, self.n_prototypes):
            dist2 = self._squared_distances(X, np.stack(centers)).min(axis=1)
            probs = dist2 / (dist2.sum() + 1e-12)
            centers.append(X[rng.choice(n, p=probs)])

        return np.stack(centers).astype(np.float32)

    def fit(self, X: np.ndarray) -> "SoftKMeansRouter":
        X = X.astype(np.float32)
        centers = self._init_centers(X)
        rng = np.random.default_rng(self.seed + 99)

        for _ in range(self.max_iter):
            D = self._squared_distances(X, centers)
            labels = D.argmin(axis=1)
            self.inertia_history_.append(float(np.mean(np.min(D, axis=1))))

            new_centers = centers.copy()
            for k in range(self.n_prototypes):
                mask = labels == k
                if np.any(mask):
                    new_centers[k] = X[mask].mean(axis=0)
                else:
                    new_centers[k] = X[rng.integers(0, X.shape[0])]

            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers.astype(np.float32)
            if shift < 1e-5:
                break

        self.centers_ = centers
        return self

    def distances(self, X: np.ndarray) -> np.ndarray:
        if self.centers_ is None:
            raise RuntimeError("Router must be fitted first.")
        return self._squared_distances(X.astype(np.float32), self.centers_)

    def predict_weights(self, X: np.ndarray) -> np.ndarray:
        D = self.distances(X)
        tau = max(self.temperature, 1e-6)
        logits = -D / tau
        logits = logits - logits.max(axis=1, keepdims=True)
        W = np.exp(logits)
        W = W / (W.sum(axis=1, keepdims=True) + 1e-12)

        if self.top_k < self.n_prototypes:
            idx = np.argpartition(W, -self.top_k, axis=1)[:, -self.top_k:]
            mask = np.zeros_like(W)
            rows = np.arange(W.shape[0])[:, None]
            mask[rows, idx] = 1.0
            W = W * mask
            W = W / (W.sum(axis=1, keepdims=True) + 1e-12)

        return W.astype(np.float32)

    def entropy(self, X: np.ndarray) -> np.ndarray:
        W = self.predict_weights(X)
        return (-np.sum(W * np.log(W + 1e-12), axis=1)).astype(np.float32)


class PRREDRVFL:
    """
    Prototype-routed paper-faithful edRVFL-RSC-BF.

    Each global/local expert is now an edRVFL block with:
        L >= 3 hidden layers;
        one output head per layer;
        median layer aggregation;
        direct links;
        BF;
        skip or random skip connections.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        n_prototypes: int = 4,
        top_k: int = 2,
        n_layers: int = 6,
        hidden_dim: int = 128,
        ridge: float = 1.0,
        activation: ActivationName = "sigmoid",
        input_scale: float = 0.5,
        boosting_factor: float = 1.0,
        router_temperature: float = 1.0,
        router_max_iter: int = 80,
        global_weight: float = 0.25,
        skip_mode: SkipMode = "rsc",
        aggregation: Literal["median", "mean"] = "median",
        seed: int = 42,
    ) -> None:
        if n_layers < 3:
            raise ValueError("PRR-edRVFL now requires n_layers >= 3.")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.n_prototypes = int(n_prototypes)
        self.top_k = int(top_k)
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.ridge = float(ridge)
        self.activation = activation
        self.input_scale = float(input_scale)
        self.boosting_factor = float(boosting_factor)
        self.router_temperature = float(router_temperature)
        self.router_max_iter = int(router_max_iter)
        self.global_weight = float(global_weight)
        self.skip_mode = skip_mode
        self.aggregation = aggregation
        self.seed = int(seed)

        self.router = SoftKMeansRouter(
            n_prototypes=self.n_prototypes,
            top_k=self.top_k,
            temperature=self.router_temperature,
            max_iter=self.router_max_iter,
            seed=self.seed,
        )
        self.global_expert: Optional[PaperEDRVFLRegressor] = None
        self.local_experts: list[PaperEDRVFLRegressor] = []

    def _new_expert(self, seed: int) -> PaperEDRVFLRegressor:
        return PaperEDRVFLRegressor(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            n_layers=self.n_layers,
            hidden_dim=self.hidden_dim,
            ridge=self.ridge,
            activation=self.activation,
            input_scale=self.input_scale,
            boosting_factor=self.boosting_factor,
            skip_mode=self.skip_mode,
            aggregation=self.aggregation,
            seed=seed,
        )

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "PRREDRVFL":
        X = X.astype(np.float32)
        Y = Y.astype(np.float32)

        self.router.fit(X)
        W_route = self.router.predict_weights(X)

        self.global_expert = self._new_expert(self.seed + 10_000).fit(X, Y)

        self.local_experts.clear()
        for k in range(self.n_prototypes):
            sample_weight = W_route[:, k]
            if sample_weight.sum() < 1e-8:
                sample_weight = np.ones_like(sample_weight)

            expert = self._new_expert(self.seed + 100 * (k + 1))
            expert.fit(X, Y, sample_weight=sample_weight)
            self.local_experts.append(expert)

        return self

    def predict_components(self, X: np.ndarray) -> dict:
        if self.global_expert is None or not self.local_experts:
            raise RuntimeError("PRREDRVFL must be fitted before prediction.")

        X = X.astype(np.float32)
        route_w = self.router.predict_weights(X)

        local_preds = np.stack([e.predict(X) for e in self.local_experts], axis=1)
        local_mix = np.sum(local_preds * route_w[:, :, None], axis=1)

        global_pred = self.global_expert.predict(X)

        gw = np.clip(self.global_weight, 0.0, 1.0)
        pred = gw * global_pred + (1.0 - gw) * local_mix

        return {
            "prediction": pred.astype(np.float32),
            "global_prediction": global_pred.astype(np.float32),
            "local_mixture_prediction": local_mix.astype(np.float32),
            "local_expert_predictions": local_preds.astype(np.float32),
            "router_weights": route_w.astype(np.float32),
            "expert_variance": np.var(local_preds, axis=1).astype(np.float32),
            "router_entropy": self.router.entropy(X).astype(np.float32),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["prediction"]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "PRREDRVFL":
        with open(path, "rb") as f:
            return pickle.load(f)
