"""Evaluation shared by every model: MSE/MAE on the standardised data.

Errors are accumulated per (forecast step, variable) in float64 over ALL windows,
so the same pass yields the headline numbers (mean over windows, steps and
variables, as in the published ETTh1 results), the OT-only numbers and the
per-variable / per-step breakdown for the error analysis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TARGET_IDX, VARIABLES


@dataclass
class EvalResult:
    n_windows: int
    sq_err: np.ndarray  # [T, 7] summed over windows
    abs_err: np.ndarray  # [T, 7] summed over windows

    @property
    def mse(self) -> float:
        return float(self.sq_err.sum() / self.sq_err.size / self.n_windows)

    @property
    def mae(self) -> float:
        return float(self.abs_err.sum() / self.abs_err.size / self.n_windows)

    @property
    def ot_mse(self) -> float:
        return float(self.sq_err[:, TARGET_IDX].mean() / self.n_windows)

    @property
    def ot_mae(self) -> float:
        return float(self.abs_err[:, TARGET_IDX].mean() / self.n_windows)

    @property
    def mse_per_var(self) -> np.ndarray:
        return self.sq_err.mean(axis=0) / self.n_windows

    @property
    def mse_per_step(self) -> np.ndarray:
        return self.sq_err.mean(axis=1) / self.n_windows

    def summary(self, prefix: str) -> dict[str, float]:
        out = {
            f"{prefix}/mse": self.mse,
            f"{prefix}/mae": self.mae,
            f"{prefix}/ot_mse": self.ot_mse,
            f"{prefix}/ot_mae": self.ot_mae,
            f"{prefix}/n_windows": self.n_windows,
        }
        out.update({f"{prefix}/mse_{v}": float(m) for v, m in zip(VARIABLES, self.mse_per_var)})
        return out


@torch.no_grad()
def evaluate(
    predict: Callable[[torch.Tensor], torch.Tensor],
    loader: DataLoader,
    device: torch.device | str = "cpu",
) -> EvalResult:
    """Run ``predict(x [B, L, 7]) -> y_hat [B, T, 7]`` over every window of ``loader``."""
    sq = ab = None
    n = 0
    for x, y in loader:
        y_hat = predict(x.to(device)).detach().to("cpu", torch.float64)
        y = y.to(torch.float64)
        if y_hat.shape != y.shape:
            raise ValueError(f"prediction shape {tuple(y_hat.shape)} != target shape {tuple(y.shape)}")
        err = y_hat - y
        bsq, bab = (err**2).sum(0).numpy(), err.abs().sum(0).numpy()
        sq = bsq if sq is None else sq + bsq
        ab = bab if ab is None else ab + bab
        n += len(y)
    if n != len(loader.dataset):
        raise RuntimeError(f"evaluated {n} of {len(loader.dataset)} windows")
    return EvalResult(n_windows=n, sq_err=sq, abs_err=ab)
