"""Closed-form baselines (no gradient descent, no hyperparameters).

* ``MeanBaseline``: always predicts the training mean, i.e. 0 on z-scored data.
* ``LeastSquares``: one linear map R^L -> R^T plus bias, shared by all 7 variables
  (each variable's window is an independent sample), solved with ``np.linalg.lstsq``
  on all training windows. This is the baseline of the proposal (Figure 2).
"""

from __future__ import annotations

import numpy as np
import torch

from ..data import WindowDataset


class MeanBaseline:
    n_params = 0

    def fit(self, train: WindowDataset) -> MeanBaseline:
        self.pred_len = train.pred_len
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros(x.shape[0], self.pred_len, x.shape[2])


class LeastSquares:
    def fit(self, train: WindowDataset) -> LeastSquares:
        X, Y = train.arrays()  # [N, L, C], [N, T, C]
        # Channel independence: every (window, variable) pair is one sample of length L.
        Xc = X.transpose(0, 2, 1).reshape(-1, X.shape[1])  # [N*C, L]
        Yc = Y.transpose(0, 2, 1).reshape(-1, Y.shape[1])  # [N*C, T]
        Xb = np.c_[Xc, np.ones(len(Xc))]  # bias column
        W, *_ = np.linalg.lstsq(Xb, Yc, rcond=None)  # [L+1, T]
        self.weight = torch.as_tensor(W[:-1], dtype=torch.float64)  # [L, T]
        self.bias = torch.as_tensor(W[-1], dtype=torch.float64)  # [T]
        self.n_params = W.size
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.weight.to(x.device), self.bias.to(x.device)
        y = x.double().transpose(1, 2) @ w + b  # [B, C, T]
        return y.transpose(1, 2).to(x.dtype)  # [B, T, C]


CLOSED_FORM = {"mean": MeanBaseline, "lstsq": LeastSquares}
