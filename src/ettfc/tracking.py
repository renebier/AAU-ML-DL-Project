"""All Weights & Biases logging lives here.

Run layout (so the W&B UI aggregates seeds into mean ± std automatically):

* ``job_type`` = stage: baseline | tuning | ablation | final
* ``group``    = one configuration across its seeds, e.g. ``segrnn_T336_w12``
* ``name``     = group + seed, e.g. ``segrnn_T336_w12_s1``
* ``tags``     = model, horizon, stage and any extra tags from the config

Entity/project come from the config's ``wandb`` block, else from the
WANDB_ENTITY / WANDB_PROJECT environment variables, else the defaults below.
Set WANDB_MODE=offline to log locally (sync later with ``wandb sync``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import wandb  # noqa: E402

from .data import TARGET_IDX, VARIABLES, StandardScaler, WindowDataset  # noqa: E402
from .metrics import EvalResult  # noqa: E402

DEFAULT_ENTITY = "aau-mdldl-etth"
DEFAULT_PROJECT = "etth1-forecasting"
STAGES = ("baseline", "tuning", "ablation", "final")


def run_identity(cfg: dict[str, Any]) -> tuple[str, str, list[str]]:
    """(group, name, tags) for a flat run config with model, pred_len, seed, stage."""
    model, T, seed, stage = cfg["model"], cfg["pred_len"], cfg["seed"], cfg["stage"]
    group = cfg.get("group") or f"{model}_T{T}" + (f"_{cfg['variant']}" if cfg.get("variant") else "")
    tags = [model, f"T{T}", stage, *cfg.get("tags", [])]
    return group, f"{group}_s{seed}", tags


def init_run(cfg: dict[str, Any], enabled: bool = True):
    """Start a W&B run for one (configuration, horizon, seed). ``cfg`` is logged in full."""
    if cfg["stage"] not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {cfg['stage']!r}")
    wb = cfg.get("wandb", {})
    group, name, tags = run_identity(cfg)
    run = wandb.init(
        entity=wb.get("entity") or os.environ.get("WANDB_ENTITY") or DEFAULT_ENTITY,
        project=wb.get("project") or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT,
        job_type=cfg["stage"],
        group=group,
        name=name,
        tags=tags,
        config={k: v for k, v in cfg.items() if k != "wandb"},
        mode=None if enabled else "disabled",
        reinit="finish_previous",
    )
    # Per-epoch curves use "epoch" as x-axis; best validation score shows in the runs table.
    run.define_metric("epoch")
    for pattern in ("train/*", "val/*", "lr"):
        run.define_metric(pattern, step_metric="epoch")
    run.define_metric("val/mse", summary="min")
    return run


def log_eval(run, result: EvalResult, prefix: str, tables: bool = False) -> None:
    """Final metrics of a split go to the run summary; optionally the error-analysis tables."""
    run.summary.update(result.summary(prefix))
    if not tables:
        return
    steps = wandb.Table(
        columns=["step", "mse", "mse_OT"],
        data=[[t + 1, float(m), float(o)] for t, (m, o) in enumerate(
            zip(result.mse_per_step, result.sq_err[:, TARGET_IDX] / result.n_windows))],
    )
    variables = wandb.Table(
        columns=["variable", "mse", "mae"],
        data=[[v, float(m), float(a)] for v, m, a in zip(
            VARIABLES, result.mse_per_var, result.abs_err.mean(axis=0) / result.n_windows)],
    )
    run.log({
        f"{prefix}/error_per_step": steps,
        f"{prefix}/error_per_variable": variables,
        f"{prefix}/mse_per_step_plot": wandb.plot.line(steps, "step", "mse", title=f"{prefix} MSE per forecast step"),
    })


def log_split_comparison(run, results: dict[str, EvalResult]) -> None:
    """Final train/val/test metrics side by side: a table plus bar-chart panels.

    The per-split values also stay in the run summary (via ``log_eval``), which is
    what the project's runs table and cross-run panels use.
    """
    table = wandb.Table(
        columns=["split", "mse", "mae", "ot_mse", "ot_mae", "n_windows"],
        data=[[s, r.mse, r.mae, r.ot_mse, r.ot_mae, r.n_windows] for s, r in results.items()],
    )
    run.log({
        "splits/metrics": table,
        "splits/mse": wandb.plot.bar(table, "split", "mse", title="MSE by split (all variables)"),
        "splits/mae": wandb.plot.bar(table, "split", "mae", title="MAE by split (all variables)"),
        "splits/ot_mse": wandb.plot.bar(table, "split", "ot_mse", title="MSE by split (OT only)"),
    })


@torch.no_grad()
def log_forecast_plots(
    run,
    predict: Callable[[torch.Tensor], torch.Tensor],
    dataset: WindowDataset,
    scaler: StandardScaler,
    n: int = 4,
    device: torch.device | str = "cpu",
    key: str = "test/forecasts",
) -> None:
    """Plot OT (in °C) for ``n`` evenly spaced windows: input, ground truth and forecast."""
    idx = np.linspace(0, len(dataset) - 1, n).astype(int)
    x = torch.stack([dataset[i][0] for i in idx])
    y = torch.stack([dataset[i][1] for i in idx])
    y_hat = predict(x.to(device)).cpu()
    to_c = lambda z: z.numpy()[..., TARGET_IDX] * scaler.std[TARGET_IDX] + scaler.mean[TARGET_IDX]  # noqa: E731
    xc, yc, pc = to_c(x), to_c(y), to_c(y_hat)
    L, T = x.shape[1], y.shape[1]
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.2 * n), sharex=True)
    for ax, i, xi, yi, pi in zip(np.atleast_1d(axes), idx, xc, yc, pc):
        ax.plot(range(L), xi, color="0.4", lw=1, label="input")
        ax.plot(range(L, L + T), yi, color="C0", lw=1, label="truth")
        ax.plot(range(L, L + T), pi, color="C3", lw=1, label="forecast")
        ax.axvline(L, color="0.7", lw=0.8)
        ax.set_ylabel("OT [°C]")
        ax.set_title(f"test window {i} (starts at CSV row {dataset.offset + i})", fontsize=9)
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8, ncol=3)
    np.atleast_1d(axes)[-1].set_xlabel("hour")
    fig.tight_layout()
    run.log({key: wandb.Image(fig)})
    plt.close(fig)
