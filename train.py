"""Training entry point: one W&B run per (horizon, seed) of a config.

    uv run python train.py --config configs/baseline_lstsq.yaml
    uv run python train.py --config configs/baseline_lstsq.yaml --pred-len 96 --no-wandb

Config keys: model, stage, seq_len, pred_lens, seeds, batch_size, plus model
hyperparameters; an optional ``wandb`` block sets entity/project.
"""

from __future__ import annotations

import argparse
import time

from ettfc.data import build_datasets, build_loaders
from ettfc.metrics import evaluate
from ettfc.models.baselines import CLOSED_FORM
from ettfc.tracking import init_run, log_eval, log_forecast_plots
from ettfc.utils import get_device, load_config, set_seed


def run_closed_form(cfg: dict, use_wandb: bool) -> dict:
    data = build_datasets(cfg["seq_len"], cfg["pred_len"])
    loaders = build_loaders(data, batch_size=cfg.get("batch_size", 256), seed=cfg["seed"])
    run = init_run(cfg, enabled=use_wandb)

    t0 = time.perf_counter()
    model = CLOSED_FORM[cfg["model"]]().fit(data.datasets["train"])
    run.summary["train_time_s"] = time.perf_counter() - t0
    run.summary["n_params"] = model.n_params

    results = {}
    for split in ("val", "test"):
        results[split] = evaluate(model, loaders[split])
        log_eval(run, results[split], split, tables=split == "test")
    log_forecast_plots(run, model, data.datasets["test"], data.scaler)
    run.finish()
    return results


def train_neural(cfg: dict, use_wandb: bool) -> dict:
    # TODO (next step, DLinear): model from config, Adam, early stopping on val/mse,
    # per-epoch W&B logging (epoch, train/loss, val/mse, val/mae, lr), gradient
    # clipping, checkpoints incl. the W&B run id, then the same evaluate/log_eval
    # calls as run_closed_form.
    raise NotImplementedError(f"gradient-trained model {cfg['model']!r} not implemented yet")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--pred-len", type=int, nargs="+", help="override pred_lens from the config")
    p.add_argument("--seed", type=int, nargs="+", help="override seeds from the config")
    p.add_argument("--no-wandb", action="store_true", help="do not log to W&B")
    args = p.parse_args()

    base = load_config(args.config)
    pred_lens = args.pred_len or base.pop("pred_lens")
    seeds = args.seed or base.pop("seeds")
    base.pop("pred_lens", None)
    base.pop("seeds", None)
    print(f"device: {get_device()}")

    for T in pred_lens:
        for seed in seeds:
            cfg = {**base, "pred_len": T, "seed": seed}
            set_seed(seed)
            fn = run_closed_form if cfg["model"] in CLOSED_FORM else train_neural
            res = fn(cfg, use_wandb=not args.no_wandb)
            v, t = res["val"], res["test"]
            print(f"{cfg['model']:>8} T={T:<4} seed={seed}  val MSE {v.mse:.3f}  "
                  f"test MSE {t.mse:.3f} MAE {t.mae:.3f}  OT MSE {t.ot_mse:.3f} MAE {t.ot_mae:.3f}  "
                  f"({t.n_windows} test windows)")


if __name__ == "__main__":
    main()
