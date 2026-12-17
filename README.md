# Linear, Recurrent or Attention? Forecasting Transformer Oil Temperature on ETTh1

AAU ML/DL course project. Rene Bierbaumer, Martin Sadjak.
Proposal: [docs/proposal.pdf](docs/proposal.pdf)

Given the last L=96 hours of all 7 ETTh1 variables, forecast the next
T ∈ {96, 192, 336, 720} hours. Models: least-squares baseline, DLinear,
PatchTST, SegRNN (final model), plus an ablation study on SegRNN.

**W&B project:** [W&B Project](https://forge.coreweave.com/profile/aau-mdldl-etth?shareProfileType=copy)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run wandb login
```

## Data

```bash
bash scripts/download_data.sh
```

## Data pipeline (shared by all models)

`src/ettfc/data.py` implements the standard ETTh1 protocol (Zhou et al., 2021):

| Split | Target hours (CSV rows) | Windows per horizon T (L = 96) |
|---|---|---|
| train | 0 – 8,639 | 8,640 − 96 − T + 1 |
| val   | 8,640 – 11,519 | 2,880 − T + 1 |
| test  | 11,520 – 14,399 | 2,880 − T + 1 |

* z-scoring with mean/std of the training rows only; rows 14,400+ are unused.
* Val/test windows may read their 96 input hours from the previous split, but
  every target lies inside its own split.
* Every window is evaluated (`drop_last=False`).
* Metrics (`src/ettfc/metrics.py`): MSE/MAE on standardised data, averaged over
  windows, forecast steps and all 7 variables; additionally OT only.

Check the pipeline invariants and the baseline numbers:

```bash
uv run pytest
```

## Training

One W&B run per (horizon, seed) listed in the config:

```bash
uv run python train.py --config configs/baseline_lstsq.yaml
uv run python train.py --config configs/baseline_mean.yaml
```

`--pred-len 96` / `--seed 1 2` override the config, `--no-wandb` skips logging,
`WANDB_MODE=offline` logs locally.

W&B run layout: `job_type` = stage (baseline / tuning / ablation / final),
`group` = configuration (its seeds are aggregated), `name` = group + seed.

## Results (test, MSE / MAE)

| Model | T=96 | 192 | 336 | 720 | Avg |
|---|---|---|---|---|---|
| Training mean | 1.110 / 0.796 | 1.111 / 0.798 | 1.107 / 0.800 | 1.097 / 0.802 | 1.106 / 0.799 |
| Least squares | 0.381 / 0.393 | 0.432 / 0.424 | 0.475 / 0.451 | 0.500 / 0.497 | 0.447 / 0.441 |

## Reproducing results

_TODO: which command produces which table / figure of the report._

## Repository layout

```
configs/         one YAML per experiment (baseline, models, ablations)
sweeps/          W&B sweep definitions (tuning)
tests/           pipeline invariants + baseline regression test
scripts/         data download and helper scripts
src/ettfc/       data pipeline, models, tracking, utilities
notebooks/       EDA and Colab runner
train.py         training entry point
evaluate.py      evaluation entry point (from saved weights)
docs/            proposal and other documents
```
