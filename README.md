# Linear, Recurrent or Attention? Forecasting Transformer Oil Temperature on ETTh1

AAU ML/DL course project. Rene Bierbaumer, Martin Sadjak.
Proposal: [docs/proposal.pdf](docs/proposal.pdf)

Given the last L=96 hours of all 7 ETTh1 variables, forecast the next
T ∈ {96, 192, 336, 720} hours. Models: least-squares baseline, DLinear,
PatchTST, SegRNN (final model), plus an ablation study on SegRNN.

**W&B project:** _TODO: add public link_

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

## Training

_TODO_

## Reproducing results

_TODO: which command produces which table / figure of the report._

## Repository layout

```
configs/         one YAML per experiment (baseline, models, ablations)
sweeps/          W&B sweep definitions (tuning)
scripts/         data download and helper scripts
src/ettfc/       data pipeline, models, tracking, utilities
notebooks/       EDA and Colab runner
train.py         training entry point
evaluate.py      evaluation entry point (from saved weights)
docs/            proposal and other documents
```
