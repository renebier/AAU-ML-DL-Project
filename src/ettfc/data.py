"""Shared data pipeline for all models (baseline, DLinear, PatchTST, SegRNN).

Protocol (Zhou et al., 2021; identical to the official Informer/DLinear/PatchTST code):

* ETTh1, all 7 variables in CSV order (OT is the last one, index 6).
* Chronological 12/4/4-month split of the first 14,400 hours; rows 14,400+ are unused.
* z-scoring with mean/std of the TRAINING rows only.
* Validation and test segments start ``seq_len`` hours before their border, so
  their first window may read inputs from the previous split. Targets never do:
  every target of a split lies inside that split's own border.
* Every window is used (no dropped last batch): a segment of length n gives
  ``n - seq_len - pred_len + 1`` windows, e.g. 2,880 - T + 1 test windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

VARIABLES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET = "OT"
TARGET_IDX = VARIABLES.index(TARGET)

HOURS_PER_MONTH = 30 * 24
TRAIN_END = 12 * HOURS_PER_MONTH  # 8,640
VAL_END = TRAIN_END + 4 * HOURS_PER_MONTH  # 11,520
TEST_END = VAL_END + 4 * HOURS_PER_MONTH  # 14,400

# Target borders [start, end) of each split, in rows of the CSV.
BORDERS = {"train": (0, TRAIN_END), "val": (TRAIN_END, VAL_END), "test": (VAL_END, TEST_END)}
SPLITS = tuple(BORDERS)

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "ETTh1.csv"


def load_raw(path: str | Path = DEFAULT_DATA_PATH) -> np.ndarray:
    """Load ETTh1 as a float64 array of shape [hours, 7] (date column dropped)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `bash scripts/download_data.sh` first")
    df = pd.read_csv(path)
    if list(df.columns) != ["date", *VARIABLES]:
        raise ValueError(f"unexpected columns in {path}: {list(df.columns)}")
    if df[VARIABLES].isna().any().any():
        raise ValueError(f"{path} contains missing values")
    if len(df) < TEST_END:
        raise ValueError(f"{path} has {len(df)} rows, need at least {TEST_END}")
    return df[VARIABLES].to_numpy(dtype=np.float64)


@dataclass
class StandardScaler:
    """Per-variable z-scoring, fitted on the training rows only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, train: np.ndarray) -> StandardScaler:
        return cls(mean=train.mean(axis=0), std=train.std(axis=0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean


def segment_bounds(split: str, seq_len: int) -> tuple[int, int]:
    """Rows [start, end) a split's windows are cut from (inputs included)."""
    start, end = BORDERS[split]
    return (start if split == "train" else start - seq_len), end


class WindowDataset(Dataset):
    """Sliding windows over one split: item i -> (x [seq_len, 7], y [pred_len, 7]).

    ``offset`` is the CSV row of the segment's first hour, so window i reads
    inputs from rows [offset + i, offset + i + seq_len) and targets from the
    following ``pred_len`` rows.
    """

    def __init__(self, segment: np.ndarray, seq_len: int, pred_len: int, offset: int = 0):
        self.data = torch.as_tensor(segment, dtype=torch.float32)
        self.seq_len, self.pred_len, self.offset = seq_len, pred_len, offset
        self.n_windows = len(segment) - seq_len - pred_len + 1
        if self.n_windows <= 0:
            raise ValueError(f"segment of {len(segment)} rows too short for L={seq_len}, T={pred_len}")

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= i < self.n_windows:
            raise IndexError(i)
        s = i + self.seq_len
        return self.data[i:s], self.data[s : s + self.pred_len]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """All windows at once as float64 arrays X [N, L, 7], Y [N, T, 7] (for closed-form models)."""
        d = self.data.numpy().astype(np.float64)
        n, L, T = self.n_windows, self.seq_len, self.pred_len
        win = np.lib.stride_tricks.sliding_window_view(d, L + T, axis=0)[:n]  # [N, 7, L+T]
        win = win.transpose(0, 2, 1)  # [N, L+T, 7]
        return win[:, :L].copy(), win[:, L:].copy()


@dataclass
class ETTData:
    scaler: StandardScaler
    datasets: dict[str, WindowDataset]
    seq_len: int
    pred_len: int


def build_datasets(
    seq_len: int = 96,
    pred_len: int = 96,
    path: str | Path = DEFAULT_DATA_PATH,
) -> ETTData:
    """Split, z-score and window ETTh1.

    The z-scoring is part of the evaluation protocol (all published numbers are on
    standardised data), so it is not switchable. The proposal's "no input
    normalisation" ablation concerns SegRNN's in-model last-value subtraction.
    """
    raw = load_raw(path)
    scaler = StandardScaler.fit(raw[slice(*BORDERS["train"])])
    series = scaler.transform(raw)
    datasets = {}
    for split in SPLITS:
        lo, hi = segment_bounds(split, seq_len)
        datasets[split] = WindowDataset(series[lo:hi], seq_len, pred_len, offset=lo)
    return ETTData(scaler=scaler, datasets=datasets, seq_len=seq_len, pred_len=pred_len)


def eval_loader(dataset: WindowDataset, batch_size: int = 256) -> DataLoader:
    """Ordered loader over every window of a split, for evaluation (including the train split)."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)


def build_loaders(
    data: ETTData, batch_size: int = 32, seed: int = 0, num_workers: int = 0
) -> dict[str, DataLoader]:
    """Train windows are shuffled (seeded); val/test keep order. No split drops its last batch."""
    loaders = {}
    for split, ds in data.datasets.items():
        train = split == "train"
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=train,
            drop_last=False,
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed) if train else None,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
