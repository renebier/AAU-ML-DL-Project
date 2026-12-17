"""Invariants of the shared data pipeline and the evaluation.

Run: uv run pytest
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ettfc.data import (
    BORDERS,
    DEFAULT_DATA_PATH,
    TARGET_IDX,
    VARIABLES,
    build_datasets,
    build_loaders,
    load_raw,
)
from ettfc.metrics import evaluate
from ettfc.models.baselines import LeastSquares, MeanBaseline

pytestmark = pytest.mark.skipif(not DEFAULT_DATA_PATH.exists(), reason="run scripts/download_data.sh first")

L = 96
HORIZONS = [96, 192, 336, 720]


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module", params=HORIZONS)
def data(request):
    return build_datasets(L, request.param)


def test_raw_data(raw):
    assert raw.shape == (17420, 7)
    assert VARIABLES[TARGET_IDX] == "OT"
    assert BORDERS == {"train": (0, 8640), "val": (8640, 11520), "test": (11520, 14400)}


def test_scaler_uses_train_rows_only(raw, data):
    train = raw[:8640]
    np.testing.assert_allclose(data.scaler.mean, train.mean(0))
    np.testing.assert_allclose(data.scaler.std, train.std(0))
    # Fitting on more rows would change the statistics, so this really detects leakage.
    assert not np.allclose(data.scaler.mean, raw[:14400].mean(0))


def test_window_counts(data):
    T = data.pred_len
    ds = data.datasets
    assert len(ds["train"]) == 8640 - L - T + 1
    assert len(ds["val"]) == 2880 - T + 1
    assert len(ds["test"]) == 2880 - T + 1


def test_windows_align_with_csv_rows(raw, data):
    """x is the L hours right before y; targets of each split stay inside its borders."""
    z = data.scaler.transform(raw)
    T = data.pred_len
    for split, ds in data.datasets.items():
        start, end = BORDERS[split]
        for i in (0, len(ds) // 2, len(ds) - 1):
            x, y = ds[i]
            r = ds.offset + i  # CSV row of the first input hour
            np.testing.assert_allclose(x.numpy(), z[r : r + L], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(y.numpy(), z[r + L : r + L + T], rtol=1e-5, atol=1e-5)
        first_target = ds.offset + L
        last_target = ds.offset + len(ds) - 1 + L + T - 1
        # val/test borrow L input hours from the previous split; train has nothing before it.
        expected_first = start + L if split == "train" else start
        assert first_target == expected_first, f"{split}: first target at row {first_target}"
        assert last_target == end - 1, f"{split}: the last target hour must be used"
    with pytest.raises(IndexError):
        data.datasets["test"][len(data.datasets["test"])]


def test_arrays_match_items(data):
    ds = data.datasets["val"]
    X, Y = ds.arrays()
    assert X.shape == (len(ds), L, 7) and Y.shape == (len(ds), data.pred_len, 7)
    for i in (0, len(ds) - 1):
        x, y = ds[i]
        np.testing.assert_allclose(X[i], x.numpy(), rtol=1e-6)
        np.testing.assert_allclose(Y[i], y.numpy(), rtol=1e-6)


def test_loaders_cover_every_window(data):
    loaders = build_loaders(data, batch_size=64, seed=0)
    for split, loader in loaders.items():
        assert sum(len(x) for x, _ in loader) == len(data.datasets[split])
    assert loaders["train"].drop_last is False and loaders["test"].drop_last is False


def test_train_shuffle_is_seeded_and_eval_is_ordered(data):
    def first_batch(seed, split):
        return next(iter(build_loaders(data, batch_size=8, seed=seed)[split]))[0]

    assert torch.equal(first_batch(1, "train"), first_batch(1, "train"))
    assert not torch.equal(first_batch(1, "train"), first_batch(2, "train"))
    assert torch.equal(first_batch(1, "test")[0], data.datasets["test"][0][0])


def test_evaluate_matches_direct_computation():
    data = build_datasets(L, 96)
    model = LeastSquares().fit(data.datasets["train"])
    X, Y = data.datasets["test"].arrays()
    pred = model(torch.as_tensor(X)).numpy()
    err = pred - Y
    res = evaluate(model, build_loaders(data, batch_size=100)["test"])  # 2785 % 100 != 0
    assert res.n_windows == len(X)
    assert res.mse == pytest.approx((err**2).mean(), rel=1e-6)
    assert res.mae == pytest.approx(np.abs(err).mean(), rel=1e-6)
    assert res.ot_mse == pytest.approx((err[..., TARGET_IDX] ** 2).mean(), rel=1e-6)


# Values from the proposal (Table 1 and Section 2.3), computed with its standalone NumPy code.
PROPOSAL_LSTSQ = {96: (0.381, 0.393), 192: (0.432, 0.424), 336: (0.475, 0.451), 720: (0.500, 0.497)}


def test_reproduces_proposal_baselines():
    lstsq, mean, ot = {}, {}, {}
    for T in HORIZONS:
        data = build_datasets(L, T)
        test = build_loaders(data, batch_size=512)["test"]
        r = evaluate(LeastSquares().fit(data.datasets["train"]), test)
        lstsq[T], ot[T] = (r.mse, r.mae), (r.ot_mse, r.ot_mae)
        m = evaluate(MeanBaseline().fit(data.datasets["train"]), test)
        mean[T] = (m.mse, m.mae)
    for T, (mse, mae) in PROPOSAL_LSTSQ.items():
        assert lstsq[T] == pytest.approx((mse, mae), abs=5e-4)
    avg = lambda d, k: np.mean([v[k] for v in d.values()])  # noqa: E731
    assert (avg(lstsq, 0), avg(lstsq, 1)) == pytest.approx((0.447, 0.441), abs=5e-4)
    assert (avg(mean, 0), avg(mean, 1)) == pytest.approx((1.106, 0.799), abs=5e-4)
    assert (avg(ot, 0), avg(ot, 1)) == pytest.approx((0.169, 0.315), abs=5e-4)
