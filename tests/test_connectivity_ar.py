"""Tests for connectivity AR order selection and sample-rate defaults."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.signal
import scipy.stats
import statsmodels.api as sm
import xarray as xr

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.math import connectivity  # noqa: E402
from pyBrainAnalyzIR.math.innovations import innovations  # noqa: E402
from pyBrainAnalyzIR.pipelines.modules.connectivity import (  # noqa: E402
    _resolve_ar_order,
    hyperscanning,
    resting_state_connectivity,
)

pytestmark = pytest.mark.requires_cedalion


def test_innovations_selects_global_bic_minimum():
    rng = np.random.default_rng(20261125)
    fs, pmax = 4, 32
    hrf_time = np.arange(0.0, 20.0 + 1 / fs, 1 / fs)
    hrf = scipy.stats.gamma.pdf(hrf_time, 6) - scipy.stats.gamma.pdf(hrf_time, 16) / 6
    hrf /= hrf.sum()
    noise = rng.standard_normal((20 * fs + 300 * fs, 2))
    signal = scipy.signal.lfilter(hrf, 1, noise, axis=0)[20 * fs:, 0]
    signal -= signal.mean()

    models = [sm.tsa.AutoReg(signal, lags=order).fit() for order in range(pmax + 1)]
    global_order = min(range(len(models)), key=lambda order: models[order].bic)
    first_rise_order = next(
        (order - 1 for order in range(1, len(models))
         if models[order].bic > models[order - 1].bic),
        pmax,
    )
    assert (first_rise_order, global_order) == (2, 6)

    _, filters = innovations(signal, pmax)
    expected = np.zeros(pmax + 1)
    expected[0] = 1
    expected[1:global_order + 1] = -models[global_order].params[1:]
    np.testing.assert_allclose(filters[0], expected)


def test_compute_connectivity_uses_local_innovations_filter(monkeypatch):
    values = np.arange(80, dtype=float).reshape(20, 2, 2)
    data = xr.DataArray(
        values,
        dims=("time", "channel", "chromo"),
        coords={"time": np.arange(20) / 2, "channel": ["a", "b"], "chromo": ["HbO", "HbR"]},
    )
    calls = []

    def fake_innovations(series, pmax):
        calls.append((series.shape, pmax))
        return series, [np.array([1.0])] * series.shape[1]

    monkeypatch.setattr(connectivity, "innovations", fake_innovations)
    connectivity.compute_connectivity(data, robust=False, AR=3)
    assert calls == [((20, 4), 3)]


def test_connectivity_module_auto_ar_order_tracks_sample_rate():
    fast_data = xr.DataArray(
        np.zeros((20, 2, 1)),
        dims=("time", "channel", "chromo"),
        coords={"time": np.arange(20) / 4, "channel": ["a", "b"], "chromo": ["HbO"]},
    )
    slow_data = fast_data.assign_coords(time=np.arange(20) / 2)
    assert _resolve_ar_order(None, fast_data) == 32
    assert _resolve_ar_order(None, fast_data, slow_data) == 16
    assert _resolve_ar_order(5, fast_data) == 5
    assert _resolve_ar_order(0, fast_data) == 0
    assert resting_state_connectivity().options["AR"] is None
    assert hyperscanning().options["AR"] is None
