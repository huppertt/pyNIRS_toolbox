"""Reproducibility tests for simulation random seeds."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("cedalion")

import pyBrainAnalyzIR.testing.simulations.simData as simdata  # noqa: E402
import pyBrainAnalyzIR.testing.simulations.simEvents as simevents  # noqa: E402

pytestmark = pytest.mark.requires_cedalion


def test_event_designs_are_reproducible():
    blocked_a = simevents.blocked_stim_design(
        ncond=2, randomize_order=True, random_seed=13
    )
    blocked_b = simevents.blocked_stim_design(
        ncond=2, randomize_order=True, random_seed=13
    )
    random_a = simevents.rand_stim_design(ncond=2, random_seed=13)
    random_b = simevents.rand_stim_design(ncond=2, random_seed=13)

    assert blocked_a.equals(blocked_b)
    assert random_a.equals(random_b)


def test_ar_noise_and_data_are_reproducible():
    time = np.arange(1, 301) * 0.1
    noise_a = simdata.ARnoise(t=time, random_seed=19)
    noise_b = simdata.ARnoise(t=time, random_seed=19)
    np.testing.assert_array_equal(noise_a["amp"].pint.magnitude, noise_b["amp"].pint.magnitude)

    stim = simevents.rand_stim_design(t=time, ncond=1, random_seed=2)
    data_a, truth_a = simdata.Data(
        noise=simdata.ARnoise(t=time, random_seed=19),
        stim=stim.copy(),
        modifiers=[simdata.simMotionArtifact],
        random_seed=23,
    )
    data_b, truth_b = simdata.Data(
        noise=simdata.ARnoise(t=time, random_seed=19),
        stim=stim.copy(),
        modifiers=[simdata.simMotionArtifact],
        random_seed=23,
    )
    np.testing.assert_array_equal(data_a["amp"].pint.magnitude, data_b["amp"].pint.magnitude)
    np.testing.assert_array_equal(truth_a.pint.magnitude, truth_b.pint.magnitude)


def test_motion_simulator_handles_negative_randomized_spike_amplitude(monkeypatch):
    import xarray as xr

    class FixedRng:
        def integers(self, low, high, size):
            return np.full(size, 300, dtype=int)

        def standard_normal(self, size):
            if size == 2:
                return np.array([-5., 0.])
            return np.ones(size)

        def random(self, size=None):
            return np.full(size, .5) if size is not None else .5

    monkeypatch.setattr(simdata, "get_rng", lambda seed: FixedRng())
    time = np.arange(610) / 10
    data = 100 + np.sin(time[:, None, None]) * np.ones((1, 1, 2))
    data = xr.DataArray(data, dims=("time", "channel", "wavelength"),
                        coords={"time": time, "channel": ["c"], "wavelength": [760, 850]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = simdata.simMotionArtifact(data, spikes_per_minute=1, shifts_per_minute=0)
    assert np.isfinite(out).all()
    assert (out > 0).all()


@pytest.mark.parametrize("seed", [3, 4, 19, 29])
def test_task_simulation_ar_order_search_does_not_hit_the_cap(seed, monkeypatch):
    import cedalion.math.ar_model as ar_model

    orders = []
    original = ar_model.ar_filter

    def ar_filter(data, pmax):
        orders.append(pmax)
        return original(data, pmax=pmax)

    monkeypatch.setattr(ar_model, "ar_filter", ar_filter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simdata.Data(snr=5, random_seed=seed)
    assert orders == [40]
    assert not [w for w in caught if "pmax was reached" in str(w.message)]


def test_task_simulation_ar_order_limit_respects_short_recordings(monkeypatch):
    import pandas as pd
    import cedalion.math.ar_model as ar_model

    orders = []
    original = ar_model.ar_filter

    def ar_filter(data, pmax):
        orders.append(pmax)
        return original(data, pmax=pmax)

    monkeypatch.setattr(ar_model, "ar_filter", ar_filter)
    noise = simdata.ARnoise(t=np.arange(60) * 0.1, random_seed=19)
    stim = pd.DataFrame({"onset": [1.], "duration": [1.], "value": [1.], "trial_type": ["A"]})
    recording, _ = simdata.Data(noise=noise, stim=stim, random_seed=3)
    assert orders == [29]
    assert np.isfinite(recording["amp"]).all()


def test_connectivity_simulations_are_reproducible():
    noise = simdata.ARnoise(t=np.arange(1, 301) * 0.1, random_seed=31)
    rec_a, truth_a = simdata.connectivity(
        noise=noise, pmax=2, random_seed=37
    )
    rec_b, truth_b = simdata.connectivity(
        noise=noise, pmax=2, random_seed=37
    )
    np.testing.assert_array_equal(rec_a["amp"].pint.magnitude, rec_b["amp"].pint.magnitude)
    np.testing.assert_array_equal(truth_a.pint.magnitude, truth_b.pint.magnitude)

    shortsep_a, shortsep_truth_a = simdata.connectivity_shortsep(
        sigma=0, t=np.arange(300) * 0.1, random_seed=41
    )
    shortsep_b, shortsep_truth_b = simdata.connectivity_shortsep(
        sigma=0, t=np.arange(300) * 0.1, random_seed=41
    )
    np.testing.assert_array_equal(
        shortsep_a["amp"].pint.magnitude, shortsep_b["amp"].pint.magnitude
    )
    np.testing.assert_array_equal(
        shortsep_truth_a.pint.magnitude, shortsep_truth_b.pint.magnitude
    )


def test_simdataset_is_reproducible_with_distinct_recordings():
    dataset_a, _ = simdata.simdataset(num_files=2, random_seed=29)
    dataset_b, _ = simdata.simdataset(num_files=2, random_seed=29)

    assert len(dataset_a.dataset) == len(dataset_b.dataset) == 2
    for rec_a, rec_b in zip(dataset_a.dataset, dataset_b.dataset):
        np.testing.assert_array_equal(rec_a["amp"].pint.magnitude, rec_b["amp"].pint.magnitude)

    first = dataset_a.dataset[0]
    second = dataset_a.dataset[1]
    assert not np.array_equal(first["amp"].pint.magnitude, second["amp"].pint.magnitude)


def test_registered3d_places_the_default_probe_on_the_forehead():
    import cedalion
    from pyBrainAnalyzIR.vis.geo2d_registration import template_1005
    from pyBrainAnalyzIR.vis.plot_nirs_inline import probe_views_available

    plain, _ = simdata.Data(snr=5, random_seed=3)
    rec, _ = simdata.Data(snr=5, random_seed=3, registered3D=True)

    np.testing.assert_allclose(rec["amp"].pint.magnitude, plain["amp"].pint.magnitude)
    np.testing.assert_allclose(plain.geo3d.pint.magnitude[:, 2], 0)
    assert not probe_views_available(plain)
    assert probe_views_available(rec)

    points = {str(label): xyz for label, xyz in zip(rec.geo3d.label.values,
                                                    rec.geo3d.pint.to("mm").pint.dequantify().values)}
    assert {"Nz", "LPA", "RPA"} <= set(points)
    head = template_1005()
    midpoint = (points["D4"] + points["D5"]) / 2
    # The anchor 1 cm below the D4/D5 midpoint lies on Fpz; the sources (2D "up") point toward Cz.
    assert abs(np.linalg.norm(midpoint - head["Fpz"]) - 10) < 2
    assert midpoint[2] > head["Fpz"][2] and abs(midpoint[0]) < 2
    assert points["S5"][2] > midpoint[2]
    assert points["S1"][0] < -40 and points["S9"][0] > 40
    assert np.allclose(points["S1"][1:], points["S9"][1:], atol=3)

    distances = cedalion.nirs.channel_distances(rec["amp"], rec.geo3d).pint.to("mm").pint.magnitude
    assert np.all((distances > 25) & (distances < 36))

    dset, _ = simdata.simdataset(num_files=2, snr=5, random_seed=4, registered3D=True)
    np.testing.assert_allclose(dset.dataset[0].geo3d.pint.magnitude, rec.geo3d.pint.magnitude)
