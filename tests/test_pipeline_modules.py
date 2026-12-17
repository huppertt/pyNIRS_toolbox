"""Tests for the pipeline modules and the option plumbing in ``pipeline.py``.

Every module in ``pyBrainAnalyzIR.pipelines.modules`` now stores its settings
as :class:`OptionVariable` objects inside an :class:`OptionsDict`.  These tests
check that contract for *all* modules generically, then exercise the pipeline
chaining/option-lookup behaviour used by ``examples/02_PipelineCreation.ipynb``.
"""
from __future__ import annotations

import pytest
import xarray as xr

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.dataclasses.dataset import DataSet  # noqa: E402
from pyBrainAnalyzIR.dataclasses.options_variables import (  # noqa: E402
    OptionsDict,
    OptionVariable,
)
from pyBrainAnalyzIR.testing.simulations import simData  # noqa: E402
from pyBrainAnalyzIR.pipelines.pipeline import cedalion_module  # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.events as events        # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.filters as filters      # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.glm as glm              # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.mixedeffects as mixed   # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.motion_correction as mc  # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.preproccessing as prep  # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.utilities as util      # noqa: E402
import pyBrainAnalyzIR.pipelines.modules.data_masking as masks   # noqa: E402

pytestmark = pytest.mark.requires_cedalion


@pytest.mark.parametrize("dataset_scope", [False, True])
@pytest.mark.parametrize("invalid_amplitude", [-1, 0])
def test_pipeline_replaces_negative_raw_amplitudes_with_nan(
    simulated_recording, dataset_scope, invalid_amplitude
):
    import numpy as np

    recording, _ = simulated_recording
    recording["amp"] = recording["amp"].copy()
    original = recording["amp"].pint.magnitude.copy()
    recording["amp"].pint.magnitude[0, 0, 0] = invalid_amplitude
    expected = recording["amp"].pint.magnitude.copy()
    data = DataSet([recording]) if dataset_scope else recording

    class CheckAmplitudes(cedalion_module):
        def _runlocal(self, rec):
            assert np.isnan(recording["amp"].pint.magnitude[0, 0, 0])
            return rec

    output = CheckAmplitudes().run(data)

    assert output is data
    assert np.isnan(recording["amp"].pint.magnitude[0, 0, 0])
    assert np.array_equal(
        recording["amp"].pint.magnitude[expected > 0], original[expected > 0]
    )


def test_tddr_preserves_missing_samples_without_svd_failure(simulated_recording):
    import numpy as np

    recording, _ = simulated_recording
    data = recording["amp"].copy()
    data.pint.magnitude[0, 0, 0] = np.nan
    recording["od"] = data

    output = mc.TDDR().run(recording)

    assert np.isnan(output["od"].pint.magnitude[0, 0, 0])
    expected_finite = np.ones(data.shape, dtype=bool)
    expected_finite[0, 0, 0] = False
    assert np.array_equal(np.isfinite(output["od"].pint.magnitude), expected_finite)


def test_tddr_keeps_missing_samples_in_separately_named_input(simulated_recording):
    import numpy as np

    recording, _ = simulated_recording
    data = recording["amp"].copy()
    data.pint.magnitude[0, 0, 0] = np.nan
    recording["od"] = data
    step = mc.TDDR()
    step.inputName = "od"
    step.outputName = "corrected"

    step.run(recording)

    assert np.isnan(recording["od"].pint.magnitude[0, 0, 0])
    assert np.isnan(recording["corrected"].pint.magnitude[0, 0, 0])


#: every concrete pipeline module shipped by the package
ALL_MODULES = [
    events.rename_stims,
    events.remove_stims,
    events.keep_stims,
    events.RemoveStimGaps,
    events.RemoveShortStims,
    events.DiscardStims,
    events.KeepStims,
    filters.bandpass_filter,
    filters.pca_filter,
    glm.GLM,
    mixed.MixedEffects,
    mc.splineSG,
    mc.TDDR,
    mc.Wavelet,
    prep.resample,
    prep.intensity_opticaldensity,
    prep.opticaldensity_intensity,
    prep.conc2od,
    prep.mbll,
    prep.TrimBaseline,
    filters.ShortSeparationFilter,
    util.DiscardData,
    util.remove_prior_analysis,
    util.RemoveShortSeparationChannels,
    util.DiscardTypes,
    util.KeepTypes,
    util.RemoveTooLongDistance,
    masks.PeakSpectralPowerMask,
    masks.ScalpCouplingIndexMask,
    masks.SignalToNoiseRatioMask,
    masks.MeanAmplitudeMask,
    masks.SourceDetectorDistanceMask,
    masks.GlobalVarianceTemporalDerivativeMask,
    masks.MotionArtifactDetectionMask,
    masks.MotionMaskRefinement,
    masks.StandardDeviationOutlierMask,
    masks.GradientOutlierMask,
    masks.CombinedOutlierMask,
    masks.BaselineShiftMask,
]

MODULE_IDS = [cls.__name__ for cls in ALL_MODULES]


@pytest.mark.parametrize("dataset_scope", [False, True])
def test_remove_prior_analysis_preserves_acquisition_data(simulated_recording, dataset_scope):
    import copy
    import pandas as pd
    from pyBrainAnalyzIR.dataclasses.statistics import Statistics
    from pyBrainAnalyzIR.sigproc.roi import roi_average

    rec, _ = simulated_recording
    amp = rec["amp"]
    stim = rec.stim.copy()
    geo2d, geo3d = rec.geo2d, rec.geo3d
    rec["od"] = amp.copy()
    rec["stats"] = Statistics()
    rec.aux_ts["sensor"] = amp.copy()
    sensor = rec.aux_ts["sensor"]
    rec.masks["quality"] = xr.ones_like(amp, dtype=bool)
    roi_average(rec, pd.DataFrame({
        "source": amp.source.values[:2], "detector": amp.detector.values[:2],
        "name": ["ROI", "ROI"],
    }))
    data = DataSet([rec]) if dataset_scope else rec
    metadata = copy.deepcopy(rec.meta_data)
    if dataset_scope:
        data.statistics["group"] = Statistics()
    result = util.remove_prior_analysis().run(data)
    assert result is data
    assert list(rec.timeseries) == ["amp"]
    assert rec["amp"] is amp
    assert not rec.masks and not rec.aux_obj
    assert rec.aux_ts["sensor"] is sensor
    assert rec.geo2d is geo2d and rec.geo3d is geo3d
    assert rec.meta_data == metadata
    pd.testing.assert_frame_equal(rec.stim, stim)
    if dataset_scope:
        assert not data.statistics


def test_remove_prior_analysis_validates_dataset_before_mutating(simulated_recording):
    import copy

    rec, _ = simulated_recording
    rec["od"] = rec["amp"].copy()
    missing = copy.deepcopy(rec)
    del missing.timeseries["amp"]
    dataset = DataSet([rec, missing])
    with pytest.raises(ValueError, match="amp in every recording"):
        util.remove_prior_analysis().run(dataset)
    assert "od" in rec.timeseries


@pytest.mark.parametrize("dataset_scope", [False, True])
def test_roi_average_module_accepts_multiple_named_roi_tables(simulated_recording, dataset_scope):
    import numpy as np
    import pandas as pd
    from pyBrainAnalyzIR.pipelines.modules.roi import ROIAverage

    rec, _ = simulated_recording
    source = rec["amp"].source.values
    detector = rec["amp"].detector.values
    tables = {
        "Left ROI": pd.DataFrame({
            "source": source[:2], "detector": detector[:2],
            "weight": [1.0, -1.0], "name": ["Left ROI", "Left ROI"],
        }),
        "Right ROI": pd.DataFrame({
            "source": source[2:4], "detector": detector[2:4],
            "weight": [2.0, 1.0], "name": ["Right ROI", "Right ROI"],
        }),
    }
    module = ROIAverage(roi_tables=tables)
    module.options["weighted"] = False
    assert module.selected_roi_names == ["Left ROI", "Right ROI"]
    assert module.output_names() == ["amp_roi"]
    original_keys = set(rec.timeseries)
    data = DataSet([rec]) if dataset_scope else rec
    assert module.run(data) is data
    assert set(rec.timeseries) - original_keys == {"amp_roi"}
    assert rec["amp_roi"].channel.values.tolist() == ["Left ROI", "Right ROI"]
    assert rec["amp_roi"].attrs["roi_definition"] == "amp_roi"
    expected = (rec["amp"].isel(channel=0) - rec["amp"].isel(channel=1)) / 2
    np.testing.assert_allclose(
        rec["amp_roi"].pint.dequantify().sel(channel="Left ROI"),
        expected.pint.dequantify(),
    )
    assert rec.aux_obj["roi_definitions"]["amp_roi"].region_names == ["Left ROI", "Right ROI"]

    module.outputName = "selected_regions"
    module.set_roi_selection(tables, ["Right ROI"])
    module.run(data)
    assert rec["selected_regions"].channel.values.tolist() == ["Right ROI"]
    assert rec["amp_roi"].channel.values.tolist() == ["Left ROI", "Right ROI"]

    missing_selection = ROIAverage(roi_tables=tables)
    missing_selection.set_roi_selection(tables, [])
    with pytest.raises(ValueError, match="Select at least one"):
        missing_selection.run(rec)

    module.outputName = ""
    with pytest.raises(ValueError, match="output name"):
        module.run(data)


# ---------------------------------------------------------------------------
# generic contract shared by every module
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_module_constructs_and_has_a_name(cls):
    job = cls()
    assert isinstance(job.name, str) and job.name


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_module_declares_advanced_flag(cls):
    job = cls()
    assert "advanced_module" in vars(job)
    assert isinstance(job.advanced_module, bool)
    if cls.__module__.endswith(".data_masking"):
        assert job.advanced_module


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_module_options_is_an_optionsdict(cls):
    job = cls()
    assert isinstance(job.options, OptionsDict)


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_every_option_is_an_option_variable(cls):
    """No module may still hold a bare python value in its options dict."""
    job = cls()
    for key, opt in job.options.options().items():
        assert isinstance(opt, OptionVariable), f"{cls.__name__}.{key} is not typed"


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_every_option_documents_itself(cls):
    """Each option should carry a description and help text for the GUI."""
    job = cls()
    for key, opt in job.options.options().items():
        assert opt.description, f"{cls.__name__}.{key} has no description"
        assert opt.help, f"{cls.__name__}.{key} has no help text"


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_options_start_at_their_defaults(cls):
    job = cls()
    for key, opt in job.options.options().items():
        assert opt.is_default, f"{cls.__name__}.{key} does not start at its default"


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_reading_an_option_gives_a_plain_value(cls):
    """Module bodies use ``self.options['x']`` and need the raw value."""
    job = cls()
    for key in job.options:
        assert not isinstance(job.options[key], OptionVariable)


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_reset_all_options_round_trips(cls):
    """Resetting an untouched module must leave every option at its default."""
    job = cls()
    job.reset_all_options()
    for key, opt in job.options.options().items():
        assert opt.is_default, f"{cls.__name__}.{key} is not at its default"


def test_motion_artifact_mask_module_runs_on_dataset_and_stores_boolean_masks():
    dataset, _truth = simData.simdataset(
        num_files=2, snr=5, random_seed=2026
    )
    module = masks.MotionArtifactDetectionMask()

    returned = module.run(dataset)

    assert returned is dataset
    assert all("motion_artifact_detection" in recording.masks for recording in dataset.dataset)
    for recording in dataset.dataset:
        mask = recording.masks["motion_artifact_detection"]
        assert mask.dtype == bool
        assert mask.dims == ("time", "channel")


def test_motion_correct_pca_combines_recording_quality_masks(monkeypatch):
    recording, _truth = simData.Data(snr=10, random_seed=2026)
    data = recording.timeseries["amp"]
    detected_mask = xr.ones_like(data, dtype=int)
    detected_mask.values[3, 0, 0] = False
    detected_mask.values[4, 1, 0] = False

    stored_mask = xr.ones_like(data.isel(wavelength=0, drop=True), dtype=int)
    stored_mask.values[3, 1] = False
    stored_mask.values[5, 0] = False
    recording.set_mask("existing_quality", stored_mask)

    captured = {}

    def fake_id_motion(*args, **kwargs):
        return detected_mask

    def fake_motion_correct(data, t_inc, n_sv):
        captured.update(tInc=t_inc, nSV=n_sv)
        return data, None, None

    monkeypatch.setattr(mc.quality, "id_motion", fake_id_motion)
    monkeypatch.setattr(mc, "motion_correct_pca", fake_motion_correct)
    module = mc.MotionCorrectPCA()
    module.inputName = "amp"
    module.outputName = "amp"
    module.options["recursive"] = True

    returned = module.run(recording)

    assert returned is recording
    actual_mask = captured["tInc"]
    expected_mask = (
        detected_mask.astype(bool) & stored_mask.broadcast_like(data).astype(bool)
    ).all(dim=("channel", "wavelength"))
    assert actual_mask.dims == ("time",)
    assert actual_mask.dtype == bool
    xr.testing.assert_equal(actual_mask, expected_mask)
    xr.testing.assert_equal(recording.timeseries["amp"], data)


MASK_MODULES = [
    masks.PeakSpectralPowerMask,
    masks.ScalpCouplingIndexMask,
    masks.SignalToNoiseRatioMask,
    masks.MeanAmplitudeMask,
    masks.SourceDetectorDistanceMask,
    masks.GlobalVarianceTemporalDerivativeMask,
    masks.MotionArtifactDetectionMask,
    masks.MotionMaskRefinement,
    masks.StandardDeviationOutlierMask,
    masks.GradientOutlierMask,
    masks.CombinedOutlierMask,
    masks.BaselineShiftMask,
]


@pytest.mark.parametrize("cls", MASK_MODULES, ids=lambda cls: cls.__name__)
def test_quality_mask_module_generates_a_canonical_boolean_mask(cls):
    recording, _truth = simData.Data(snr=10, random_seed=2026)
    module = cls()

    returned = module.run(recording)

    assert returned is recording
    mask = recording.masks[module.mask_key]
    assert mask.dtype == bool
    assert mask.dims == ("time", "channel")
    assert mask.sizes["time"] == recording.timeseries["amp"].sizes["time"]
    assert mask.sizes["channel"] == recording.timeseries["amp"].sizes["channel"]


@pytest.mark.parametrize("cls", ALL_MODULES, ids=MODULE_IDS)
def test_module_help_and_show_do_not_raise(cls, capsys):
    job = cls()
    job.show()
    job.print_options()
    job.help()          # help() prints its output rather than returning it
    out = capsys.readouterr().out
    assert job.name in out


# ---------------------------------------------------------------------------
# specific option semantics
# ---------------------------------------------------------------------------

def test_glm_noise_model_is_restricted():
    job = glm.GLM()
    job.options["noise_model"] = "ar_irls"
    assert job.options["noise_model"] == "ar_irls"
    with pytest.raises(ValueError):
        job.options["noise_model"] = "ar-irls"     # typo used in the examples


def test_glm_ar_order_must_be_a_positive_integer():
    job = glm.GLM()
    job.options["ar_order"] = 16
    assert job.options["ar_order"] == 16
    with pytest.raises(ValueError):
        job.options["ar_order"] = 2.5


def test_resample_rate_must_be_positive():
    job = prep.resample()
    job.options["Fs"] = 4
    assert job.options["Fs"] == 4
    with pytest.raises(ValueError):
        job.options["Fs"] = 0


def test_splinesg_p_is_bounded():
    """``p`` is a smoothing fraction and must stay within [0, 1]."""
    job = mc.splineSG()
    assert "p" in job.options
    job.options["p"] = 0.5
    with pytest.raises(ValueError):
        job.options["p"] = 1.5


def test_events_rename_takes_a_mapping():
    job = events.rename_stims()
    job.options["ListofChanges"] = {"1.0": "control", "2.0": "Tapping/Left"}
    assert job.options["ListofChanges"]["1.0"] == "control"
    with pytest.raises(ValueError):
        job.options["ListofChanges"] = ["not", "a", "mapping"]


def test_events_remove_takes_a_list():
    job = events.remove_stims()
    job.options["ListtoRemove"] = ["start marker"]
    assert job.options["ListtoRemove"] == ["start marker"]


def test_mixedeffects_formula_options():
    job = mixed.MixedEffects()
    job.options["FE_formula"] = "Beta ~ 0 + Condition + Condition:age"
    job.options["robust"] = True
    assert job.options["robust"] is True
    with pytest.raises(ValueError):
        job.options["robust"] = "yes"


# ---------------------------------------------------------------------------
# pipeline chaining and cross-module option lookup
# ---------------------------------------------------------------------------

def build_pipeline():
    """The pipeline used by the ROC example."""
    job = prep.intensity_opticaldensity()
    job = prep.mbll(job)
    job = prep.resample(job)
    job = glm.GLM(job)
    return job


def test_pipeline_chains_previous_jobs():
    job = build_pipeline()
    assert job.name == "GLM Model"
    assert job.previous_job is not None
    assert job.previous_job.name == "Resample"


@pytest.mark.parametrize("alias", ["last", "prev", "previous"])
def test_pipeline_aliases_resolve_in_place_and_restore_after_errors(simulated_recording, alias):
    rec, _ = simulated_recording

    class CopyData(cedalion_module):
        def _runlocal(self, recording):
            recording[self.outputName] = recording[self.inputName].copy()
            return recording

    first = CopyData()
    first.inputName, first.outputName = alias, "processed"
    first.run(rec)
    assert first.inputName == alias
    second = CopyData(first)
    second.inputName = second.outputName = alias
    second.run(rec)
    assert "last" not in rec.timeseries
    assert "prev" not in rec.timeseries
    assert "previous" not in rec.timeseries
    assert second._resolved_output_name == "processed"
    assert second.inputName == second.outputName == alias
    second.inputName = "missing"
    with pytest.raises(KeyError):
        second.run(rec)
    assert second.inputName == "missing"
    assert second.outputName == alias


def test_get_option_searches_the_whole_pipeline():
    """``Fs`` lives on the resample step, not on the GLM tail."""
    job = build_pipeline()
    fs_option = job.get_option("Fs")
    assert isinstance(fs_option, OptionVariable)
    ar_option = job.get_option("ar_order")
    assert isinstance(ar_option, OptionVariable)


def test_get_option_raises_for_unknown_key():
    job = build_pipeline()
    with pytest.raises(KeyError):
        job.get_option("definitely_not_an_option")


def test_get_local_option_only_sees_this_module():
    job = build_pipeline()
    assert job.get_local_option("ar_order") is not None
    with pytest.raises(KeyError):
        job.get_local_option("Fs")


def test_set_all_options_applies_across_the_pipeline():
    job = build_pipeline()
    job.set_all_options({"noise_model": "ar_irls", "Fs": 4, "ar_order": 32})
    assert job.options["noise_model"] == "ar_irls"
    assert job.get_option("Fs").value == 4
    assert job.options["ar_order"] == 32


def test_set_all_options_rejects_invalid_values():
    job = build_pipeline()
    for bad in ({"noise_model": "ar-irls"}, {"Fs": 0}, {"ar_order": 2.5}):
        with pytest.raises(ValueError):
            job.set_all_options(bad)


def test_get_all_options_returns_values():
    job = build_pipeline()
    allopts = job.get_all_options()
    assert isinstance(allopts, dict)
    assert not any(isinstance(v, OptionVariable) for v in allopts.values())


def test_get_all_option_objects_returns_objects():
    job = build_pipeline()
    objects = job.get_all_option_objects()
    assert all(isinstance(v, OptionVariable) for v in objects.values())


def test_pipeline_reset_all_options():
    job = build_pipeline()
    job.set_all_options({"noise_model": "ar_irls", "Fs": 4})
    job.reset_all_options()
    assert job.options["noise_model"] == job.options.option("noise_model").default
    assert job.get_option("Fs").is_default


def test_pipeline_show_prints_each_step(capsys):
    job = build_pipeline()
    job.show()
    out = capsys.readouterr().out
    assert "GLM Model" in out
    assert "Resample" in out
