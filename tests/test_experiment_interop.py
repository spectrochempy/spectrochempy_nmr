"""Normalized Experiment processing is independent of source identity."""

import numpy as np
import pytest
import spectrochempy as scp

from spectrochempy_nmr import from_interop, reference_interop_1d
from spectrochempy_nmr.experiment import Experiment
from test_interop_conversion import _normalized


def _fid(sign=-1):
    size = 32
    source = _normalized(
        np.exp(2j * np.pi * np.arange(size) / 8), axis_values=np.arange(size) / 2000
    )
    source.normalization_profile = "arbitrary-producer-profile"
    source.acquisition.update(
        {
            "observation_frequency_mhz": 125.0,
            "nucleus": "13C",
            "frequency_axis": {
                "schema": "normalized-frequency-axis-v1",
                "bin_sign": sign,
                "reference_frequency_mhz": 125.0,
                "reference_enabled": None,
                "offsets_hz": {"primary": 50.0, "secondary": 250.0},
            },
        }
    )
    return from_interop(source)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("origin", [None, "agilent", "topspin", "other"])
def test_origin_profile_and_raw_fields_do_not_select_processing(sign, origin):
    source = _fid(sign)
    if origin is not None:
        source.origin = origin
    source.meta.origin = origin
    source.meta.normalization_profile = origin
    source.meta.source_metadata = {
        "procpar": {"refpos": {"values": ["n"]}},
        "sw_h": -99,
    }
    experiment = Experiment(source)
    assert experiment.source_kind == "fid"
    assert experiment.domains == ("time",)
    result = experiment.process(reference="primary")
    expected = (50 + sign * (np.arange(32) - 16) * 2000 / 32) / 125
    np.testing.assert_allclose(
        result.data, np.fft.fftshift(np.fft.fft(source.data)), rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(result.x.data, expected, atol=1e-12)
    assert Experiment(result).source_kind == "processed_1d"
    assert result.meta.nmr_processing["scp_processing"]["requested"] == {
        "reference": "primary"
    }
    assert source.meta.data_domain == "time"
    assert source.meta.get("frequency_reference") is None


def test_full_processing_matches_explicit_core_chain_and_persists(tmp_path):
    source = _fid()
    result = Experiment(source).process(
        apodization="em",
        lb=2,
        size=64,
        phase="manual",
        phc0=30,
        phc1=0,
        reference="secondary",
    )
    manual = source.em(lb=2 * scp.ur.Hz).zf_size(size=64).fft()
    manual = Experiment(manual).process(phase="manual", phc0=30, phc1=0)
    manual = reference_interop_1d(manual, reference="secondary")
    np.testing.assert_allclose(result.data, manual.data)
    np.testing.assert_allclose(result.x.data, manual.x.data)
    path = tmp_path / "experiment.scp"
    result.write(path, confirm=False)
    restored = scp.read(path)
    np.testing.assert_array_equal(restored.data, result.data)
    assert Experiment(restored).is_frequency_domain
    np.testing.assert_array_equal(Experiment(restored).process().data, result.data)
    assert restored.meta.frequency_reference == result.meta.frequency_reference


def test_default_stays_in_hz_without_reference_descriptor():
    source = _fid()
    source.meta.acquisition.pop("frequency_axis")
    result = Experiment(source).process()
    assert result.x.units == scp.ur.Hz
    assert result.meta.get("frequency_reference") is None
    assert result.meta.nmr_processing["scp_processing"]["applied"] == {"fft": True}


@pytest.mark.parametrize("invalid", ["index", "irregular", "mask", "width"])
def test_invalid_normalized_time_grid_refuses_without_source_mutation(invalid):
    source = _fid()
    if invalid == "index":
        source.set_coordset(scp.Coord(np.arange(32)))
    elif invalid == "irregular":
        values = source.x.data.copy()
        values[5] += 0.0001
        source.set_coordset(scp.Coord(values, units="s", sigdigits=15))
    elif invalid == "mask":
        source.mask = np.arange(32) == 5
    else:
        source.meta.acquisition["spectral_width_hz"] = 1000
    before = source.data.copy()
    with pytest.raises(ValueError):
        Experiment(source).process()
    np.testing.assert_array_equal(source.data, before)
    assert source.meta.data_domain == "time"


def test_unsupported_interop_structure_never_falls_back_to_vendor():
    source = _fid()
    source.meta.origin = "topspin"
    source.meta.interop_physical_dimensions = ("F1", "F2")
    with pytest.raises(ValueError, match="structure"):
        Experiment(source)


@pytest.mark.parametrize("width", [np.int64(2000), np.float32(2000), np.float64(2000)])
def test_normalized_numpy_width_scalars_remain_usable(width):
    source = _fid()
    source.meta.acquisition["spectral_width_hz"] = width
    result = Experiment(source).process(reference="primary")
    assert result.x.units == scp.ur.ppm


@pytest.mark.parametrize("display", [False, True])
def test_direct_fft_uses_sample_spacing_after_decimation(display):
    source = _fid()
    if display:
        source.meta.acquisition["fft_display_axis"] = {
            "grid": "inclusive-endpoints",
            "direction": "decreasing",
            "center_hz": 0.0,
            "spectral_width_hz": 2100.0,
            "reference_frequency_mhz": 125.0,
        }
        bins = np.fft.fftshift(np.fft.fftfreq(source.size, d=1 / 2100))
        np.testing.assert_allclose(source.fft(ppm=False).x.data, -bins, atol=1e-10)
    source = source[::2]
    spectrum = source.fft()

    expected = np.fft.fftshift(np.fft.fftfreq(source.size, d=0.001))
    assert spectrum.x.units == scp.ur.Hz
    np.testing.assert_allclose(spectrum.x.data, expected, atol=1e-9)
    with pytest.raises(ValueError, match="complete ascending centered FFT grid"):
        reference_interop_1d(spectrum, reference="primary")


def test_fid_preparation_rejects_stale_grid_and_wrong_operation_order():
    source = _fid()
    source.meta.acquisition["fid_preparation"] = {
        "schema": "fid-preparation-v1",
        "complex_convention": "centered-negative-exponent-dft",
        "sample_count": source.size,
        "digital_filter": {"state": "not-required"},
        "scan_gain": {"state": "available", "divisor": 2.0},
    }
    with pytest.raises(ValueError, match="original calibrated time grid"):
        Experiment(source[::2]).prepare_fid(normalize_scan_gain=True)
    prepared = Experiment(source).prepare_fid(
        digital_filter="time", normalize_scan_gain=True
    )
    np.testing.assert_array_equal(prepared.data, source.data / 2)
    assert not prepared.meta.acquisition["digital_filter"]["applied"]
    again = Experiment(prepared).prepare_fid(
        digital_filter="time", normalize_scan_gain=True
    )
    np.testing.assert_array_equal(again.data, prepared.data)
    with pytest.raises(ValueError, match="preparation order"):
        Experiment(prepared).prepare_fid(remove_dc_offset=True)
    assert "scan_gain" not in source.meta.acquisition


def test_qf_display_rejects_repeated_coordinates_after_fft_resize():
    from spectrochempy_nmr.processing.fft_postprocess import (
        _apply_interop_fft_presentation,
    )

    bins = np.arange(4, dtype=float) - 2
    dataset = scp.NDDataset(np.ones((2, 4)), dims=["y", "x"])
    dataset.set_coordset(x=scp.Coord(bins, units="Hz"))
    descriptor = {
        "physical_axis": "F2",
        "spectral_width_hz": 4.0,
        "fft_display_axis": {
            "grid": "inclusive-endpoints",
            "direction": "decreasing",
            "center_hz": -9.99999999999e17,
            "spectral_width_hz": 256.0,
            "reference_frequency_mhz": 1.0,
        },
    }
    with pytest.raises(ValueError, match="unrepresentable interop FFT display grid"):
        _apply_interop_fft_presentation(
            dataset, "x", ppm=False, physical=False, acquisition=descriptor
        )


@pytest.mark.parametrize("delay", [2.25, 3.625])
@pytest.mark.parametrize("size", [32, 64])
def test_qsim_pknl_uses_the_fractional_delay_on_the_final_fft_grid(delay, size):
    source = _fid()
    source.meta.normalization_profile = "bruker-fid-1d-complex-v1"
    source.meta.aq_mod = [1]
    source.meta.nmr_processing = {
        "vendor_profile": {
            "parameters": {"SI": 64, "SW_p": 2000, "SF": 125, "OFFSET": 10}
        }
    }
    acquisition = source.meta.acquisition
    acquisition["storage_points"] = source.size
    acquisition["acquired_points"] = 30
    acquisition["digital_filter"] = {"applied": False}
    acquisition["fid_preparation"] = {
        "schema": "fid-preparation-v1",
        "complex_convention": "centered-negative-exponent-dft",
        "sample_count": source.size,
        "digital_filter": {"state": "available", "group_delay_points": delay},
    }
    original = source.data.copy()
    spectrum = Experiment(source).process(
        digital_filter="pknl", size=size if size == 32 else None
    )

    bins = np.arange(size) / size
    expected = np.fft.fftshift(np.fft.fft(original[:30], n=size))
    expected *= (-1) ** (1 - round(delay)) * np.exp(2j * np.pi * delay * bins)
    np.testing.assert_allclose(spectrum.data, expected, atol=1e-12)
    np.testing.assert_allclose(spectrum.x.data, 10 - 16 * bins, atol=1e-12)
    assert spectrum.x.units == scp.ur.ppm
    trace = spectrum.meta.nmr_processing["scp_processing"]
    assert trace["requested"]["digital_filter"] == "pknl"
    assert trace["applied"]["digital_filter"] == {
        "method": "pknl",
        "requested": True,
        "applied": True,
        "group_delay_points": delay,
        "fft_size": size,
    }
    np.testing.assert_array_equal(source.data, original)
    assert not source.meta.acquisition["digital_filter"]["applied"]
    source.meta.nmr_processing["vendor_profile"]["parameters"]["SW_p"] = 1000
    with pytest.raises(
        ValueError, match="SW_p to match the acquisition spectral width"
    ):
        Experiment(source).process(digital_filter="pknl", size=size)
    with pytest.raises(ValueError, match="raw Bruker QSIM"):
        Experiment(spectrum).process(digital_filter="pknl")

    source.meta.acquisition["digital_filter"] = {"applied": True}
    with pytest.raises(ValueError, match="already applied"):
        Experiment(source).process(digital_filter="pknl")


def _tppi_fid():
    from copy import copy

    from spectrochempy_nmr.processing.fft_validation import _require_fft_prevalidation

    try:
        _require_fft_prevalidation()
    except NotImplementedError as exc:
        pytest.skip(str(exc))

    source = _normalized(
        np.arange(32).reshape(4, 8) + 1j * np.arange(32, 64).reshape(4, 8)
    )
    first = copy(source.axes[0])
    first.unit = source.axes[0].unit = "s"
    first.values = np.arange(4) / 1000
    source.axes[0].values = np.arange(8) / 2000
    source.axes = (first, *source.axes)
    source.physical_dimensions = source.dimensions = ("F1", "F2")
    source.domains = ("time", "time")
    source.quadrature_mode = "tppi-stored-2d"
    source.encoding = ("tppi", "complex")
    source.branch_order = ("complex",)
    source.acquisition = {"spectral_widths_hz": (1000, 2000)}
    return from_interop(source)


def test_tppi_uses_quadrature_instead_of_vendor_profile_or_experiment(
    monkeypatch, tmp_path
):
    from nmrglue import interop

    source = _tppi_fid()
    expected = Experiment(source).process()
    assert Experiment(source).encoding == ("TPPI", "QSIM")
    assert not Experiment(source)._supports_qf_fft
    saved = tmp_path / "tppi.scp"
    source.write(saved)
    source = scp.read(saved)

    def forbidden(*args, **kwargs):
        pytest.fail("The processing kernel must not decode input files")

    monkeypatch.setattr(interop, "read", forbidden)
    monkeypatch.setattr(interop, "normalize", forbidden)
    for identity in ("COSY", "HSQC", "NOESY", "unknown"):
        source.origin = identity
        source.meta.normalization_profile = identity
        source.meta.provenance = {"vendor": identity}
        source.meta.source_metadata = {"experiment": identity}
        source.meta.pulprog = identity
        actual = Experiment(source).process()
        np.testing.assert_array_equal(actual.data, expected.data)
        np.testing.assert_array_equal(actual.y.data, expected.y.data)
        np.testing.assert_array_equal(actual.x.data, expected.x.data)


def test_tppi_profile_name_cannot_enable_an_unsupported_quadrature():
    source = _tppi_fid()
    source.meta.quadrature_mode = "f2-traces-stored-2d"
    source.meta.encoding = ["UNVALIDATED:F1", "DIRECT:QSIM"]
    source.meta.normalization_profile = "agilent-tppi-2d-v1"
    experiment = Experiment(source)
    assert not experiment._supports_tppi_fft
    assert not experiment._supports_qf_fft
    before = source.data.copy()
    with pytest.raises(NotImplementedError):
        experiment.process()
    np.testing.assert_array_equal(source.data, before)


def test_tppi_physical_and_index_time_presentations_match():
    source = _tppi_fid()
    expected = Experiment(source).process()
    source.y = scp.Coord(np.arange(source.shape[0]), rounding=False)
    actual = Experiment(source).process()
    np.testing.assert_array_equal(actual.data, expected.data)
    np.testing.assert_array_equal(actual.y.data, expected.y.data)


@pytest.mark.parametrize("invalid", ["grid", "count"])
def test_tppi_inconsistent_physical_acquisition_refuses_before_processing(invalid):
    source = _tppi_fid()
    if invalid == "grid":
        source.y = scp.Coord(
            np.arange(source.shape[0]) / 900, units="s", rounding=False
        )
    else:
        source.meta.acquisition["physical_indirect_increments"] = source.shape[0] + 1
    before = source.copy()
    with pytest.raises(ValueError, match="acquisition grids"):
        Experiment(source).process()
    np.testing.assert_array_equal(source.data, before.data)
    np.testing.assert_array_equal(source.y.data, before.y.data)


def test_tppi_point_anchors_preserve_components_and_reject_conflicting_references():
    source = _tppi_fid()
    expected = Experiment(source).process()
    refs = {
        role: {"reference_frequency_mhz": 100.0, "point_index": 1, "ppm": 8.0}
        for role in ("F1", "F2")
    }
    result = Experiment(source).process(reference=refs)
    np.testing.assert_array_equal(result.data, expected.data)
    for dim in ("y", "x"):
        assert result.coordset[dim].data[1] == 8.0
    with pytest.raises(ValueError, match="not both"):
        Experiment(source).process(reference=refs, tppi_reference=((100, 8), (400, 4)))
    with pytest.raises(ValueError, match="F1 and F2"):
        Experiment(source).process(reference={"F1": refs["F1"]})


@pytest.mark.parametrize(
    "descriptor",
    [
        "unknown",
        {"applied": False, "group_delay_points": 0j},
        {"applied": False},
        {"applied": False, "group_delay_points": 1},
        {"applied": False, "group_delay_points": True},
        {"applied": False, "group_delay_points": float("nan")},
        {"applied": True, "group_delay_points": 0},
    ],
)
def test_tppi_declared_digital_filter_cannot_be_silently_ignored(descriptor):
    source = _tppi_fid()
    source.meta.acquisition["digital_filter"] = descriptor
    before = source.data.copy()
    with pytest.raises(ValueError, match="digital-filter delay"):
        Experiment(source).process()
    np.testing.assert_array_equal(source.data, before)


def test_tppi_explicit_zero_delay_preserves_fft():
    source = _tppi_fid()
    expected = Experiment(source).process()
    source.meta.acquisition["digital_filter"] = {
        "applied": False,
        "group_delay_points": 0.0,
    }
    np.testing.assert_array_equal(Experiment(source).process().data, expected.data)


@pytest.mark.parametrize(
    "descriptor",
    [
        None,
        "unknown",
        {"applied": False},
        {"applied": False, "group_delay_points": True},
        {"applied": False, "group_delay_points": 0j},
        {"applied": True, "group_delay_points": 0},
    ],
)
def test_explicit_unfiltered_tppi_refuses_missing_or_corrected_filter(descriptor):
    source = _tppi_fid()
    source.meta.acquisition["digital_filter"] = descriptor
    with pytest.raises(ValueError, match="known unapplied digital-filter delay"):
        Experiment(source).process(digital_filter="none")


def test_explicit_unfiltered_tppi_preserves_values_and_trace():
    source = _tppi_fid()
    expected = Experiment(source).process()
    source.meta.acquisition["digital_filter"] = {
        "applied": False,
        "group_delay_points": 1.5,
    }
    result = Experiment(source).process(digital_filter="none")
    np.testing.assert_array_equal(result.data, expected.data)
    trace = result.meta.nmr_processing["scp_processing"]
    assert trace["requested"]["digital_filter"] == "none"
    assert trace["applied"]["digital_filter"] == {
        "applied": False,
        "group_delay_points": 1.5,
        "method": "none",
    }
    assert not source.meta.acquisition["digital_filter"]["applied"]
