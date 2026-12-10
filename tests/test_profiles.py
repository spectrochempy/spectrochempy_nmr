"""Synthetic NMR profiles use the Core kernel and explicit physical metadata."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy_nmr import lorentzian

requires_helper = pytest.mark.skipif(
    not callable(getattr(scp, "complex_lorentzian", None)),
    reason="Requires Core complex_lorentzian capability",
)


def test_public_discovery_and_older_core_capability_message(monkeypatch):
    import spectrochempy_nmr as nmr

    assert "lorentzian" in dir(nmr)
    assert scp.nmr.lorentzian is lorentzian
    monkeypatch.setattr(scp, "complex_lorentzian", None, raising=False)
    with pytest.raises(ImportError, match="Core build providing complex_lorentzian"):
        lorentzian(
            scp.Coord([-1, 0, 1], units="Hz"),
            center=0,
            height=1,
            gamma=1,
            signal_unit="V",
        )


@requires_helper
@pytest.mark.parametrize("unit", ["Hz", "kHz", "ppm"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_delegate_units_masks_and_source_are_preserved(unit, reverse, sign):
    values = np.array([-3.0, -0.5, 0.0, 1.0, 2.8])
    if reverse:
        values = values[::-1]
    coord = scp.Coord(values, units=unit, rounding=False)
    source = scp.NDDataset(
        [9, 8, 7, 6, 5], dims=["y"], coordset=[coord], mask=[0, 1, 0, 0, 0]
    )
    source.meta.example = "original"
    before = source.copy()
    result = scp.nmr.lorentzian(
        source, center=0, height=2, gamma=0.4, signal_unit="V", dispersion_sign=sign
    )
    reference = scp.complex_lorentzian(
        source,
        center=0,
        height=2,
        gamma=0.4,
        axis_unit=unit,
        signal_unit="V",
        dispersion_sign=sign,
    )
    np.testing.assert_array_equal(result.data, reference.data)
    np.testing.assert_array_equal(result.mask, source.mask)
    np.testing.assert_array_equal(result.y.data, source.y.data)
    assert result.y.units == source.y.units and result.units == scp.ur.V
    assert result.dims == ["y"] and np.iscomplexobj(result.data)
    assert result.meta.data_domain == "frequency"
    assert result.meta.isfreq == [True] and result.meta.synthetic
    entry = result.history_entries[-1]
    assert entry["operation"] == "nmr.lorentzian"
    assert entry["parameters"]["dispersion_sign"] == sign
    assert entry["parameters"]["axis_unit"] == str(source.y.units)
    history = deepcopy(result.history_entries)
    result.y.ito(unit)
    result.mask = False
    assert source.meta == before.meta
    assert source.history_entries == before.history_entries
    np.testing.assert_array_equal(source.data, before.data)
    np.testing.assert_array_equal(source.mask, before.mask)
    np.testing.assert_array_equal(source.y.data, before.y.data)
    assert result.history_entries == history


@requires_helper
@pytest.mark.parametrize("mode", ["height", "area"])
def test_signal_unit_from_quantity_without_mutating_quantity(mode):
    coord = scp.Coord([-1.0, 0.0, 1.0], units="kHz", rounding=False)
    intensity = scp.Quantity(2.0, "mV" if mode == "height" else "mV*Hz")
    result = lorentzian(coord, center=0, gamma=0.4, **{mode: intensity})
    expected = scp.complex_lorentzian(
        coord,
        center=0,
        gamma=0.4,
        axis_unit="kHz",
        signal_unit="mV",
        **{mode: intensity},
    )
    np.testing.assert_allclose(result.to("mV").data, expected.data)
    assert intensity.magnitude == 2
    assert intensity.units == scp.ur.Unit("mV" if mode == "height" else "mV*Hz")


@requires_helper
def test_synthetic_zero_reference_supports_phase_rotation_and_estimation():
    axis = scp.Coord.linspace(-400, 623, 1024, units="Hz")
    profile = lorentzian(axis, center=0, fwhm=18, height=1, signal_unit="dimensionless")
    before = profile.data.copy()
    rotated = profile.pk(phc0=37)
    np.testing.assert_allclose(
        rotated.data, before * np.exp(1j * np.deg2rad(37)), rtol=2e-15, atol=1e-16
    )
    result = scp.nmr.autophase(rotated, method="dispa", references=[(380, 421, 1)])
    assert result.estimate.success
    assert result.estimate.p0 == pytest.approx(-37, abs=1e-8)
    np.testing.assert_allclose(result.phased.data, before, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(profile.data, before)
    assert profile.meta.phc0 == [0 * scp.ur.degree]
    assert profile.history_entries[-1]["operation"] == "nmr.lorentzian"


@requires_helper
def test_kernel_is_called_through_public_core_api(monkeypatch):
    kernel = scp.complex_lorentzian
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(scp, "complex_lorentzian", capture)
    axis = scp.Coord([-1, 0, 1], units="Hz")
    lorentzian(axis, center=0, gamma=1, height=1, signal_unit="V")
    assert len(calls) == 1
    assert calls[0]["axis_unit"] == axis.units
    assert calls[0]["dispersion_sign"] == -1


@requires_helper
@pytest.mark.parametrize(
    "grid",
    [
        [-1, 0, 1],
        scp.Coord([-1, 0, 1]),
        scp.Coord([-1, 0, 1], units="s"),
        scp.NDDataset([1, 2, 3], units="Hz"),
        scp.NDDataset([[1, 2], [3, 4]]),
    ],
)
def test_ambiguous_grids_are_refused(grid):
    with pytest.raises((TypeError, ValueError)):
        lorentzian(grid, center=0, gamma=1, height=1, signal_unit="V")


@requires_helper
def test_bare_intensity_requires_explicit_signal_units():
    with pytest.raises(ValueError, match="signal_unit"):
        lorentzian(scp.Coord([-1, 0, 1], units="Hz"), center=0, gamma=1, height=1)
