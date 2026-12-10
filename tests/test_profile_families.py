"""NMR complex profile wrappers share explicit units, phase and provenance."""

import numpy as np
import pytest

import spectrochempy as scp
import spectrochempy_nmr as nmr

CASES = [
    ("gaussian", {"sigma": 0.4}),
    ("voigt", {"sigma": 0.4, "gamma": 0.2}),
    ("pseudovoigt", {"fwhm": 0.8, "gaussian_fraction": 0.35}),
]


def require_helper(family):
    if not callable(getattr(scp, "complex_" + family, None)):
        pytest.skip("Requires matching Core complex_" + family + " capability")


@pytest.mark.parametrize("family,widths", CASES)
def test_public_discovery_and_family_specific_capability_error(
    monkeypatch, family, widths
):
    assert family in dir(nmr)
    helper = getattr(nmr, family)
    assert helper is getattr(scp.nmr, family)
    monkeypatch.setattr(scp, "complex_" + family, None, raising=False)
    with pytest.raises(ImportError, match="Core build providing complex_" + family):
        helper(
            scp.Coord([-1, 0, 1], units="Hz"),
            center=0,
            height=1,
            signal_unit="V",
            **widths,
        )


@pytest.mark.parametrize("family,widths", CASES)
@pytest.mark.parametrize("unit", ["Hz", "kHz", "ppm"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_public_delegation_masks_source_and_phase_reference(
    monkeypatch, family, widths, unit, reverse, sign
):
    require_helper(family)
    values = np.array([-3.0, -0.5, 0, 1, 2.8])
    if reverse:
        values = values[::-1]
    axis = scp.Coord(values, units=unit, rounding=False)
    source = scp.NDDataset(
        [9, 8, 7, 6, 5], dims=["y"], coordset=[axis], mask=[0, 1, 0, 0, 0]
    )
    source.meta.example = "original"
    before = source.copy()
    kernel = getattr(scp, "complex_" + family)
    expected = kernel(
        source,
        center=0,
        height=2,
        axis_unit=unit,
        signal_unit="V",
        dispersion_sign=sign,
        **widths,
    )
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(scp, "complex_" + family, capture)
    result = getattr(nmr, family)(
        source, center=0, height=2, signal_unit="V", dispersion_sign=sign, **widths
    )
    assert len(calls) == 1 and calls[0]["axis_unit"] == axis.units
    np.testing.assert_array_equal(result.data, expected.data)
    np.testing.assert_array_equal(result.mask, before.mask)
    np.testing.assert_array_equal(result.y.data, before.y.data)
    assert result.y.units == axis.units and result.units == scp.ur.V
    assert result.dims == ["y"]
    assert result.meta.synthetic and result.meta.data_domain == "frequency"
    assert result.meta.isfreq == [True] and result.meta.phased == [True]
    assert result.meta.phc0 == [0 * scp.ur.degree]
    entry = result.history_entries[-1]
    assert entry["operation"] == "nmr." + family
    assert entry["parameters"]["dispersion_sign"] == sign
    for name, value in widths.items():
        assert entry["parameters"][name] == value
    result.y._data[0] = 900
    result.mask = False
    np.testing.assert_array_equal(source.y.data, before.y.data)
    np.testing.assert_array_equal(source.mask, before.mask)
    np.testing.assert_array_equal(source.data, before.data)
    assert (
        source.meta == before.meta and source.history_entries == before.history_entries
    )


@pytest.mark.parametrize("family,widths", CASES)
@pytest.mark.parametrize("mode", ["height", "area"])
def test_quantity_intensity_units_and_separate_phase_rotation(family, widths, mode):
    require_helper(family)
    axis = scp.Coord([-1, 0, 1], units="kHz", rounding=False)
    value = scp.Quantity(2, "mV" if mode == "height" else "mV*Hz")
    result = getattr(nmr, family)(axis, center=0, **widths, **{mode: value})
    expected = getattr(scp, "complex_" + family)(
        axis, center=0, axis_unit="kHz", signal_unit="mV", **widths, **{mode: value}
    )
    np.testing.assert_allclose(result.to("mV").data, expected.data)
    before = result.data.copy()
    rotated = result.pk(phc0=30)
    np.testing.assert_allclose(
        rotated.data, before * np.exp(1j * np.pi / 6), rtol=2e-15, atol=1e-16
    )
    np.testing.assert_array_equal(result.data, before)
    assert result.meta.phc0 == [0 * scp.ur.degree]
    assert value.magnitude == 2
    with pytest.raises(ValueError, match="Declare signal_unit"):
        getattr(nmr, family)(axis, center=0, height=1, **widths)


@pytest.mark.parametrize("family,widths", CASES)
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
def test_invalid_or_ambiguous_grid(family, widths, grid):
    require_helper(family)
    with pytest.raises((TypeError, ValueError)):
        getattr(nmr, family)(grid, center=0, height=1, signal_unit="V", **widths)


def test_lorentzian_remains_available_when_another_family_is_missing(monkeypatch):
    require_helper("lorentzian")
    monkeypatch.setattr(scp, "complex_gaussian", None, raising=False)
    axis = scp.Coord([-1, 0, 1], units="Hz")
    result = nmr.lorentzian(axis, center=0, height=1, gamma=1, signal_unit="V")
    assert result.history_entries[-1]["operation"] == "nmr.lorentzian"
    assert (
        result.history_entries[-1]["message"]
        == "Constructed a synthetic complex Lorentzian frequency profile"
    )
