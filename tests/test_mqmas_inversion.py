"""Regression checks for constrained population inversion through the plugin API."""

import numpy as np
import pytest
import spectrochempy as scp


@pytest.mark.parametrize("column_scale", [0.1, 1, 10, 1000])
@pytest.mark.parametrize("normalize_columns", [False, True])
def test_local_population_constraint_preserves_physical_units(
    column_scale, normalize_columns
):
    inversion = scp.nmr.mqmas_inversion
    axis = np.arange(3.0)
    spectrum = scp.NDDataset(np.arange(1.0, 10.0).reshape(3, 3))
    spectrum.set_coordset(
        y=scp.Coord(axis, units="ppm"), x=scp.Coord(axis, units="ppm")
    )
    spectrum.mask = np.eye(3, dtype=bool)[::-1]
    spectrum.mask[0, 0] = False
    kernel = inversion.Kernel((axis, axis), axis, axis, column_scale * np.eye(9))
    result = inversion.fit(
        spectrum,
        kernel,
        regularization=0,
        normalize_columns=normalize_columns,
        local_region=((0, 0), (0, 0)),
        local_weight=0.1,
    )
    expected = spectrum.data / (9 * column_scale)
    expected[spectrum.mask] = 0
    expected[0, 0] = 0.1
    np.testing.assert_allclose(result.population.data, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        result.amplitude.data, expected * column_scale, rtol=1e-8, atol=1e-10
    )
    np.testing.assert_array_equal(result.residual.mask, spectrum.mask)
    selected = ~spectrum.mask
    np.testing.assert_allclose(
        result.reconstructed.data[selected],
        (expected * column_scale * 9)[selected],
        rtol=1e-8,
        atol=1e-10,
    )


def _display_result(**extra):
    inversion = scp.nmr.mqmas_inversion
    axis = scp.Coord([0, 1, 2], units="ppm")
    spectrum = scp.NDDataset([1, 2, 1], coordset=[axis], units="mV", mask=[0, 1, 0])
    return inversion.FitResult(
        population=spectrum.copy(),
        amplitude=spectrum.copy(),
        reconstructed=spectrum.copy(),
        residual=spectrum.copy(),
        rms=0.0123456789,
        objective=np.pi,
        **extra,
    )


def test_mqmas_result_html_and_text_keep_values_outputs_and_metadata():
    from copy import deepcopy
    from dataclasses import fields
    from IPython.core.formatters import DisplayFormatter

    result = _display_result()
    before = {
        name: getattr(result, name).copy()
        for name in ("population", "amplitude", "reconstructed", "residual")
    }
    metadata = {name: deepcopy(getattr(result, name).meta) for name in before}
    mime, _ = DisplayFormatter().format(result)
    html, text = mime["text/html"], mime["text/plain"]
    assert "MQMAS inversion" in html and "MQMAS inversion" in text
    assert "1.23457 %" in html and "3.14159" in html
    assert ">MAS RMS / peak<" not in html and ">MAS prediction (" not in html
    assert "RMS reference" in html and "unmasked intensity" in html
    assert "Objective (with regularization)" in html
    assert "Outputs" in html and "Diagnostics" in html and "mV" in html
    assert "array(" not in text and "FitResult(" not in text
    assert "Converged" not in html and "uncertainty" not in html
    assert result.rms == 0.0123456789 and result.objective == np.pi
    assert [field.name for field in fields(result)] == [
        "population",
        "amplitude",
        "reconstructed",
        "residual",
        "rms",
        "objective",
        "mas_reconstructed",
        "mas_residual",
        "mas_rms",
        "mas_gain",
        "mas_baseline",
    ]
    for name, saved in before.items():
        current = getattr(result, name)
        np.testing.assert_array_equal(current.data, saved.data)
        np.testing.assert_array_equal(current.mask, saved.mask)
        np.testing.assert_array_equal(current.x.data, saved.x.data)
        assert current.units == saved.units and current.meta == metadata[name]
        assert current.history_entries == saved.history_entries


@pytest.mark.parametrize("partial", [False, True])
def test_mqmas_result_optional_mas_uses_normalized_scaling(partial):
    spectrum = scp.NDDataset([1, 2, 1], units="V")
    result = _display_result(
        mas_reconstructed=spectrum,
        mas_residual=None if partial else spectrum.copy(),
        mas_rms=None if partial else 0.0054321,
        mas_gain=1.23456789,
        mas_baseline=-0.02,
    )
    html = result._repr_html_()
    assert "MAS RMS / peak" in html
    assert "MAS gain (normalized model)" in html and "1.23457" in html
    assert "MAS baseline / peak" in html and "-2 %" in html
    assert "mas_reconstructed" in html and "mas_residual" in html
    if partial:
        assert "Not reported" in html and "Not produced" in html
    else:
        assert "0.54321 %" in html
    assert result.mas_reconstructed is spectrum
    assert result.mas_gain == 1.23456789 and result.mas_baseline == -0.02


@pytest.mark.parametrize(
    "field", ["rms", "objective", "mas_rms", "mas_gain", "mas_baseline"]
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_mqmas_result_nonfinite_metrics_are_explicit(field, value):
    from dataclasses import replace

    result = replace(_display_result(), **{field: value})
    assert "Unavailable (non-finite)" in result._repr_html_()
    assert "Unavailable (non-finite)" in repr(result)
    assert getattr(result, field) is value


def test_mqmas_result_unknown_units_small_errors_and_escaping(monkeypatch):
    from dataclasses import replace
    from spectrochempy_nmr import mqmas_inversion as inversion

    result = replace(_display_result(), reconstructed=scp.NDDataset([1, 2]), rms=1e-20)
    html = result._repr_html_()
    assert "units not specified" in html and "1e-18 %" in html
    monkeypatch.setattr(
        inversion, "_dataset_summary", lambda output: '<script>"unsafe"</script>'
    )
    html = result._repr_html_()
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_mqmas_fit_rms_matches_unmasked_peak_reference_and_display_is_read_only():
    inversion = scp.nmr.mqmas_inversion
    axis = np.arange(3.0)
    spectrum = scp.NDDataset(np.arange(1.0, 10.0).reshape(3, 3), units="mV")
    spectrum.set_coordset(
        y=scp.Coord(axis, units="ppm"), x=scp.Coord(axis, units="ppm")
    )
    mask = np.zeros((3, 3), dtype=bool)
    mask[-1, -1] = True
    spectrum.mask = mask
    kernel = inversion.Kernel((axis, axis), axis, axis, np.eye(9))
    result = inversion.fit(spectrum, kernel, regularization=0.1)
    selected = ~spectrum.mask
    expected = (
        np.sqrt(np.mean(result.residual.data[selected] ** 2))
        / np.abs(spectrum.data[selected]).max()
    )
    assert result.rms == pytest.approx(expected, rel=1e-12, abs=1e-15)
    references = (
        result.population,
        result.amplitude,
        result.reconstructed,
        result.residual,
    )
    _ = repr(result), result._repr_html_()
    assert references == (
        result.population,
        result.amplitude,
        result.reconstructed,
        result.residual,
    )


def test_mqmas_result_large_finite_fraction_does_not_display_as_infinite():
    from dataclasses import replace

    result = replace(_display_result(), rms=1e307)
    assert "1e+307 × 100 %" in result._repr_html_()
    assert result.rms == 1e307
