"""Notebook summaries preserve diffusion measurements and their meaning."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, replace

import numpy as np
import pytest
from IPython.core.formatters import DisplayFormatter

import spectrochempy as scp


@pytest.fixture(params=[False, True], ids=["descending-ppm", "ascending-ppm"])
def results(request):
    b = np.linspace(0, 8e10, 12)
    ppm = np.linspace(4, 0, 41)
    data = 5 * np.exp(-b[:, None] * 2e-11) * np.exp(-(((ppm - 2) / 0.3) ** 2))
    if request.param:
        b, ppm, data = b[::-1], ppm[::-1], data[::-1, ::-1]
    source = scp.NDDataset(
        data,
        coordset=[
            scp.Coord(b, units="s/m^2", rounding=False),
            scp.Coord(ppm, units="ppm"),
        ],
        units="count",
    )
    before = source.copy()
    workflow = scp.nmr.Diffusion(source, b=source.y)
    fit = workflow.fit(region=(1, 3))
    dosy = workflow.dosy(region=(1, 3), D=(1e-12, 2e-10), points=16)
    return fit, dosy, source, before


def _same_tree(actual, expected):
    if isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key in expected:
            _same_tree(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _same_tree(left, right)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def _same_dataset(actual, expected):
    assert actual.dims == expected.dims
    assert actual.units == expected.units
    np.testing.assert_array_equal(actual.data, expected.data)
    np.testing.assert_array_equal(actual.mask, expected.mask)
    for dim in expected.dims:
        np.testing.assert_array_equal(actual.coord(dim).data, expected.coord(dim).data)
        assert actual.coord(dim).units == expected.coord(dim).units
    _same_tree(actual.meta.to_dict(), expected.meta.to_dict())
    assert actual.history_entries == expected.history_entries


def test_native_mime_units_and_no_mutation(results):
    fit, dosy, source, before = results
    quantities = (fit.D, fit.I0, fit.rmse)
    precise = tuple(float(value.magnitude) for value in quantities)
    for result, names, title in (
        (fit, ("areas", "fitted", "residual"), "Diffusion fit"),
        (dosy, ("map", "measured", "fitted", "residual"), "DOSY map"),
    ):
        datasets = {name: getattr(result, name).copy() for name in names}
        diagnostics = deepcopy(result.diagnostics)
        provenance = deepcopy(result.provenance)
        html = result._repr_html_()
        text = repr(result)
        mime, _ = DisplayFormatter().format(result)
        assert mime["text/html"] == html
        assert title in html and title in text
        assert "Root mean square residual" in html
        assert "Outputs" in html and "Diagnostics" in html and "Provenance" in html
        assert "count" in html
        assert "grid-template-columns" in html
        assert "array(" not in text and "data=" not in text
        assert len(text) < 2500
        assert "uncertainty" not in html.lower()
        assert "component count" not in html.lower()
        for name, snapshot in datasets.items():
            _same_dataset(getattr(result, name), snapshot)
        _same_tree(result.diagnostics, diagnostics)
        _same_tree(result.provenance, provenance)
    assert "Apparent diffusion coefficient (D)" in fit._repr_html_()
    assert f"{fit.D.units:~P}" in fit._repr_html_()
    assert "Area at zero weighting (I0)" in fit._repr_html_()
    assert "Converged" in fit._repr_html_()
    assert f"1e-12–2e-10 {dosy.map.y.units:~P}" in dosy._repr_html_()
    assert "Log-D bins" in dosy._repr_html_() and ">16<" in dosy._repr_html_()
    assert "1–3 ppm" in dosy._repr_html_()
    assert "Signal per log-D bin (map)" in dosy._repr_html_()
    assert "Completed" in dosy._repr_html_()
    assert tuple(float(value.magnitude) for value in quantities) == precise
    _same_dataset(source, before)
    assert [field.name for field in fields(fit)] == [
        "D",
        "I0",
        "areas",
        "fitted",
        "residual",
        "rmse",
        "provenance",
        "diagnostics",
    ]
    assert [field.name for field in fields(dosy)] == [
        "map",
        "measured",
        "fitted",
        "residual",
        "provenance",
        "diagnostics",
    ]


def test_diagnostic_statuses_and_html_escaping(results):
    fit, dosy, _, _ = results
    message = '<script>alert("solver")</script> & stopped'
    failed = replace(
        fit,
        diagnostics={"success": False, "message": message, "at_lower_bound": True},
        provenance={**fit.provenance, "b_source": message},
    )
    html = failed._repr_html_()
    assert "Did not converge" in html
    assert "D near zero limit" in html and "Yes" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html and "&amp;" in html
    assert failed.diagnostics["message"] == message
    unknown = replace(fit, diagnostics={}, provenance={})
    assert "Not reported" in unknown._repr_html_()
    assert "Converged" not in unknown._repr_html_()
    assert (
        "Not completed" in replace(dosy, diagnostics={"success": False})._repr_html_()
    )


def test_dosy_edge_fraction_and_missing_diagnostics(results):
    _, dosy, _, _ = results
    fraction = np.zeros(dosy.map.shape[1])
    fraction[3] = 0.25
    diagnostic = replace(
        dosy, diagnostics={**dosy.diagnostics, "boundary_fraction": fraction}
    )
    html = diagnostic._repr_html_()
    assert "Largest edge-bin signal fraction" in html and "25 %" in html
    assert "First and last D bins" in html
    np.testing.assert_array_equal(diagnostic.diagnostics["boundary_fraction"], fraction)
    assert "Not reported" in replace(dosy, diagnostics={})._repr_html_()
    for unavailable in (np.array([]), np.array([np.nan])):
        result = replace(
            dosy, diagnostics={"boundary_fraction": unavailable, "rmse": np.nan}
        )
        assert "Unavailable (non-finite)" in result._repr_html_()
        np.testing.assert_array_equal(
            result.diagnostics["boundary_fraction"], unavailable
        )


def test_dosy_unknown_intensity_units_are_not_invented(results):
    _, dosy, _, _ = results
    residual = scp.NDDataset(
        dosy.residual.data.copy(),
        coordset=[dosy.residual.y.copy(), dosy.residual.x.copy()],
    )
    result = replace(dosy, residual=residual)
    assert "units not specified" in result._repr_html_()
    assert result.residual.units is None
    assert result.diagnostics["rmse"] == dosy.diagnostics["rmse"]


def test_quantity_display_retains_the_declared_unit(results):
    fit, _, _, _ = results
    coefficient = fit.D.to("um^2/s")
    converted = replace(fit, D=coefficient)
    html = converted._repr_html_()
    assert f"{coefficient.units:~P}" in html
    assert f"{coefficient:.6g~P}" in html
    assert converted.D is coefficient
    assert converted.D.magnitude == coefficient.magnitude
