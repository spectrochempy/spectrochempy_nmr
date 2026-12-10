"""Presentation contracts for expert Czjzek optimizer results."""

from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest
from IPython.core.formatters import DisplayFormatter
from scipy.optimize import OptimizeResult

from spectrochempy_nmr import CzjzekFitResult, CzjzekFitStage


def stage(success=True, **kwargs):
    optimization = OptimizeResult(
        x=np.array([149.987654321, -2.123456789]),
        fun=1.234567890123e-10,
        success=success,
        status=0 if success else 1,
        message="done" if success else "evaluation limit",
        nit=3,
        nfev=25,
    )
    optimization.update(kwargs)
    return CzjzekFitStage(optimization, 1.23456789, 400)


def test_direct_result_has_native_mime_and_preserves_precise_optimizer_data():
    direct = stage()
    snapshot = deepcopy(direct.optimization)
    result = CzjzekFitResult(direct)
    mime, _ = DisplayFormatter().format(result)
    assert {"text/plain", "text/html"} <= mime.keys()
    html = mime["text/html"]
    assert "Czjzek fit" in html
    for value in (
        "Direct simulation",
        "Converged",
        "1.23457e-10",
        "149.988",
        "-2.12346",
        "1.23457 s",
        "400",
        "Not used",
    ):
        assert value in html
    assert "Parameter [0]" in html and "Parameter [1]" in html
    assert "kHz" not in html and "MHz" not in html
    text = mime["text/plain"]
    assert "optimization=" not in text and "array(" not in text
    assert "Parameter [0]: 149.988" in text
    assert result.direct is direct
    assert direct.optimization.keys() == snapshot.keys()
    for key in snapshot:
        np.testing.assert_equal(direct.optimization[key], snapshot[key])
    assert direct.seconds == 1.23456789 and direct.propagations == 400
    assert [f.name for f in fields(result)] == ["direct", "interpolated"]
    assert [f.name for f in fields(direct)] == [
        "optimization",
        "seconds",
        "propagations",
    ]


@pytest.mark.parametrize(
    "final_success,initial_success", [(True, False), (False, True)]
)
def test_final_status_is_owned_by_direct_stage(final_success, initial_success):
    direct = stage(final_success)
    initial = stage(initial_success, x=np.array([120.0]), fun=0.25)
    result = CzjzekFitResult(direct, initial)
    summary, parameters, diagnostics = result._display_fields()
    assert dict(summary)["Optimizer"] == (
        "Converged" if final_success else "Not converged"
    )
    assert dict(diagnostics)["Initialization optimizer"] == (
        "Converged" if initial_success else "Not converged"
    )
    assert dict(parameters)["Parameter [0]"] == "149.988"
    assert dict(diagnostics)["Initialization parameter [0]"] == "120"
    assert dict(diagnostics)["Initialization objective"] == "0.25"
    assert "evaluation limit" in result._repr_html_()
    assert result.interpolated is initial


def test_stage_displays_independently_and_escapes_optimizer_messages():
    value = stage(False, message='<script>alert("unsafe")</script> & limit')
    mime, _ = DisplayFormatter().format(value)
    html = mime["text/html"]
    assert "Czjzek fit stage" in html and "Not converged" in html
    assert "<script>" not in html and "&lt;script&gt;" in html and "&amp;" in html
    assert "Iterations" in html and "Objective evaluations" in html
    assert "evaluation" in repr(value)
    assert value.optimization.message.startswith("<script>")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_are_visible_without_changing_optimizer_status(bad):
    value = CzjzekFitStage(
        OptimizeResult(success=True, x=np.array([bad]), fun=bad), bad, 0
    )
    html = value._repr_html_()
    assert html.count("Unavailable (non-finite)") == 3
    assert "Converged" in html
    assert np.isnan(value.seconds) if np.isnan(bad) else value.seconds == bad


def test_missing_optional_scipy_diagnostics_are_not_invented():
    value = CzjzekFitStage(OptimizeResult(), 0.0, 0)
    html = value._repr_html_()
    assert "Not reported" in html
    assert "Converged" not in html
    assert "Iterations" not in html and "Objective evaluations" not in html
    assert "0 s" in html
    assert not value.optimization


def test_empty_and_tiny_parameter_values_remain_distinct():
    empty = stage(x=np.array([]))
    assert dict(empty._display_fields()[1])["Parameters"] == "None"
    tiny = stage(x=np.array([1e-20]), fun=1e-30)
    assert "1e-20" in tiny._repr_html_()
    assert "1e-30" in repr(tiny)
