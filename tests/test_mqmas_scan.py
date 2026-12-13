"""Regularization scans retain the exact existing fits and failed trials."""

from copy import deepcopy

import numpy as np
import pytest
import spectrochempy as scp

from spectrochempy_nmr import mqmas_inversion as inv


def observations(reverse=False):
    axis = np.arange(3.0)[::-1] if reverse else np.arange(3.0)
    q = scp.NDDataset(
        np.arange(1.0, 10.0).reshape(3, 3),
        units="mV",
        coordset=[scp.Coord(axis, units="ppm"), scp.Coord(axis, units="ppm")],
    )
    parameter = np.arange(3.0)
    kernel = inv.Kernel((axis, axis), parameter, parameter, np.eye(9))
    m_axis = np.arange(9.0)[::-1] if reverse else np.arange(9.0)
    mas = scp.NDDataset(
        np.arange(1.0, 10.0) * 1.7 + 0.2,
        units="V",
        coordset=[scp.Coord(m_axis, units="ppm")],
    )
    m_kernel = inv.Kernel((m_axis,), parameter, parameter, np.eye(9))
    return q, kernel, mas, m_kernel


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("joint", [False, True])
def test_matches_independent_engine_fits_and_preserves_input(reverse, joint):
    q, k, m, mk = observations(reverse)
    q.mask = np.eye(3, dtype=bool)
    before = deepcopy(
        (q.data, q.mask, q.history_entries, m.data, m.history_entries, k.matrix)
    )
    kwargs = {"mas": m, "mas_kernel": mk} if joint else {}
    result = inv.scan_regularization(q, k, regularization=[0, 0.01], **kwargs)
    assert len(result) == 2 and len(list(result)) == 2
    for trial, row in zip(result.trials, result.to_dict(), strict=True):
        expected = inv.fit(q, k, regularization=trial.regularization)
        np.testing.assert_array_equal(
            trial.mqmas_only.population.data, expected.population.data
        )
        assert row["mqmas_rms"] == expected.rms
        if joint:
            expected = inv.fit(q, k, regularization=trial.regularization, **kwargs)
            np.testing.assert_array_equal(
                trial.joint.population.data, expected.population.data
            )
            assert row["joint_mqmas_rms"] == expected.rms
            assert row["joint_mas_rms"] == expected.mas_rms
        else:
            assert trial.joint is None and "joint_mqmas_rms" not in row
        assert row["status"] == "available"
    html = result._repr_html_()
    assert "Unavailable reason" not in html
    assert ("Joint MAS" in html) == joint
    assert result.select(regularization=0.01).trials[0] is result.trials[1]
    with pytest.raises(KeyError):
        result.select(regularization=0.2)
    result.rows[0]["parameters"]["mas_weight"] = 100
    assert result.to_dict()[0]["parameters"]["mas_weight"] == 1
    for value, saved in zip(
        (q.data, q.mask, q.history_entries, m.data, m.history_entries, k.matrix),
        before,
        strict=True,
    ):
        if isinstance(saved, np.ndarray):
            np.testing.assert_array_equal(value, saved)
        else:
            assert value == saved
    assert not k.matrix.flags.writeable
    assert result.trials[0].mqmas_only.reconstructed.units == q.units
    assert result.history_entries[-1]["mqmas_kernel"]["axes_ppm"] == [
        q.y.data.tolist(),
        q.x.data.tolist(),
    ]


def test_unavailable_joint_keeps_q_fit_and_reason():
    q, k, m, mk = observations()
    m.data = np.zeros(m.shape)
    result = inv.scan_regularization(
        q, k, regularization=[0, 0.01], mas=m, mas_kernel=mk
    )
    assert all(t.mqmas_only is not None and t.joint is None for t in result)
    assert all(
        r["status"] == "partial" and "joint" in r["reasons"] for r in result.rows
    )
    assert "Unavailable reason" in result._repr_html_()
    with pytest.raises(ValueError, match="nonzero"):
        inv.fit(q, k, mas=m, mas_kernel=mk)


@pytest.mark.parametrize(
    "values", [[], [np.nan], [np.inf], [-1], [True], [1j], [2**53 + 1]]
)
def test_malformed_strengths_are_errors(values):
    q, k, *_ = observations()
    with pytest.raises(ValueError):
        inv.scan_regularization(q, k, regularization=values)


def test_malformed_kernel_or_options_not_hidden_by_invalid_data():
    q, k, m, mk = observations()
    q.data = np.zeros(q.shape)
    with pytest.raises(ValueError):
        inv.scan_regularization(q, k, regularization=[0], mas=m)
    with pytest.raises(ValueError):
        inv.scan_regularization(q, k, regularization=[0], mas_weight=0)
    different = inv.Kernel(mk.axes_ppm, np.arange(3.0) + 1, np.arange(3.0), mk.matrix)
    with pytest.raises(ValueError, match="parameter grid"):
        inv.scan_regularization(q, k, regularization=[0], mas=m, mas_kernel=different)


def test_numeric_failure_retains_all_strengths_and_escapes_reason(monkeypatch):
    q, k, *_ = observations()

    def failure(*args, **kwargs):
        raise inv._FitConvergenceError("<failure>")

    monkeypatch.setattr(inv, "fit", failure)
    result = inv.scan_regularization(q, k, regularization=[0, 0.01])
    assert len(result) == 2 and all(r["status"] == "unavailable" for r in result.rows)
    html = result.rows[0]._repr_html_()
    assert "&lt;failure&gt;" in html and "<failure>" not in html
    bundle, _ = (
        pytest.importorskip("IPython.core.formatters").DisplayFormatter().format(result)
    )
    assert (
        "<table>" in bundle["text/html"]
        and "regularization scan" in bundle["text/plain"]
    )

    def bug(*args, **kwargs):
        raise TypeError("bug")

    monkeypatch.setattr(inv, "fit", bug)
    with pytest.raises(TypeError, match="bug"):
        inv.scan_regularization(q, k, regularization=[0])


def test_repeated_strength_selection_and_nonfinite_fit_preserve_records(monkeypatch):
    from dataclasses import replace

    q, k, *_ = observations()
    fit = inv.fit(q, k)
    calls = []

    def nonfinite(*args, **kwargs):
        calls.append(kwargs["regularization"])
        return replace(fit, rms=float("inf"))

    monkeypatch.setattr(inv, "fit", nonfinite)
    result = inv.scan_regularization(q, k, regularization=[0, 0.01, 0.01])
    selected = result.select(regularization=0.01)
    assert len(selected) == 2 and calls == [0, 0.01, 0.01]
    assert result.rows[0]["mqmas_rms"] == float("inf")
    assert result.rows[0]["status"] == "unavailable"
    assert result.trials[0].mqmas_only is not None
    assert "Non-finite RMS" in result._repr_html_()
    history = result.history_entries
    history[-1]["mqmas_kernel"]["shift_ppm"].clear()
    assert result.history_entries[-1]["mqmas_kernel"]["shift_ppm"] == [0, 1, 2]


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer_array_strengths_cannot_silently_round(dtype):
    q, k, *_ = observations()
    with pytest.raises(ValueError, match="exactly representable"):
        inv.scan_regularization(q, k, regularization=np.array([2**53 + 1], dtype=dtype))
    scan = inv.scan_regularization(q, k, regularization=np.array([0, 1], dtype=dtype))
    assert scan.select(regularization=1).rows[0]["regularization"] == 1


@pytest.mark.parametrize("weight", [1e155, np.float64(1e155)])
def test_finite_overflowing_joint_weight_retains_mqmas_only_trials(weight):
    q, k, m, mk = observations()
    scan = inv.scan_regularization(
        q, k, regularization=[0, 0.01], mas=m, mas_kernel=mk, mas_weight=weight
    )
    assert len(scan) == 2
    assert all(t.mqmas_only is not None and t.joint is None for t in scan)
    assert all(r["status"] == "partial" and "joint" in r["reasons"] for r in scan.rows)
