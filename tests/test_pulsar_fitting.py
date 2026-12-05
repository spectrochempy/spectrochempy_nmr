"""Public Model workflows, independent line-shape limits and adapter parity."""

import builtins
import copy
from importlib.util import module_from_spec
from importlib.util import spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
import spectrochempy as scp
import spectrochempy_nmr

from spectrochempy_nmr.pulsar_fit import central_model

pytestmark = pytest.mark.skipif(
    not hasattr(scp, "Model"), reason="Requires the Core 1.5 Python fitting API"
)


def settings():
    return dict(
        spin=2.5,
        larmor_hz=104.3e6,
        spinning_hz=10000,
        spectral_width_hz=80000,
        points=4096,
        accuracy=2,
        sidebands=2,
    )


def dataset(x, y=None, *, units=None, axis_unit="Hz"):
    return scp.NDDataset(
        np.zeros_like(x) if y is None else y,
        units=units,
        coordset=[scp.Coord(x, units=axis_unit, rounding=False, sigdigits=15)],
    )


def fixed(model, **values):
    return model.make_params(
        **{name: scp.Parameter(value, vary=False) for name, value in values.items()}
    )


def prediction(model, params, observed):
    return (
        scp.Optimize(model=model, params=params, dry=True, bounds_mode="native")
        .fit(observed)
        .result
    )


@pytest.mark.parametrize(("descending", "masked"), [(False, False), (True, True)])
def test_independent_gaussian_limit_on_observation_grid(descending, masked):
    config = settings()
    config["points"] = 8192
    model = scp.nmr.CentralTransitionModel(**config)
    x = np.linspace(-1000, 1500, 401)
    if descending:
        x = x[::-1]
    sigma = 115 / np.sqrt(8 * np.log(2))
    y = (
        1.2
        * (config["spectral_width_hz"] / (config["points"] - 1))
        / (sigma * np.sqrt(2 * np.pi))
        * np.exp(-0.5 * ((x - 725) / sigma) ** 2)
    )
    observed = dataset(x, y)
    if masked:
        observed[123] = 1000
        observed[123] = scp.MASKED
    params = model.make_params(
        ampl=scp.Parameter(1, min=0.1, max=2),
        cq=scp.Parameter(0, vary=False),
        eta=scp.Parameter(0, vary=False),
        shift=scp.Parameter(680, min=400, max=1000),
        fwhm=scp.Parameter(140, min=50, max=250),
    )
    fit = scp.Optimize(
        model=model, params=params, method="least_squares", bounds_mode="native"
    ).fit(observed)
    result = fit.result
    assert result.diagnostics["success"]
    assert result.params["shift"].value == pytest.approx(725, abs=6)
    assert result.params["fwhm"].value == pytest.approx(115, abs=2)
    assert result.params["ampl"].value == pytest.approx(1.2, rel=0.02)
    np.testing.assert_array_equal(result.fitted.x.data, observed.x.data)
    keep = ~np.broadcast_to(observed.mask, observed.shape)
    np.testing.assert_allclose(
        result.residuals.squeeze().data[keep],
        (observed - result.fitted.squeeze()).data[keep],
    )
    np.testing.assert_array_equal(result.residuals.squeeze().mask, observed.mask)
    assert params["shift"].value == 680


def test_all_five_parameters_on_synthetic_observation():
    config = settings()
    config.update(points=2048, accuracy=4)
    truth = dict(ampl=1.2, cq=2.6e6, eta=0.55, shift=725, fwhm=150)
    x = np.linspace(-7500, 12500, 501)
    observed = dataset(x, central_model(config)(x, **truth))
    model = scp.nmr.CentralTransitionModel(**config)
    params = model.make_params(
        ampl=scp.Parameter(1, min=0.1, max=2),
        cq=scp.Parameter(2.5e6, min=2e6, max=3e6, scale="log", log_reference=2.6e6),
        eta=scp.Parameter(0.5, min=0.1, max=0.9),
        shift=scp.Parameter(680, min=400, max=1000),
        fwhm=scp.Parameter(170, min=50, max=250),
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native", max_iter=100)
        .fit(observed)
        .result
    )
    assert result.diagnostics["success"]
    for name, value in truth.items():
        assert result.params[name].value == pytest.approx(value, rel=1e-5)


@pytest.mark.parametrize("finite_pulse", [False, True])
def test_parity_with_expert_adapter_and_copied_pulse(finite_pulse):
    config = settings()
    config["pulse"] = (
        dict(
            duration_s=1e-6,
            rf_hz=200000,
            phase_deg=0,
            receiver_phase_deg=0,
            max_rf_step_s=1e-7,
        )
        if finite_pulse
        else None
    )
    original = copy.deepcopy(config)
    model = scp.nmr.CentralTransitionModel(**config, prefix="al_")
    values = dict(
        ampl=1.2 if finite_pulse else -1.2, cq=2.6e6, eta=0.55, shift=725, fwhm=115
    )
    x = np.array([-45000, -7000, -1800, -410, 15, 320, 714, 1000, 5300, 45000])
    expected = central_model(original)(x, **values)
    if finite_pulse:
        config["pulse"]["rf_hz"] = 1
    params = fixed(model, **{f"al_{key}": val for key, val in values.items()})
    result = prediction(model, params, dataset(x, expected))
    np.testing.assert_allclose(result.fitted.squeeze().data, expected, atol=1e-14)
    assert result.fitted.squeeze().data[0] == result.fitted.squeeze().data[-1] == 0


def test_cached_powder_simulation_and_linked_additive_sites(monkeypatch):
    from spectrochempy_nmr import pulsar

    original = pulsar.simulate_central_transition
    calls = []

    def counted(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(pulsar, "simulate_central_transition", counted)
    config = settings()
    a = scp.nmr.CentralTransitionModel(**config, prefix="a_")
    b = scp.nmr.CentralTransitionModel(**config, prefix="b_")
    model = a + b + scp.ConstantModel(prefix="bg_", level=0.02)
    values = dict(ampl=1, cq=2.6e6, eta=0.55, shift=725, fwhm=115)
    params = fixed(
        model,
        **{
            f"{prefix}{key}": val
            for prefix in ("a_", "b_")
            for key, val in values.items()
        },
        bg_level=0.02,
    )
    params["b_fwhm"].set(expr="a_fwhm")
    observed = dataset(np.linspace(-7000, 7000, 251))
    result = prediction(model, params, observed)
    assert len(calls) == 2
    expected = central_model(config)(observed.x.data, **values)
    np.testing.assert_allclose(result.fitted.squeeze().data, 2 * expected + 0.02)
    params["a_shift"].set(value=850)
    params["a_ampl"].set(value=1.5)
    params["a_fwhm"].set(value=180)
    changed = prediction(model, params, observed)
    assert len(calls) == 3
    assert calls[-1]["cq_hz"] == values["cq"]
    assert not np.allclose(result.fitted.data, changed.fitted.data)


def test_typed_model_converts_frequency_units():
    config = settings()
    model = scp.nmr.CentralTransitionModel(**config, signal_unit="count")
    values = dict(ampl=1.2, cq=2.6e6, eta=0.55, shift=725, fwhm=115)
    units = dict(ampl="count", cq="Hz", eta="dimensionless", shift="Hz", fwhm="Hz")
    params = model.make_params(
        **{
            name: scp.Parameter(
                value, vary=False, unit=units[name], backend_unit=units[name]
            )
            for name, value in values.items()
        }
    )
    x = np.linspace(-7000, 7000, 251)
    expected = central_model(config)(x, **values)
    observed = dataset(x / 1000, expected, units="count", axis_unit="kHz")
    result = prediction(model, params, observed)
    np.testing.assert_allclose(result.fitted.squeeze().data, expected, atol=1e-14)
    assert result.params["shift"].unit == scp.ur.Hz
    assert result.fitted.x.units == scp.ur.kHz
    params["ampl"].set(
        value=1, vary=True, min=0.1, max=2, diagnostic_reference=1 * scp.ur.count
    )
    fitted = scp.Optimize(model=model, params=params, bounds_mode="native").fit(
        observed
    )
    assert fitted.result.params["ampl"].value == pytest.approx(values["ampl"])
    with pytest.raises(ValueError):
        prediction(model, params, dataset(x, expected, units="count", axis_unit="s"))


@pytest.mark.parametrize("name,value", [("cq", -1), ("eta", 1.1), ("fwhm", -1)])
def test_invalid_physical_parameters_are_rejected(name, value):
    model = scp.nmr.CentralTransitionModel(**settings())
    values = dict(ampl=1, cq=2.6e6, eta=0.55, shift=725, fwhm=115)
    values[name] = value
    with pytest.raises(ValueError, match="Require cq"):
        prediction(model, fixed(model, **values), dataset(np.linspace(-1000, 1000, 30)))


def test_missing_core_model_reports_optional_feature_requirement(monkeypatch):
    original_import = builtins.__import__

    def without_model(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "spectrochempy" and "Model" in (fromlist or ()):
            raise ImportError("Model is unavailable")
        return original_import(name, globals, locals, fromlist, level)

    spec = spec_from_file_location(
        "spectrochempy_nmr._fitting_compatibility_probe",
        Path(spectrochempy_nmr.__file__).with_name("fitting.py"),
    )
    module = module_from_spec(spec)
    monkeypatch.setattr(builtins, "__import__", without_model)
    with pytest.raises(ImportError, match="requires the SpectroChemPy 1.5 fitting API"):
        spec.loader.exec_module(module)
    assert callable(scp.nmr.pulsar.simulate_central_transition)
