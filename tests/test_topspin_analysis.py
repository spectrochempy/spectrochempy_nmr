"""Autonomous adapter, file safety and independent limiting-model checks."""

import builtins
import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import spectrochempy as scp

from spectrochempy_nmr.analysis_output import prepare_output, write_results
from spectrochempy_nmr.pulsar_fit import (
    fit_central_transition,
    frequency_offsets,
    read_saved_1d,
    synthesize_observation,
    validate_settings,
    validate_spectrum,
)
from spectrochempy_nmr.topspin import current_dataset
from spectrochempy_nmr.topspin_analysis import main
from spectrochempy_nmr.topspin_writer import (
    _replace_jcamp_parameters,
    write_processed_synthetic,
)


@pytest.fixture
def settings():
    return json.loads(
        (
            Path(__file__).parents[1] / "examples/topspin/central_transition.json"
        ).read_text()
    )


@pytest.fixture
def observation():
    return scp.NDDataset(
        np.exp(-(np.linspace(-3, 3, 128) ** 2)),
        coordset=[scp.Coord(np.linspace(-1000, 1000, 128), units="Hz")],
    )


def test_optional_import_without_sdk(monkeypatch):
    original = builtins.__import__

    def no_bruker(name, *args, **kwargs):
        if name.startswith("bruker"):
            raise ImportError("not installed")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_bruker)
    import spectrochempy_nmr.topspin_analysis  # noqa: F401

    with pytest.raises(RuntimeError, match="optional Bruker"):
        current_dataset()

    with pytest.raises(RuntimeError, match="optional Bruker"):
        write_processed_synthetic(
            scp.NDDataset(np.ones(16), coordset=[scp.Coord(np.arange(16), units="Hz")]),
            root=Path("."),
            name="synthetic",
            settings={"invalid": True},
        )


@pytest.mark.parametrize("selection", [None, "", "/saved/pdata/1"])
def test_bruker_selection(monkeypatch, selection):
    provider = types.SimpleNamespace(getCurrentDatasetIdentifier=lambda: selection)
    top = types.SimpleNamespace(
        getDataProvider=lambda: provider, getVersion=lambda: "4.5.0"
    )
    monkeypatch.setitem(
        sys.modules, "bruker.api.topspin", types.SimpleNamespace(Topspin=lambda: top)
    )
    if selection:
        assert current_dataset() == (Path(selection), "4.5.0")
    else:
        with pytest.raises(ValueError, match="No dataset"):
            current_dataset()


def test_connection_failure(monkeypatch):
    def fail():
        raise OSError("no server")

    monkeypatch.setitem(
        sys.modules, "bruker.api.topspin", types.SimpleNamespace(Topspin=fail)
    )
    with pytest.raises(RuntimeError, match="Cannot connect"):
        current_dataset()


@pytest.mark.parametrize(
    "key,value",
    [
        ("spin", 0.5),
        ("nucleus", "1H"),
        ("larmor_hz", -1),
        ("reference_mhz", float("nan")),
        ("spinning_hz", 0),
        ("points", True),
        ("accuracy", 1.5),
        ("region_hz", [3500, -4000]),
        ("region_hz", [-50000, 0]),
        ("max_iter", 0),
    ],
)
def test_invalid_settings(settings, key, value):
    settings[key] = value
    with pytest.raises(ValueError):
        validate_settings(settings)


@pytest.mark.parametrize(
    "name,value",
    [
        ("cq", [-1]),
        ("eta", [1.1]),
        ("ampl", [1, 2, 3]),
        ("shift", [1, 1, 1]),
        ("fwhm", [0]),
        ("fwhm", [True]),
    ],
)
def test_invalid_bounds(settings, name, value):
    settings["parameters"][name] = value
    with pytest.raises(ValueError):
        validate_settings(settings)


def test_finite_pulse_and_seeded_noise_settings_are_valid():
    settings = json.loads(
        (
            Path(__file__).parents[1]
            / "examples/topspin/central_transition_finite_pulse.json"
        ).read_text()
    )
    assert validate_settings(settings) is settings
    assert settings["pulse"]["duration_s"] > 0
    assert settings["pulse"]["rf_hz"] > 100000
    assert settings["noise"]["sigma_fraction"] > 0


@pytest.mark.parametrize(
    ("section", "value"),
    [
        ("pulse", {"duration_s": -1}),
        (
            "pulse",
            {
                "duration_s": 1e-6,
                "rf_hz": 0,
                "phase_deg": 0,
                "receiver_phase_deg": 0,
                "max_rf_step_s": 1e-7,
            },
        ),
        ("noise", {"sigma_fraction": -0.1, "seed": 1}),
        ("noise", {"sigma_fraction": 0.01, "seed": True}),
    ],
)
def test_invalid_simulation_options(settings, section, value):
    settings[section] = value
    with pytest.raises(ValueError):
        validate_settings(settings)


def test_no_implicit_reference_or_sign_change(observation, settings):
    observation.set_coordset(x=scp.Coord(observation.x.data, units="ppm"))
    original = observation.copy()
    converted = frequency_offsets(observation, settings)
    np.testing.assert_array_equal(converted.data, original.data)
    np.testing.assert_allclose(converted.x.data, original.x.data * 100)
    np.testing.assert_array_equal(observation.x.data, original.x.data)
    assert str(converted.x.units) == "Hz"


@pytest.mark.parametrize("bad", ["nan", "mask", "axis", "2d"])
def test_incompatible_observation(observation, bad):
    if bad == "nan":
        observation.data[0] = np.nan
    elif bad == "mask":
        observation[0] = scp.MASKED
    elif bad == "axis":
        axis = observation.x.data.copy()
        axis[0] = axis[1]
        observation.set_coordset(x=scp.Coord(axis, units="Hz"))
    else:
        observation = scp.NDDataset(
            np.ones((2, 128)), coordset=[scp.Coord([0, 1]), observation.x]
        )
    with pytest.raises(ValueError):
        validate_spectrum(observation)


def test_output_safety(tmp_path):
    pdata = tmp_path / "experiment/pdata/1"
    pdata.mkdir(parents=True)
    with pytest.raises(ValueError, match="outside"):
        prepare_output(pdata / "results", pdata)
    output = prepare_output(tmp_path / "results", pdata)
    with pytest.raises(FileExistsError):
        prepare_output(output, pdata)
    with pytest.raises(ValueError, match="saved pdata"):
        read_saved_1d(tmp_path)


@pytest.fixture
def saved_pdata(tmp_path):
    pdata = tmp_path / "sample/1/pdata/1"
    pdata.mkdir(parents=True)
    acqus = {
        "PARMODE": 0,
        "TD": 64,
        "SW": 10,
        "SFO1": 100,
        "BF1": 100,
        "RG": 4,
        "NS": 8,
        "NUC1": "<1H>",
        "AQ_mod": 3,
        "SW_h": 1000,
        "O1": 0,
    }
    procs = {
        "PPARMOD": 0,
        "SI": 32,
        "XDIM": 32,
        "BYTORDP": 0,
        "DTYPP": 0,
        "NC_proc": 2,
        "SF": 100,
        "SW_p": 1000,
        "OFFSET": 5,
        "FT_mod": 6,
        "AXNUC": "<1H>",
    }
    for path, values in (
        (pdata / "procs", procs),
        (pdata.parent.parent / "acqus", acqus),
    ):
        path.write_text(
            "##TITLE= Synthetic fixture\n##JCAMPDX= 5.0\n"
            + "".join(f"##${k}= {v}\n" for k, v in values.items())
            + "##END=\n"
        )
    np.arange(32, dtype="<i4").tofile(pdata / "1r")
    return pdata


def test_saved_file_read_and_current_cli(saved_pdata, monkeypatch, tmp_path):
    spectrum, provenance = read_saved_1d(saved_pdata)
    np.testing.assert_array_equal(spectrum.data, np.arange(32))  # 2**NC_proc / RG = 1
    np.testing.assert_allclose(spectrum.x.data, 5 - np.arange(32) * 10 / 32)
    assert len(provenance["sha256"]) == 3
    monkeypatch.setattr(
        "spectrochempy_nmr.topspin.current_dataset", lambda: (saved_pdata, "mock")
    )
    assert main(["--current", "--output", str(tmp_path / "out")]) == 0


def test_wrong_nucleus_rejected_before_fit(saved_pdata, tmp_path):
    config = Path(__file__).parents[1] / "examples/topspin/central_transition.json"
    assert (
        main(
            [
                "--pdata",
                str(saved_pdata),
                "--settings",
                str(config),
                "--output",
                str(tmp_path / "fit"),
            ]
        )
        == 1
    )
    assert not (tmp_path / "fit").exists()


def test_inspect_exports(tmp_path, observation):
    report = write_results(tmp_path, observation, {"kind": "fixture"})
    assert report["settings"] is None
    assert json.loads((tmp_path / "report.json").read_text())["points"] == 128
    assert (tmp_path / "spectrum.png").stat().st_size > 1000
    data = np.loadtxt(tmp_path / "spectrum.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(data[:, 1], observation.data)


def test_independent_gaussian_limit_fit(settings, tmp_path):
    # Cq=0 has no quadrupolar interaction: the exact line is a Gaussian.
    # Generate it analytically, NOT with PULSAR or the fit's model function.
    settings = copy.deepcopy(settings)
    settings.update(points=8192, region_hz=[-1000, 1500])
    settings["parameters"].update(cq=[0], shift=[680, 400, 1000])
    x = np.linspace(-1000, 1500, 401)
    sigma = 115 / np.sqrt(8 * np.log(2))
    y = (
        1.2
        * (80000 / 8191)
        / (sigma * np.sqrt(2 * np.pi))
        * np.exp(-0.5 * ((x - 725) / sigma) ** 2)
    )
    data = scp.NDDataset(y, coordset=[scp.Coord(x, units="Hz")])
    observed, fit = fit_central_transition(data, settings)
    report = write_results(
        tmp_path,
        observed,
        {"kind": "independent analytic Gaussian limit"},
        settings,
        fit,
    )
    assert report["diagnostics"]["success"]
    assert report["optimized_parameters"]["shift"]["value"] == pytest.approx(725, abs=6)
    assert report["optimized_parameters"]["fwhm"]["value"] == pytest.approx(115, abs=2)
    assert report["optimized_parameters"]["ampl"]["value"] == pytest.approx(
        1.2, rel=0.02
    )
    table = np.loadtxt(tmp_path / "fit.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(table[:, 3], table[:, 1] - table[:, 2])
    assert report["statistical_uncertainties"] is None


def test_finite_pulse_sidebands_seeded_noise_and_matching_fit(tmp_path):
    settings = json.loads(
        (
            Path(__file__).parents[1]
            / "examples/topspin/central_transition_finite_pulse.json"
        ).read_text()
    )
    truth = {"ampl": 1.2, "cq": 2.6e6, "eta": 0.55, "shift": 725, "fwhm": 115}
    observed, provenance = synthesize_observation(settings, truth)
    repeated, _ = synthesize_observation(settings, truth)
    np.testing.assert_array_equal(observed.data, repeated.data)
    x, y = validate_spectrum(observed)
    sideband = (x >= 4500) & (x <= 11500)
    assert np.max(np.abs(y[sideband])) > 0.005 * np.max(np.abs(y))
    assert provenance["pulse"]["rf_hz"] == 200000
    assert provenance["noise"]["seed"] == 20261129

    selected, fit = fit_central_transition(observed, settings)
    report = write_results(tmp_path, selected, provenance, settings, fit)
    assert report["diagnostics"]["success"]
    assert report["optimized_parameters"]["shift"]["value"] == pytest.approx(725, abs=3)
    assert report["optimized_parameters"]["fwhm"]["value"] == pytest.approx(115, abs=6)
    assert report["statistical_uncertainties"] is None


def test_same_model_recovery_is_labeled(settings, tmp_path):
    assert (
        main(
            [
                "--demo",
                "--settings",
                str(
                    Path(__file__).parents[1]
                    / "examples/topspin/central_transition.json"
                ),
                "--output",
                str(tmp_path / "demo"),
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "demo/report.json").read_text())
    assert "not experimental" in report["provenance"]["kind"]
    assert report["optimized_parameters"]["shift"]["value"] == pytest.approx(
        725, abs=0.1
    )


def test_independent_mas_spin_hamiltonian_fit(settings, tmp_path):
    # Independent matrix perturbation and rotor-time integration reference
    # already used to qualify PULSAR. No simulator/profile calls generate y.
    from test_pulsar import _second_order_offsets

    cosine, weights = np.polynomial.legendre.leggauss(24)
    z, phi = np.meshgrid(cosine, 2 * np.pi * np.arange(48) / 48, indexing="ij")
    sine = np.sqrt(1 - z**2)
    axis = np.stack((sine * np.cos(phi), sine * np.sin(phi), z), axis=-1)
    polar = np.stack((z * np.cos(phi), z * np.sin(phi), -sine), axis=-1)
    tangent = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(z)), axis=-1)
    angles = 2 * np.pi * np.arange(128) / 128
    tilt = np.arccos(1 / np.sqrt(3))
    directions = np.cos(tilt) * axis[..., None, :] + np.sin(tilt) * (
        np.cos(angles)[:, None] * polar[..., None, :]
        + np.sin(angles)[:, None] * tangent[..., None, :]
    )
    shifts = _second_order_offsets(directions, 2.6e6, 0.55, 100e6, 2.5)
    mean = shifts.mean(axis=-1)
    modulation = shifts - mean[..., None]
    steps = (modulation + np.roll(modulation, 1, axis=-1)) / 2
    phase = 2 * np.pi * steps.cumsum(axis=-1) / (128 * 8000)
    orders = np.arange(-4, 5)
    coefficients = np.exp(1j * phase) @ np.exp(-1j * angles[:, None] * orders) / 128
    mass = np.abs(coefficients) ** 2 * weights[:, None, None] / (2 * 48)
    mass /= mass.sum()
    # Only central order overlaps this fit region; no sideband trimming of input.
    x = np.linspace(-4000, 3500, 501)
    sigma = 115 / np.sqrt(8 * np.log(2))
    gaussian = np.exp(-0.5 * ((x[:, None, None] - mean - 725) / sigma) ** 2)
    y = (
        1.2
        * (80000 / 4095)
        * (gaussian * mass[..., 4]).sum(axis=(1, 2))
        / (sigma * np.sqrt(2 * np.pi))
    )
    observed = scp.NDDataset(y, coordset=[scp.Coord(x, units="Hz")])
    observed, fit = fit_central_transition(observed, settings)
    report = write_results(
        tmp_path,
        observed,
        {"kind": "independent matrix/rotor-time synthetic reference"},
        settings,
        fit,
    )
    assert report["diagnostics"]["success"]
    parameters = report["optimized_parameters"]
    assert parameters["shift"]["value"] == pytest.approx(725, abs=8)
    assert parameters["fwhm"]["value"] == pytest.approx(115, abs=12)
    assert parameters["ampl"]["value"] == pytest.approx(1.2, rel=0.02)
    assert report["diagnostics"]["rmse"] / y.max() < 0.02


def test_invalid_cli(tmp_path):
    with pytest.raises(SystemExit):
        main(["--demo", "--output", str(tmp_path)])
    assert main(["--pdata", str(tmp_path), "--output", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        main(
            [
                "--demo",
                "--settings",
                str(
                    Path(__file__).parents[1]
                    / "examples/topspin/central_transition.json"
                ),
                "--topspin-root",
                str(tmp_path),
                "--topspin-name",
                "demo",
                "--output",
                str(tmp_path / "out"),
            ]
        )


def test_cli_warns_about_unqualified_stationarity(tmp_path, monkeypatch, capsys):
    config = Path(__file__).parents[1] / "examples/topspin/central_transition.json"
    monkeypatch.setattr(
        "spectrochempy_nmr.pulsar_fit.fit_central_transition",
        lambda observed, settings: (observed, types.SimpleNamespace(script="fitted")),
    )
    monkeypatch.setattr(
        "spectrochempy_nmr.analysis_output.write_results",
        lambda *args: {
            "diagnostics": {
                "success": True,
                "physical_stationarity_status": "not_satisfied",
            }
        },
    )
    assert (
        main(["--demo", "--settings", str(config), "--output", str(tmp_path / "out")])
        == 0
    )
    assert "did not establish physical stationarity" in capsys.readouterr().out


def test_topspin_writer_refuses_existing_dataset_before_api_call(
    tmp_path, settings, observation, monkeypatch
):
    root = tmp_path / "topspin-data"
    root.mkdir()
    (root / "existing").mkdir()
    monkeypatch.setitem(
        sys.modules,
        "bruker.api.topspin",
        types.SimpleNamespace(
            Topspin=lambda: pytest.fail(
                "must reject the output collision before TopSpin"
            ),
            PROCDATA=object(),
        ),
    )
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_processed_synthetic(
            observation, root=root, name="existing", settings=settings
        )


def test_topspin_writer_refuses_selected_experiment_subpath(
    tmp_path, settings, observation, monkeypatch
):
    observation.set_coordset(
        x=scp.Coord(
            np.linspace(-1000, 1000, observation.size),
            units="Hz",
            rounding=False,
            sigdigits=12,
            linearize_below=0,
        )
    )
    source = tmp_path / "experiment/1/pdata/1"
    root = source.parent.parent / "generated"
    root.mkdir(parents=True)
    provider = types.SimpleNamespace(
        getCurrentDatasetIdentifier=lambda: str(source),
        createNMRData=lambda *a, **k: pytest.fail(
            "must not create data inside the selected experiment"
        ),
    )
    top = types.SimpleNamespace(
        getDataProvider=lambda: provider,
        getDisplay=lambda: types.SimpleNamespace(show=lambda *a, **k: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "bruker.api.topspin",
        types.SimpleNamespace(Topspin=lambda: top, PROCDATA=object()),
    )
    with pytest.raises(ValueError, match="separate from the selected experiment"):
        write_processed_synthetic(
            observation, root=root, name="synthetic", settings=settings
        )


def test_synthetic_jcamp_parameter_update_is_narrow_and_requires_one_field(tmp_path):
    path = tmp_path / "procs"
    path.write_text("##TITLE= fixture\n##$SF= 600\n##$NUC1= <1H>\n##END=\n")
    _replace_jcamp_parameters(path, {"SF": 104.46851646, "NUC1": "<27Al>"})
    assert path.read_text() == (
        "##TITLE= fixture\n##$SF= 104.46851646\n##$NUC1= <27Al>\n##END=\n"
    )
    path.write_text("##$SF= 100\n##$SF= 200\n")
    with pytest.raises(ValueError, match="exactly one"):
        _replace_jcamp_parameters(path, {"SF": 104.46851646})
