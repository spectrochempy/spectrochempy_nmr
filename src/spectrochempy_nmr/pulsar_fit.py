"""A deliberately limited single-site 27Al MAS central-transition workflow.

Analysis and saved-file reading are independent of the optional TopSpin SDK.
No phase, baseline correction, sign change or peak normalization is implicit.
"""

import hashlib
import math
from pathlib import Path

import numpy as np

PARAMETER_UNITS = {
    "ampl": "observation intensity / simulator bin mass",
    "cq": "Hz",
    "eta": "dimensionless",
    "shift": "Hz",
    "fwhm": "Hz",
}


def finite(value):
    """Accept finite JSON numbers, not booleans or numeric strings."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")  # noqa: TRY004 - invalid JSON setting
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def validate_settings(settings):
    """Validate the explicit physical reference and bounded model settings."""
    required = {
        "nucleus",
        "spin",
        "larmor_hz",
        "reference_mhz",
        "reference_ppm",
        "spinning_hz",
        "spectral_width_hz",
        "points",
        "accuracy",
        "sidebands",
        "region_hz",
        "parameters",
        "max_iter",
    }
    if not required <= set(settings) or set(settings) - required - {"pulse", "noise"}:
        raise ValueError(f"Settings keys must be exactly {sorted(required)}")
    if settings["nucleus"] != "27Al" or finite(settings["spin"]) != 2.5:
        raise ValueError("This example supports only 27Al, spin 5/2")
    for key in ("larmor_hz", "reference_mhz", "spinning_hz", "spectral_width_hz"):
        if finite(settings[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    finite(settings["reference_ppm"])
    for key in ("points", "accuracy", "sidebands", "max_iter"):
        if (
            not isinstance(settings[key], int)
            or isinstance(settings[key], bool)
            or settings[key] < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    if settings["points"] < 32:
        raise ValueError("At least 32 simulator points are required")
    region = settings["region_hz"]
    if not isinstance(region, list) or len(region) != 2:
        raise ValueError("region_hz must contain two increasing limits")
    low, high = map(finite, region)
    halfwidth = settings["spectral_width_hz"] / 2
    if not -halfwidth < low < high < halfwidth:
        raise ValueError("Fit region must lie strictly inside the simulator window")
    parameters = settings["parameters"]
    if set(parameters) != set(PARAMETER_UNITS):
        raise ValueError("Specify ampl, cq, eta, shift and fwhm")
    for name, values in parameters.items():
        if not isinstance(values, list) or len(values) not in (1, 3):
            raise ValueError("Each parameter is [fixed] or [initial, lower, upper]")
        values = [finite(value) for value in values]
        if len(values) == 3 and not values[1] <= values[0] <= values[2]:
            raise ValueError(f"Initial {name} outside bounds")
        if len(values) == 3 and values[1] >= values[2]:
            raise ValueError(f"Empty {name} bounds")
        if name in ("cq", "ampl") and min(values) < 0:
            raise ValueError(f"{name} must be nonnegative")
        if name == "eta" and not 0 <= min(values) <= max(values) <= 1:
            raise ValueError("eta must lie in [0, 1]")
        if name == "fwhm" and min(values) <= 0:
            raise ValueError("Gaussian FWHM must be positive")
    if not any(len(v) == 3 for v in parameters.values()):
        raise ValueError("At least one parameter must be free")
    pulse = settings.get("pulse")
    if pulse is not None:
        pulse_keys = {
            "duration_s",
            "rf_hz",
            "phase_deg",
            "receiver_phase_deg",
            "max_rf_step_s",
        }
        if not isinstance(pulse, dict) or set(pulse) != pulse_keys:
            raise ValueError(f"pulse keys must be exactly {sorted(pulse_keys)}")
        for key in pulse_keys:
            finite(pulse[key])
        if pulse["duration_s"] <= 0 or pulse["rf_hz"] <= 0:
            raise ValueError("Finite pulse duration and RF amplitude must be positive")
        if pulse["max_rf_step_s"] <= 0:
            raise ValueError("pulse.max_rf_step_s must be positive")
    noise = settings.get("noise")
    if noise is not None:
        if not isinstance(noise, dict) or set(noise) != {"sigma_fraction", "seed"}:
            raise ValueError("noise keys must be sigma_fraction and seed")
        if finite(noise["sigma_fraction"]) < 0:
            raise ValueError("noise.sigma_fraction must be nonnegative")
        if (
            not isinstance(noise["seed"], int)
            or isinstance(noise["seed"], bool)
            or noise["seed"] < 0
        ):
            raise ValueError("noise.seed must be a nonnegative integer")
    return settings


def validate_spectrum(spectrum):
    """Reject non-1D, masked, nonfinite or nonmonotonic observations."""
    x = np.asarray(spectrum.x.data, dtype=float)
    y = np.asarray(spectrum.data)
    if y.ndim != 1 or x.ndim != 1 or x.size != y.size or x.size < 8:
        raise ValueError("Expected one saved 1D spectrum with at least eight points")
    if np.iscomplexobj(y) or np.any(spectrum.mask):
        raise ValueError("Expected real, unmasked observations")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite axis or observations")
    if not (np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)):
        raise ValueError("Axis must be strictly monotonic; no reordering is performed")
    return x, y


def read_saved_1d(pdata):
    """Read only saved processed 1D data using the public plugin reader."""
    import spectrochempy as scp

    pdata = Path(pdata).resolve()
    if not (pdata / "1r").is_file() or not (pdata / "procs").is_file():
        raise ValueError("Select a saved pdata directory containing 1r and procs")
    if any((pdata / name).exists() for name in ("2rr", "proc2s")):
        raise ValueError("Only processed 1D data are supported")
    paths = [pdata / "1r", pdata / "procs", pdata.parent.parent / "acqus"]
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()
    }
    spectrum = scp.nmr.read(str(pdata / "1r"), proc_axis=True).real.squeeze()
    validate_spectrum(spectrum)
    for path, digest in before.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Input changed during reading; retry after saving")
    return spectrum, {
        "pdata": str(pdata),
        "sha256": before,
        "proc_axis": True,
        "intensity": "public reader scaling, including receiver gain; no further normalization",
        "saved_only": True,
    }


def central_model(settings):
    """Build a visible public PULSAR model for scp.Optimize.

    PULSAR bin masses are sampled at bin centres, using linear interpolation
    and zero fill outside the simulation window. Observation order is retained.
    """
    import spectrochempy as scp

    from spectrochempy_nmr import pulsar

    simulation = {
        key: settings[key]
        for key in (
            "spin",
            "larmor_hz",
            "spinning_hz",
            "spectral_width_hz",
            "points",
            "accuracy",
            "sidebands",
        )
    }

    pulse = settings.get("pulse")
    cached = {"key": None, "spectrum": None}

    def central_transition(x, ampl, cq, eta, shift, fwhm):
        # Pulse propagation does not depend on amplitude, Gaussian broadening,
        # or a uniform frequency translation. Cache the expensive powder/RF
        # calculation while Optimize varies those parameters.
        key = (float(cq), float(eta))
        if cached["key"] != key:
            if pulse is None:
                base = pulsar.simulate_central_transition(
                    cq_hz=cq, eta=eta, shift_hz=0, **simulation
                )
            else:
                base = pulsar.simulate_pulse_sequence(
                    [
                        pulsar.Pulse(
                            duration_s=pulse["duration_s"],
                            rf_hz=pulse["rf_hz"],
                            phase_deg=pulse["phase_deg"],
                        )
                    ],
                    cq_hz=cq,
                    eta=eta,
                    shift_hz=0,
                    transitions="central",
                    receiver_phase_deg=pulse["receiver_phase_deg"],
                    max_rf_step_s=pulse["max_rf_step_s"],
                    **simulation,
                ).real
            cached["key"] = key
            cached["spectrum"] = base
        spectrum = pulsar.broaden(cached["spectrum"], gaussian_fwhm_hz=fwhm)
        # Apply the physical shift to coordinates, not to the deposition grid:
        # even the Cq=0 delta then has a differentiable fitted translation.
        axis = spectrum.x.data
        spectrum.set_coordset(
            x=scp.Coord(
                axis + (axis[1] - axis[0]) / 2 + shift,
                units="Hz",
                rounding=False,
                sigdigits=12,
            )
        )
        return ampl * spectrum.interpolate(dim="x", coord=x, fill_value=0).data

    return central_transition


def synthesize_observation(settings, truth):
    """Create a reproducible PULSAR spectrum, optional finite RF pulse and noise."""
    import spectrochempy as scp

    validate_settings(settings)
    if set(truth) != set(PARAMETER_UNITS):
        raise ValueError(f"Synthetic truth must specify {sorted(PARAMETER_UNITS)}")
    truth = {key: finite(value) for key, value in truth.items()}
    step = settings["spectral_width_hz"] / (settings["points"] - 1)
    axis = (
        -settings["spectral_width_hz"] / 2
        + (np.arange(settings["points"]) + 0.5) * step
    )
    observed = np.asarray(central_model(settings)(axis, **truth)).reshape(-1)
    noise = settings.get("noise")
    if noise is not None and noise["sigma_fraction"]:
        sigma = noise["sigma_fraction"] * float(np.max(np.abs(observed)))
        observed = observed + np.random.default_rng(noise["seed"]).normal(
            0.0, sigma, observed.size
        )
    spectrum = scp.NDDataset(
        observed,
        coordset=[
            scp.Coord(
                axis,
                units="Hz",
                title="Synthetic frequency offset",
                rounding=False,
                sigdigits=12,
            )
        ],
    )
    return spectrum, {
        "kind": "PULSAR synthetic observation; not experimental",
        "truth": truth,
        "pulse": settings.get("pulse"),
        "noise": noise,
        "noise_definition": "Gaussian sigma as a fraction of noiseless peak; seeded",
        "spectral_width_hz": settings["spectral_width_hz"],
        "points": settings["points"],
    }


def fit_central_transition(spectrum, settings):
    """Fit an explicitly referenced frequency-offset dataset, without TopSpin."""
    import spectrochempy as scp

    validate_settings(settings)
    validate_spectrum(spectrum)
    if str(spectrum.x.units) != "Hz":
        raise ValueError("Analysis requires explicit frequency offsets in Hz")
    low, high = settings["region_hz"]
    axis = spectrum.x.data
    if low < axis.min() or high > axis.max():
        raise ValueError(
            "The full requested fit region must be covered by the observation"
        )
    observed = spectrum[float(low) : float(high)]
    validate_spectrum(observed)
    if np.ptp(observed.data) == 0:
        raise ValueError("A constant observation cannot identify this line-shape model")
    lines = ["MODEL: central", "shape: pulsar"]
    for name, values in settings["parameters"].items():
        prefix = "$" if len(values) == 3 else "*"
        lines.append(f"{prefix} {name}: " + ", ".join(str(v) for v in values))
    fit = scp.Optimize(
        usermodels={"pulsar": central_model(settings)},
        amplitude_mode="area",
        max_iter=settings["max_iter"],
        autobase=False,
        autoampl=False,
    )
    fit.script = "\n".join(lines)
    fit.fit(observed)
    return observed, fit


def frequency_offsets(spectrum, settings):
    """Explicit ppm reference conversion, independent of the physical Larmor Hz."""
    import spectrochempy as scp

    validate_settings(settings)
    x, _ = validate_spectrum(spectrum)
    if str(spectrum.x.units) != "ppm":
        raise ValueError("Saved spectrum must have a ppm coordinate")
    # This is a declared reference transform, not a sign/axis correction.
    result = spectrum.copy()
    result.set_coordset(
        x=scp.Coord(
            (x - settings["reference_ppm"]) * settings["reference_mhz"],
            units="Hz",
            title="Frequency offset from declared chemical-shift reference",
            rounding=False,
            sigdigits=12,
            linearize_below=0,
        )
    )
    return result
