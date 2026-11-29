"""Saved, nonblocking presentation for the minimal PULSAR workflow."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np

from spectrochempy_nmr.pulsar_fit import PARAMETER_UNITS, validate_spectrum


def prepare_output(directory, source=None):
    """Reserve a new output directory outside the entire source experiment."""
    directory = Path(directory).resolve()
    if source is not None:
        experiment = Path(source).resolve().parent.parent
        if directory == experiment or experiment in directory.parents:
            raise ValueError("Output must be outside the source experiment")
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def write_results(directory, observed, provenance, settings=None, fit=None):
    """Write strict JSON, CSV and PNG; never export covariance uncertainties."""
    import matplotlib.pyplot as plt
    import spectrochempy as scp

    x, y = validate_spectrum(observed)
    report = {
        "schema": "spectrochempy-nmr/topspin-analysis/1",
        "provenance": provenance,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "spectrochempy",
                "spectrochempy-nmr",
                "nmrglue-ng",
                "numpy",
                "scipy",
            )
        },
        "python": platform.python_version(),
        "settings": settings,
        "implementation_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "pulsar_fit.py",
                "analysis_output.py",
                "topspin.py",
                "topspin_analysis.py",
                "topspin_writer.py",
            )
        },
        "coordinate_unit": str(observed.x.units),
        "intensity_unit": str(observed.units),
        "points": int(x.size),
        "baseline": "none; must already be appropriate for this model",
        "normalization": "none beyond input reader scaling",
        "statistical_uncertainties": None,
    }
    directory = Path(directory)
    figure = None
    try:
        if fit is None:
            ax = observed.plot(method="pen")
            figure = ax.figure
            np.savetxt(
                directory / "spectrum.csv",
                np.column_stack((x, y)),
                delimiter=",",
                header=f"axis_{observed.x.units},observation",
                comments="",
            )
        else:
            result = fit.result
            model = np.asarray(result.fitted.data).reshape(-1)
            residual = y - model
            if model.size != y.size or not np.isfinite(model).all():
                raise ValueError("Invalid fitted model")
            report.update(
                {
                    "optimized_script": fit.script,
                    "optimized_parameters": {
                        name: {
                            "value": float(fit.fp[f"{name}_central"]),
                            "unit": unit,
                            "fixed": len(settings["parameters"][name]) == 1,
                            "bounds": settings["parameters"][name][1:] or None,
                        }
                        for name, unit in PARAMETER_UNITS.items()
                    },
                    "parameter_units": PARAMETER_UNITS,
                    "simulator_bin_width_hz": settings["spectral_width_hz"]
                    / (settings["points"] - 1),
                    "diagnostics": {
                        k: result.diagnostics[k]
                        for k in (
                            "success",
                            "status",
                            "message",
                            "ncalls",
                            "niter",
                            "rmse",
                            "rss",
                            "physical_stationarity_status",
                        )
                        if k in result.diagnostics
                    },
                    "residual_convention": "observation - model",
                    "interpolation": "linear; simulator left edges + half-bin; zero fill",
                    "identifiability": "No confidence intervals; convergence does not establish uniqueness or model suitability",
                }
            )
            np.savetxt(
                directory / "fit.csv",
                np.column_stack((x, y, model, residual)),
                delimiter=",",
                header="offset_Hz,observation,model,residual",
                comments="",
            )
            figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
            scp.plot_multiple(
                [observed, result.fitted.squeeze()],
                ax=axes[0],
                method="pen",
                labels=["Observation", "PULSAR fit"],
                legend="best",
            )
            result.residuals.squeeze().plot(ax=axes[1], method="pen")
            axes[0].set_xlabel("")
            axes[0].set_ylabel(f"Intensity ({observed.units or 'arbitrary units'})")
            axes[1].set_ylabel("Residual")
            axes[1].set_xlabel("Frequency offset / Hz")
            figure.tight_layout()
        figure.savefig(directory / "spectrum.png", dpi=140, bbox_inches="tight")
        # allow_nan=False intentionally rejects invalid diagnostics instead of
        # publishing a non-standard JSON report or inventing null uncertainties.
        (directory / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    finally:
        if figure is not None:
            plt.close(figure)
    return report
