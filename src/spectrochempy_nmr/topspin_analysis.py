"""Saved 1D analysis CLI, also callable by a short native xpy3 script."""

import argparse
import importlib.metadata
import json
import sys


def main(argv=None):
    """Read the selection or a pdata path; optionally fit the declared model."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--current", action="store_true", help="Use Bruker Python API")
    source.add_argument(
        "--pdata", help="Saved processed 1D directory; no TopSpin needed"
    )
    source.add_argument(
        "--demo", action="store_true", help="Synthetic fit, NOT experimental validation"
    )
    parser.add_argument(
        "--settings", help="Explicit JSON PULSAR settings (required for demo)"
    )
    parser.add_argument(
        "--output", required=True, help="New directory outside source experiment"
    )
    args = parser.parse_args(argv)
    if args.demo and not args.settings:
        parser.error("--demo requires --settings")
    try:
        import matplotlib

        matplotlib.use("Agg")
        from spectrochempy_nmr.analysis_output import prepare_output, write_results
        from spectrochempy_nmr.pulsar_fit import (
            central_model,
            fit_central_transition,
            frequency_offsets,
            read_saved_1d,
            validate_settings,
        )

        settings = None
        if args.settings:
            with open(args.settings) as stream:
                settings = validate_settings(json.load(stream))
        pdata, version = args.pdata, None
        if args.current:
            from spectrochempy_nmr.topspin import current_dataset

            pdata, version = current_dataset()
        if args.demo:
            import numpy as np
            import spectrochempy as scp

            step = settings["spectral_width_hz"] / (settings["points"] - 1)
            axis = scp.Coord(
                -settings["spectral_width_hz"] / 2
                + (np.arange(settings["points"]) + 0.5) * step,
                units="Hz",
            )
            truth = {"ampl": 1.2, "cq": 2.6e6, "eta": 0.55, "shift": 725, "fwhm": 115}
            observed = scp.NDDataset(
                central_model(settings)(axis, **truth), coordset=[axis]
            )
            provenance = {
                "kind": "same-model synthetic recovery, not experimental",
                "truth": truth,
            }
        else:
            observed, provenance = read_saved_1d(pdata)
            provenance["topspin_version"] = version
            if args.current:
                try:
                    sdk_version = importlib.metadata.version("bruker-nmr-api")
                except importlib.metadata.PackageNotFoundError:
                    sdk_version = None
                provenance["bruker_nmr_api_version"] = sdk_version
            if settings is not None:
                if observed.meta.nuc1 is None or observed.meta.nuc1[-1] != "27Al":
                    raise ValueError(
                        "Selected nucleus is not 27Al; refuse quadrupolar model"
                    )
                observed = frequency_offsets(observed, settings)
        # Reserve only after input/config validation. Existing results are never overwritten.
        directory = prepare_output(args.output, pdata)
        fit = None
        if settings is not None:
            observed, fit = fit_central_transition(observed, settings)
        report = write_results(directory, observed, provenance, settings, fit)
        print(f"Results: {directory / 'report.json'}")
        if fit is not None:
            print(fit.script)
            if (
                report["diagnostics"].get("physical_stationarity_status")
                == "not_satisfied"
            ):
                print(
                    "Warning: solver termination did not establish physical stationarity"
                )
            if not report["diagnostics"].get("success", False):
                print(
                    "Optimizer did not converge; inspect diagnostics", file=sys.stderr
                )
                return 1
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports failures with nonzero status
        print(f"NMR analysis failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
