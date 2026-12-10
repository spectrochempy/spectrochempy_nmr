"""A small, unit-aware PFG workflow for prepared spectra and Bruker diffSte."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

import spectrochempy as scp
from spectrochempy.core.units import DimensionalityError
from spectrochempy_nmr._result_display import (
    _dataset_summary,
    _result_html,
    _result_text,
)


def _b_coord(values, count):
    if isinstance(values, scp.Coord):
        coord = scp.Coord(values.data, units=values.units, rounding=False, sigdigits=15)
        coord.mask = values.mask
    elif hasattr(values, "units") and hasattr(values, "magnitude"):
        coord = scp.Coord(
            values.magnitude, units=values.units, rounding=False, sigdigits=15
        )
    else:
        raise ValueError("Supply b as a Coord or quantity with units of s/m^2")
    try:
        coord = coord.to("s/m^2")
    except (ValueError, TypeError, DimensionalityError) as exc:
        raise ValueError(
            "Diffusion weights b must have units compatible with s/m^2"
        ) from exc
    if np.iscomplexobj(coord.data):
        raise ValueError("Diffusion weights b must be real")
    data = np.asarray(coord.data, dtype=float)
    if (
        np.any(coord.mask)
        or data.ndim != 1
        or data.size != count
        or not np.isfinite(data).all()
        or np.any(data < 0)
        or np.unique(data).size < 4
    ):
        raise ValueError(
            "Supply one finite nonnegative b per spectrum, "
            "with at least four distinct values"
        )
    coord.title = "Diffusion weighting"
    coord.meta["units_source"] = "explicit s/m^2 conversion"
    return coord


def _exported_b(path):
    try:
        root = ElementTree.parse(path / "diff.xml").getroot()
    except (FileNotFoundError, ElementTree.ParseError) as exc:
        raise ValueError(
            "Keep diff.xml with the diffSte acquisition, "
            "or supply calibrated b with units"
        ) from exc
    if root.findtext("pulprog") != "diffSte":
        raise ValueError(
            "Automatic b reading supports Bruker diffSte only; "
            "supply calibrated b with units"
        )
    rows = root.findall("./XValues/X")
    try:
        indices = [int(row.attrib["i"]) for row in rows]
        values = [float(row.attrib["B"]) for row in rows]
        count = int(root.findtext("nXValues"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("diff.xml must contain indexed diffusion weights B") from exc
    if indices != list(range(count)) or len(values) != count:
        raise ValueError("diff.xml row indices must match the acquired spectrum order")
    return scp.Coord(values, units="s/m^2", rounding=False, sigdigits=15)


def _validate_spectra(spectra):
    if spectra.ndim != 2 or spectra.shape[0] < 4 or spectra.shape[1] < 2:
        raise ValueError(
            "Diffusion requires a two-dimensional series of at least four spectra"
        )
    if np.iscomplexobj(spectra.data):
        raise ValueError(
            "Supply phased, real spectra; inspect the phase before fitting"
        )
    if np.any(spectra.mask) or not np.isfinite(spectra.data).all():
        raise ValueError("Diffusion spectra must contain finite, unmasked values")
    if spectra.x is None or spectra.x.units != scp.ur.ppm:
        raise ValueError("The direct spectral axis must be in ppm")
    x = np.asarray(spectra.x.data, dtype=float)
    steps = np.diff(x)
    if not np.isfinite(x).all() or not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError("The ppm axis must be finite and strictly monotonic")
    if not np.allclose(steps, steps[0], rtol=1e-5, atol=0):
        raise ValueError("PFG area summation requires a uniformly spaced ppm axis")


def _decay(x, amplitude, rate):
    return amplitude * np.exp(-x * rate)


def _quantity_text(value):
    if value is None:
        return "Not reported"
    magnitude = getattr(value, "magnitude", value)
    if not np.isfinite(magnitude):
        return "Unavailable (non-finite)"
    if hasattr(value, "units"):
        return f"{value:.6g~P}"
    return f"{value:.6g} (units not specified)"


def _range_text(values, units):
    if not np.isfinite(values).all():
        return "Unavailable (non-finite)"
    unit = f"{units:~P}" if units is not None else "units not specified"
    return f"{min(values):.6g}–{max(values):.6g} {unit}"


def _status_text(value, yes, no):
    return "Not reported" if value is None else yes if value else no


def _diffusion_provenance(provenance):
    fields = [
        (label, str(provenance[key]))
        for key, label in (
            ("spectra_source", "Spectra source"),
            ("b_source", "Diffusion weights source"),
            ("model", "Model"),
            ("integration", "Area integration"),
            ("method", "Inversion method"),
            ("map_convention", "Map convention"),
        )
        if key in provenance
    ]
    if "region_ppm" in provenance:
        fields.insert(
            0, ("Requested region", _range_text(provenance["region_ppm"], scp.ur.ppm))
        )
    return fields


@dataclass(frozen=True)
class DiffusionFit:
    """A single-band monoexponential fit, I(b) = I0 exp(-b D).

    Attributes
    ----------
    D : Quantity
        Nonnegative apparent diffusion coefficient in m²/s.
    I0 : Quantity
        Fitted area at zero diffusion weighting, in the measured area units.
    areas, fitted, residual : NDDataset
        Measured areas, reconstructed areas, and measured minus reconstructed
        areas, on the same b axis in s/m². The fit is unweighted, without offset.
    rmse : Quantity
        Root mean squared residual, in the area units.
    provenance : dict
        Source of the b axis and the processing/integration choices.
    diagnostics : dict
        Optimizer diagnostics, including success and a boundary flag. No
        uncertainty on D or independent gradient calibration is inferred.

    Display the result directly in a notebook for a compact summary. Formatting
    leaves all quantities, datasets, diagnostics and provenance unchanged.
    """

    D: object
    I0: object
    areas: object
    fitted: object
    residual: object
    rmse: object
    provenance: dict
    diagnostics: dict

    def _display_fields(self):
        diagnostics = self.diagnostics
        summary = [
            (
                "Fit",
                _status_text(
                    diagnostics.get("success"), "Converged", "Did not converge"
                ),
            ),
            ("Apparent diffusion coefficient (D)", _quantity_text(self.D)),
            ("Area at zero weighting (I0)", _quantity_text(self.I0)),
            ("Root mean square residual", _quantity_text(self.rmse)),
        ]
        if diagnostics.get("at_lower_bound"):
            summary.append(("D near zero limit", "Yes"))
        outputs = [
            (label, _dataset_summary(output))
            for label, output in (
                ("Measured areas (areas)", self.areas),
                ("Fitted areas (fitted)", self.fitted),
                ("Area residual (residual)", self.residual),
            )
        ]
        details = [
            ("Solver message", str(diagnostics.get("message", "Not reported"))),
            ("Function evaluations", str(diagnostics.get("nfev", "Not reported"))),
            (
                "D near zero limit",
                _status_text(diagnostics.get("at_lower_bound"), "Yes", "No"),
            ),
        ]
        return summary, outputs, details, _diffusion_provenance(self.provenance)

    def __repr__(self):
        return _result_text("Diffusion fit", *self._display_fields())

    def _repr_html_(self):
        return _result_html("Diffusion fit", *self._display_fields())

    def plot(self, **kwargs):
        """Display measured/fitted areas and the residual in two panels."""
        order = np.argsort(self.areas.x.data)
        axis = self.areas.x[order]
        curves = scp.NDDataset(
            np.vstack([self.areas.data[order], self.fitted.data[order]]),
            coordset=[scp.Coord(labels=["Measured", "Fit"]), axis],
            units=self.areas.units,
            title="Integrated area",
        )
        residual = scp.NDDataset(
            self.residual.data[order][None, :],
            coordset=[scp.Coord(labels=["Residual"]), axis.copy()],
            units=self.residual.units,
            title="Area residual",
        )
        kwargs.setdefault("ylabel", f"Area / {self.areas.units:~P}")
        kwargs.setdefault("figsize", (8, 6))
        return scp.multiplot(
            [curves, residual],
            nrow=2,
            ncol=1,
            labels=["Measured (blue) and fitted (orange) areas", "Residual"],
            **kwargs,
        )


@dataclass(frozen=True)
class DOSYResult:
    """Experimental nonnegative diffusion map on a uniform log-D grid.

    ``map`` contains signal amplitude per log-D bin, not a probability
    density. ``measured``, ``fitted`` and ``residual`` retain the measured
    b/ppm axes. ``diagnostics`` includes signal at the grid boundaries.
    No diffusion resolution, component count or uncertainty is inferred.
    The notebook summary shows the grid, residual error and largest fraction
    in the two edge bins; full diagnostic arrays remain in ``diagnostics``.
    """

    map: object
    measured: object
    fitted: object
    residual: object
    provenance: dict
    diagnostics: dict

    def _display_fields(self):
        diagnostics = self.diagnostics
        rmse = diagnostics.get("rmse")
        if rmse is not None and self.residual.units is not None:
            rmse = scp.ur.Quantity(rmse, self.residual.units)
        summary = [
            (
                "Inversion",
                _status_text(diagnostics.get("success"), "Completed", "Not completed"),
            ),
            ("Diffusion grid", _range_text(self.map.y.data[[0, -1]], self.map.y.units)),
            ("Log-D bins", str(self.map.shape[0])),
            ("Spectral range", _range_text(self.map.x.data[[0, -1]], self.map.x.units)),
            ("Root mean square residual", _quantity_text(rmse)),
        ]
        boundary = diagnostics.get("boundary_fraction")
        fraction = "Not reported"
        if boundary is not None:
            boundary = np.asarray(boundary)
            if boundary.size:
                fraction = (
                    f"{100 * float(boundary.max()):.3g} %"
                    if np.isfinite(boundary).all()
                    else "Unavailable (non-finite)"
                )
        summary.append(("Largest edge-bin signal fraction", fraction))
        outputs = [
            (label, _dataset_summary(output))
            for label, output in (
                ("Signal per log-D bin (map)", self.map),
                ("Measured series (measured)", self.measured),
                ("Reconstructed series (fitted)", self.fitted),
                ("Series residual (residual)", self.residual),
            )
        ]
        details = [
            (
                "Regularization",
                str(self.provenance.get("regularization", "Not reported")),
            ),
            (
                "Edge-bin fraction",
                "First and last D bins, largest fraction across spectral columns",
            ),
        ]
        return summary, outputs, details, _diffusion_provenance(self.provenance)

    def __repr__(self):
        return _result_text("DOSY map", *self._display_fields())

    def _repr_html_(self):
        return _result_html("DOSY map", *self._display_fields())

    def plot(self, **kwargs):
        """Plot chemical shift horizontally and diffusion vertically."""
        kwargs.setdefault("method", "contour")
        kwargs.setdefault("yscale", "log")
        kwargs.setdefault("colorbar", True)
        kwargs.setdefault("start", 0.05)
        kwargs.setdefault("nlevels", 12)
        return self.map.plot(**kwargs)


class Diffusion:
    """Measure an apparent diffusion coefficient from a PFG series.

    Parameters
    ----------
    source : path-like or NDDataset
        A Bruker diffSte acquisition folder (or its ``ser`` file), or a series
        of already phased, real spectra with a uniformly spaced ppm axis.
        Rows correspond to diffusion weights; no Fourier transform is applied
        to that series axis.
    b : Coord or Quantity, optional
        One calibrated diffusion weight per row, convertible to s/m². Bare
        numbers are refused. For a diffSte folder, the default reads the B
        table in ``diff.xml`` in acquired row order. These are exported values,
        not a new calibration of the gradients. Prepared spectra require b.

    Notes
    -----
    ``fit`` measures one apparent D; ``dosy`` constructs an experimental
    nonnegative diffusion map.
    Automatic raw processing is currently limited to Bruker diffSte QF series
    with DQD direct acquisition, known digital delay and saved phase.
    """

    def __init__(self, source, *, b=None):
        self._raw = None
        self._spectra = None
        self._processing = {}
        if isinstance(source, scp.NDDataset):
            _validate_spectra(source)
            self._spectra = source.copy()
            self._b = _b_coord(b, source.shape[0])
            self._source = {"b_source": "caller", "spectra_source": "prepared spectra"}
        else:
            from . import read

            path = Path(source).expanduser()
            path = path.parent if path.name == "ser" else path
            raw = read(path / "ser", remove_digital_filter=False)
            if raw is None or raw.ndim != 2 or not np.iscomplexobj(raw.data):
                raise ValueError(
                    "Expected one complex Bruker SER trace per diffusion weight"
                )
            acquisition = raw.meta.get("source_metadata", {}).get("acqus", {})
            indirect = raw.meta.get("source_metadata", {}).get("acqu2s", {})
            if (
                acquisition.get("PULPROG") != "diffSte"
                or acquisition.get("AQ_mod") != 3
                or indirect.get("FnMODE") != 1
            ):
                raise ValueError(
                    "Raw diffusion processing supports Bruker diffSte with QF "
                    "rows and DQD F2; supply prepared spectra and calibrated b "
                    "for other sequences"
                )
            self._b = _b_coord(_exported_b(path) if b is None else b, raw.shape[0])
            self._raw = raw
            self._source = {
                "b_source": str(path / "diff.xml") if b is None else "caller",
                "spectra_source": str(path / "ser"),
                "sequence": "diffSte",
            }
        self._set_b()

    def _set_b(self):
        if self._spectra is not None:
            self._spectra.y = self._b.copy()
            readonly = self._spectra.meta.readonly
            self._spectra.meta.readonly = False
            self._spectra.meta["diffusion"] = {
                **self._source,
                "processing": dict(self._processing),
            }
            self._spectra.meta.readonly = readonly

    @property
    def b(self):
        """Diffusion weights in s/m², returned as a copy."""
        return self._b.copy()

    def process(self, *, size=65536, lb=0.0, phc0=None, phc1=None):
        """Transform only F2 and apply one phase to all rows.

        ``size`` is the FFT size, without truncating acquired samples. ``lb``
        is exponential broadening in Hz (a number or quantity). Phase values
        are in degrees and default to the saved phase. The integer digital
        delay is removed in time; its fractional remainder is corrected on
        the final FFT grid. Repeated calls start from the original SER.
        Prepared spectra are returned unchanged; processing options apply
        only to a raw acquisition.
        """
        if self._raw is None:
            return self._spectra.copy()
        from .processing.bruker_filter import resolve_bruker_delay
        from .processing.digital_filter import correct_delay_time

        if (
            isinstance(size, (bool, np.bool_))
            or not isinstance(size, (int, np.integer))
            or size < self._raw.shape[-1]
        ):
            raise ValueError(
                "size must be an integer at least as large as the acquired F2 trace"
            )
        delay, delay_source = resolve_bruker_delay(self._raw, None)
        if not np.isfinite(delay) or delay < 0 or delay + 2 >= self._raw.shape[-1]:
            raise ValueError("Invalid digital group delay for this F2 trace")
        broadening = (
            scp.ur.Quantity(lb, "Hz") if not hasattr(lb, "units") else lb.to("Hz")
        )
        if not np.isfinite(broadening.magnitude) or broadening.magnitude < 0:
            raise ValueError("lb must be a finite nonnegative broadening in Hz")
        phases = []
        for name, override in (("phc0", phc0), ("phc1", phc1)):
            stored = self._raw.meta.get(name)
            value = (
                override if override is not None else (stored[-1] if stored else None)
            )
            if value is None:
                raise ValueError(f"No saved {name}; supply a common phase in degrees")
            value = value.to("degree").magnitude if hasattr(value, "units") else value
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            phases.append(float(value))
        corrected = correct_delay_time(self._raw.data, delay)
        fid = self._raw[:, : corrected.shape[-1]].copy()
        fid.data = corrected
        readonly = fid.meta.readonly
        fid.meta.readonly = False
        for name, value in (
            ("phased", True),
            ("phc0", 0 * scp.ur.degree),
            ("phc1", 0 * scp.ur.degree),
            ("exptc", 0),
            ("pivot", 0),
            ("physical_pivots", False),
        ):
            values = list(fid.meta.get(name) or [value] * fid.ndim)
            values[-1] = value
            fid.meta[name] = values
        fid.meta.readonly = readonly
        if broadening.magnitude:
            fid = fid.em(lb=broadening, dim="x")
        fft = fid.fft(dim="x", size=int(size))
        fraction = delay - np.floor(delay)
        spectra = fft.pk(
            dim="x",
            pivot=0,
            phc0=(phases[0] - 180 * fraction) * scp.ur.degree,
            phc1=(phases[1] + 360 * fraction) * scp.ur.degree,
        ).real
        _validate_spectra(spectra)
        self._processing = {
            "fft_size": int(size),
            "lb_hz": float(broadening.magnitude),
            "phc0_deg": phases[0],
            "phc1_deg": phases[1],
            "group_delay_points": float(delay),
            "delay_source": delay_source,
        }
        readonly = spectra.meta.readonly
        spectra.meta.readonly = False
        acquisition = dict(spectra.meta.get("acquisition", {}))
        acquisition["digital_filter"] = {
            "applied": True,
            "group_delay_points": float(delay),
            "delay_source": delay_source,
            "method": "integer time correction and fractional F2 phase",
        }
        spectra.meta["acquisition"] = acquisition
        spectra.meta.readonly = readonly
        self._spectra = spectra
        self._set_b()
        return self._spectra.copy()

    def dosy(self, *, region, D, points=80, regularization=1e-3):
        """Build an experimental diffusion map with nonnegative amplitudes.

        Parameters
        ----------
        region : pair of float
            Chemical-shift limits in ppm, in either order, nearest bins inclusive.
        D : pair of float or Quantity
            Positive increasing diffusion limits, in m²/s for bare numbers.
            A quantity convertible to m²/s is also accepted.
        points : int, optional
            Number of equally spaced log-D bins (default 80, minimum 8).
        regularization : float, optional
            Positive ridge penalty (default 0.001). The objective per ppm
            column is mean((K @ a - signal)**2) + regularization * sum(a**2),
            with K = exp(-b * D), a >= 0. The same settings apply to every
            column, without row normalization, clipping or baseline correction.

        Returns
        -------
        DOSYResult
            Map amplitudes per log-D bin, reconstruction, residual and grid
            boundary diagnostics. This fixed regularization is a numerical
            choice, not an automatic estimate of noise or resolving power.
        """
        from scipy.optimize import nnls

        bounds = D.to("m^2/s").magnitude if hasattr(D, "to") else D
        bounds = np.asarray(bounds, dtype=float)
        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or not 0 < bounds[0] < bounds[1]
        ):
            raise ValueError("D must contain two positive increasing limits in m^2/s")
        if (
            isinstance(points, bool)
            or not isinstance(points, (int, np.integer))
            or points < 8
        ):
            raise ValueError("points must be an integer of at least 8")
        if (
            not np.isscalar(regularization)
            or not np.isfinite(regularization)
            or regularization <= 0
        ):
            raise ValueError("regularization must be a finite positive number")
        if self._spectra is None:
            self.process()
        start, stop, low, high = self._region(region)
        measured = self._spectra[:, start : stop + 1].copy()
        values = np.asarray(measured.data, dtype=float)
        if values[np.argmin(self._b.data)].max() <= 0:
            raise ValueError("Check the phase: no positive signal at the lowest b")
        grid = np.geomspace(*bounds, points)
        kernel = np.exp(-self._b.data[:, None] * grid[None, :])
        # Scale the data term by row count so the penalty has the documented
        # meaning independently of the number of acquired gradients.
        nrows, ncolumns = values.shape
        matrix = np.vstack(
            [kernel / np.sqrt(nrows), np.sqrt(regularization) * np.eye(points)]
        )
        amplitudes = np.empty((points, ncolumns))
        for column in range(ncolumns):
            scale = float(np.max(np.abs(values[:, column])))
            if scale == 0:
                amplitudes[:, column] = 0
                continue
            target = np.r_[values[:, column] / scale / np.sqrt(nrows), np.zeros(points)]
            try:
                amplitudes[:, column] = (
                    nnls(matrix, target, maxiter=10 * points)[0] * scale
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"DOSY inversion failed at ppm column {column}"
                ) from exc
        axis = scp.Coord(
            grid,
            units="m^2/s",
            title="Diffusion coefficient",
            rounding=False,
            sigdigits=15,
        )
        distribution = scp.NDDataset(
            amplitudes,
            coordset=[axis, measured.x.copy()],
            units=measured.units,
            title="Signal per log-D bin",
        )
        fitted = measured.copy()
        fitted.data = kernel @ amplitudes
        fitted.title = "Reconstructed diffusion series"
        residual = measured - fitted
        residual.title = "DOSY residual"
        totals = amplitudes.sum(axis=0)
        boundary = np.divide(
            amplitudes[[0, -1]].sum(axis=0),
            totals,
            out=np.zeros_like(totals),
            where=totals > 0,
        )
        provenance = {
            **self._source,
            "processing": dict(self._processing),
            "region_ppm": (low, high),
            "method": "nonnegative ridge, exp(-b*D), no offset",
            "regularization": float(regularization),
            "D_limits_m2_s": bounds.tolist(),
            "points": int(points),
            "map_convention": "amplitude per uniform log-D bin",
        }
        for dataset in (distribution, measured, fitted, residual):
            readonly = dataset.meta.readonly
            dataset.meta.readonly = False
            dataset.meta["diffusion"] = provenance.copy()
            dataset.meta.readonly = readonly
        return DOSYResult(
            distribution,
            measured,
            fitted,
            residual,
            provenance,
            {
                "success": True,
                "boundary_fraction": boundary,
                "rmse": float(np.sqrt(np.mean(residual.data**2))),
            },
        )

    def _region(self, region):
        """Resolve an inclusive nearest-bin region on prepared spectra."""
        bounds = np.asarray(region, dtype=float)
        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or bounds[0] == bounds[1]
        ):
            raise ValueError("region must contain two different finite ppm limits")
        x = np.asarray(self._spectra.x.data, dtype=float)
        low, high = sorted(bounds)
        if low < x.min() or high > x.max():
            raise ValueError("region lies outside the measured ppm axis")
        start, stop = sorted(int(np.argmin(np.abs(x - value))) for value in bounds)
        if stop <= start:
            raise ValueError("region must span at least two spectral points")
        return start, stop, float(low), float(high)

    def fit(self, *, region):
        """Integrate a ppm band and fit I(b) = I0 exp(-b D).

        ``region=(low, high)`` gives two ppm limits in either order. The
        nearest bins are included at both ends. Areas use equal bin weights
        times the positive ppm spacing. No baseline correction or per-row
        normalization is applied. Inspect the spectra before fitting.
        Returns a :class:`DiffusionFit` with D, measured/fitted areas and
        residual. If needed, call ``process`` first with your phase settings.
        """
        if self._spectra is None:
            self.process()
        spectra = self._spectra
        bounds = np.asarray(region, dtype=float)
        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or bounds[0] == bounds[1]
        ):
            raise ValueError("region must contain two different finite ppm limits")
        x = np.asarray(spectra.x.data, dtype=float)
        low, high = sorted(bounds)
        if low < x.min() or high > x.max():
            raise ValueError("region lies outside the measured ppm axis")
        start, stop = sorted(int(np.argmin(np.abs(x - value))) for value in bounds)
        if stop <= start:
            raise ValueError("region must span at least two spectral points")
        values = spectra.data[:, start : stop + 1].sum(axis=1) * abs(x[1] - x[0])
        scale = float(np.max(np.abs(values)))
        if scale == 0 or values[np.argmin(self._b.data)] <= 0:
            raise ValueError(
                "The selected band must have a positive area at the lowest b; "
                "check the phase and baseline"
            )
        bscale = float(np.max(self._b.data))
        data = scp.NDDataset(
            values / scale,
            coordset=[scp.Coord(self._b.data / bscale, rounding=False, sigdigits=15)],
        )
        optimizer = scp.Optimize(usermodels={"pfg_decay": _decay})
        optimizer.script = """
MODEL: diffusion
shape: pfg_decay
$ amplitude: 1, 0, none
$ rate: 1, 0, none
"""
        result = optimizer.fit(data).result
        diagnostics = dict(result.diagnostics)
        if not diagnostics["success"]:
            raise RuntimeError(f"Diffusion fit failed: {diagnostics['message']}")
        rate = float(optimizer.fp["rate_diffusion"])
        amplitude = float(optimizer.fp["amplitude_diffusion"]) * scale
        predicted = amplitude * np.exp(-self._b.data / bscale * rate)
        units = spectra.units * scp.ur.ppm if spectra.units is not None else scp.ur.ppm
        areas = scp.NDDataset(
            values, coordset=[self._b.copy()], units=units, title="Integrated area"
        )
        fitted = scp.NDDataset(
            predicted, coordset=[self._b.copy()], units=units, title="Fitted area"
        )
        residual = areas - fitted
        residual.title = "Area residual"
        provenance = {
            **self._source,
            "processing": dict(self._processing),
            "region_ppm": (float(low), float(high)),
            "integration": "inclusive nearest bins, equal weights times ppm spacing",
            "model": "I0 * exp(-b * D), unweighted, no offset",
        }
        for curve in (areas, fitted, residual):
            curve.meta["diffusion"] = provenance.copy()
        diagnostics["at_lower_bound"] = rate < 1e-6
        return DiffusionFit(
            D=rate / bscale * scp.ur("m^2/s"),
            I0=amplitude * units,
            areas=areas,
            fitted=fitted,
            residual=residual,
            rmse=float(np.sqrt(np.mean((values - predicted) ** 2))) * units,
            provenance=provenance,
            diagnostics=diagnostics,
        )
