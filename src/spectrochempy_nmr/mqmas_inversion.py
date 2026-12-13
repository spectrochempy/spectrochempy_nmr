"""Nonnegative inversion of phased MQMAS spectra on a shift and Pq grid."""

from copy import deepcopy
from dataclasses import dataclass
from html import escape
from itertools import product

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.optimize import minimize_scalar
from scipy.optimize import nnls

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset


from ._result_display import _dataset_summary, _result_html, _result_text
from ._mqmas_response import mas_response as mas_response
from ._mqmas_response import mqmas_response as mqmas_response
from ._mqmas_response import z_filtered_3qmas_response as z_filtered_3qmas_response


class _UnavailableFitError(ValueError):
    """An otherwise configured fit has no usable numerical support."""


class _FitConvergenceError(RuntimeError):
    """A numerical solve did not converge."""


def _axis(values, name, *, grid=False):
    vector = np.asarray(values)
    if np.iscomplexobj(vector):
        raise ValueError(f"{name} must be real.")
    vector = np.array(vector, dtype=float, copy=True)
    minimum = 3 if grid else 2
    if vector.ndim != 1 or vector.size < minimum or not np.isfinite(vector).all():
        raise ValueError(
            f"{name} must be a finite vector with at least {minimum} points."
        )
    step = np.diff(vector)
    if grid:
        if not (step > 0).all() or not np.allclose(
            step, step.mean(), rtol=1e-6, atol=0
        ):
            raise ValueError(f"{name} must be increasing and uniformly spaced.")
    elif not ((step > 0).all() or (step < 0).all()):
        raise ValueError(f"{name} must be strictly monotonic.")
    vector.setflags(write=False)
    return vector


def _axes(spectrum, dimension=None):
    if not isinstance(spectrum, NDDataset) or spectrum.ndim not in (1, 2):
        raise TypeError("Expected a one- or two-dimensional NDDataset.")
    if dimension is not None and spectrum.ndim != dimension:
        raise ValueError(f"Expected a {dimension}D spectrum.")
    coordinates = (spectrum.y, spectrum.x) if spectrum.ndim == 2 else (spectrum.x,)
    if any(
        coord is None
        or coord.units is None
        or not coord.units.is_compatible_with("ppm")
        for coord in coordinates
    ):
        raise ValueError("Expected calibrated spectral coordinates in ppm.")
    return tuple(
        _axis(coord.to("ppm").data, "Spectral coordinate") for coord in coordinates
    )


@dataclass(frozen=True, eq=False)
class Kernel:
    """A matrix of signed, per-population responses on a spectral and parameter grid.

    The matrix rows follow the C ordering of the spectral axes. Columns
    enumerate isotropic shift first and Pq second. Supply axes in ppm and
    the Pq grid in MHz. The parameter axes are uniformly spaced.
    """

    axes_ppm: tuple
    shift_ppm: np.ndarray
    pq_mhz: np.ndarray
    matrix: np.ndarray

    def __post_init__(self):
        axes = tuple(_axis(axis, "Spectral coordinate") for axis in self.axes_ppm)
        shift = _axis(self.shift_ppm, "Isotropic shift grid", grid=True)
        pq = _axis(self.pq_mhz, "Pq grid", grid=True)
        if len(axes) not in (1, 2) or pq[0] < 0:
            raise ValueError("Expected one or two spectral axes and nonnegative Pq.")
        raw = np.asarray(self.matrix)
        if np.iscomplexobj(raw):
            raise ValueError("Expected a real, phase-sensitive kernel matrix.")
        matrix = np.array(raw, dtype=float, copy=True, order="C")
        shape = (np.prod([len(axis) for axis in axes]), shift.size * pq.size)
        if matrix.shape != shape or not np.isfinite(matrix).all():
            raise ValueError(f"Expected a finite kernel matrix of shape {shape}.")
        matrix.setflags(write=False)
        object.__setattr__(self, "axes_ppm", axes)
        object.__setattr__(self, "shift_ppm", shift)
        object.__setattr__(self, "pq_mhz", pq)
        object.__setattr__(self, "matrix", matrix)


def build_kernel(
    spectrum, shift_ppm, pq_mhz, response, *, asymmetry="uniform", nodes=7
):
    """Average per-population responses at fixed isotropic shift and Pq.

    `response(shift_ppm, cq_hz, eta)` returns a real array with the shape
    of the supplied spectrum, on its calibrated spectral grid. Use
    `mqmas_response`, `z_filtered_3qmas_response` or `mas_response` for PULSAR templates,
    or provide a response that replays the acquisition and processing.
    `asymmetry` is a fixed eta in [0, 1], "uniform", or "czjzek" for
    standard isotropic Czjzek weighting conditional on Pq.
    """
    axes = _axes(spectrum)
    shift = _axis(shift_ppm, "Isotropic shift grid", grid=True)
    pq = _axis(pq_mhz, "Pq grid", grid=True)
    if pq[0] < 0:
        raise ValueError("Pq must be nonnegative.")
    if isinstance(asymmetry, str):
        if asymmetry not in {"uniform", "czjzek"}:
            raise ValueError("Use uniform, czjzek or a fixed asymmetry in [0, 1].")
        if (
            isinstance(nodes, bool)
            or not isinstance(nodes, (int, np.integer))
            or nodes < 1
        ):
            raise ValueError("nodes must be a positive integer.")
        x, weights = np.polynomial.legendre.leggauss(nodes)
        eta = (x + 1) / 2
        if asymmetry == "czjzek":
            weights *= eta * (1 - eta**2 / 9) / (1 + eta**2 / 3) ** 2.5
        weights /= weights.sum()
    else:
        eta = np.array([float(asymmetry)])
        if not 0 <= eta[0] <= 1:
            raise ValueError("Fixed asymmetry must lie in [0, 1].")
        weights = np.ones(1)
    matrix = np.zeros((spectrum.size, shift.size * pq.size))
    cq_scale = 1e6 / np.sqrt(1 + eta**2 / 3)
    for index, (delta, coupling) in enumerate(product(shift, pq)):
        for e, scale, weight in zip(eta, cq_scale, weights, strict=True):
            values = np.asarray(
                response(float(delta), float(coupling * scale), float(e))
            )
            if (
                values.shape != spectrum.shape
                or np.iscomplexobj(values)
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    "The response must be real, finite and match the spectrum."
                )
            matrix[:, index] += weight * values.ravel()
    return Kernel(axes, shift, pq, matrix)


@dataclass(frozen=True, eq=False)
class FitResult:
    """Population and amplitude maps, fitted spectra and peak-relative RMS errors.

    Both maps use the primary spectrum's peak as their intensity reference.
    The MAS gain and baseline act on a peak-normalized MAS spectrum.
    Spectral predictions and residuals are in the original input units.

    Display the result directly for peak-relative RMS errors, the objective
    and named outputs. RMS uses unmasked samples and the maximum absolute
    unmasked intensity of each observation. The objective includes
    regularization; it is not an uncertainty or a convergence flag.
    Formatting preserves all numerical fields and datasets.
    """

    population: NDDataset
    amplitude: NDDataset
    reconstructed: NDDataset
    residual: NDDataset
    rms: float
    objective: float
    mas_reconstructed: NDDataset | None = None
    mas_residual: NDDataset | None = None
    mas_rms: float | None = None
    mas_gain: float | None = None
    mas_baseline: float | None = None

    def _display_fields(self):
        def number(value, *, percent=False):
            if value is None:
                return "Not reported"
            if not np.isfinite(value):
                return "Unavailable (non-finite)"
            if percent and abs(value) > np.finfo(float).max / 100:
                return f"{value:.6g} × 100 %"
            return f"{100 * value:.6g} %" if percent else f"{value:.6g}"

        has_mas = any(
            value is not None
            for value in (
                self.mas_reconstructed,
                self.mas_residual,
                self.mas_rms,
                self.mas_gain,
                self.mas_baseline,
            )
        )
        summary = [("MQMAS RMS / peak", number(self.rms, percent=True))]
        if has_mas:
            summary.append(("MAS RMS / peak", number(self.mas_rms, percent=True)))
        summary.append(("Objective (with regularization)", number(self.objective)))
        outputs = [
            (label, _dataset_summary(output))
            for label, output in (
                ("Population map (population)", self.population),
                ("Amplitude map (amplitude)", self.amplitude),
                ("MQMAS prediction (reconstructed)", self.reconstructed),
                ("MQMAS residual (residual)", self.residual),
            )
        ]
        diagnostics = [
            ("RMS reference", "Maximum absolute unmasked intensity of each observation")
        ]
        if has_mas:
            outputs.extend(
                (label, _dataset_summary(output))
                for label, output in (
                    ("MAS prediction (mas_reconstructed)", self.mas_reconstructed),
                    ("MAS residual (mas_residual)", self.mas_residual),
                )
            )
            diagnostics.extend(
                [
                    ("MAS gain (normalized model)", number(self.mas_gain)),
                    ("MAS baseline / peak", number(self.mas_baseline, percent=True)),
                ]
            )
        return summary, outputs, diagnostics

    def __repr__(self):
        return _result_text("MQMAS inversion", *self._display_fields())

    def _repr_html_(self):
        return _result_html("MQMAS inversion", *self._display_fields())


@dataclass(frozen=True, eq=False)
class ProfilePoint:
    """The best fit among the supplied widths for one profile point."""

    weight: float | None
    width_hz: float
    fit: FitResult


def _observations(spectrum, kernel, dimension):
    axes = _axes(spectrum, dimension)
    if len(axes) != len(kernel.axes_ppm) or any(
        not np.array_equal(axis, saved) for axis, saved in zip(axes, kernel.axes_ppm)
    ):
        raise ValueError("Spectrum coordinates do not match the kernel.")
    data = np.asarray(spectrum.data)
    if np.iscomplexobj(data):
        raise ValueError("Pass the phased real spectrum, including signed intensities.")
    unmasked = ~np.broadcast_to(
        np.asarray(spectrum.mask, dtype=bool), data.shape
    ).ravel()
    target = np.asarray(data.ravel()[unmasked], dtype=float)
    if not target.size or not np.isfinite(target).all() or not np.any(target):
        raise _UnavailableFitError(
            "Expected finite unmasked intensities and a nonzero peak."
        )
    peak = np.abs(target).max()
    return kernel.matrix[unmasked], target / peak, unmasked, peak


def _curvature(shape):
    count = np.prod(shape)
    identity = np.eye(count).reshape(*shape, count)
    return np.vstack(
        [
            np.diff(identity, n=2, axis=axis).reshape(-1, count) * (size - 1) ** 2
            for axis, size in enumerate(shape)
        ]
    )


def _solve(matrix, rhs, constraint):
    diagonal = np.diag(matrix).max()
    system = matrix + 1e-12 * diagonal * np.eye(rhs.size)
    if constraint is not None:
        region, mass = constraint
        norm = np.linalg.norm(region)
        region, mass = region / norm, mass / norm
        strength = 5 * diagonal
        system += strength * np.outer(region, region)
    factor = cholesky(system, lower=True)

    def solve(linear):
        try:
            return nnls(
                factor.T,
                solve_triangular(factor, linear, lower=True),
                maxiter=10 * rhs.size,
            )[0]
        except RuntimeError as error:
            raise _FitConvergenceError(str(error)) from error

    if constraint is None:
        return solve(rhs)
    target = rhs + strength * mass * region
    multiplier_scale = max(np.linalg.norm(target), diagonal * mass)

    def error(multiplier):
        weights = solve(target - multiplier * multiplier_scale * region)
        return region @ weights - mass

    start = error(0.0)
    if start == 0:
        return solve(target)
    bound = np.copysign(1.0, start)
    for _ in range(64):
        if start * error(bound) <= 0:
            break
        bound *= 2
    else:
        raise _FitConvergenceError("Could not bracket the local population constraint.")
    low, high = sorted((0.0, bound))
    multiplier = brentq(error, low, high, xtol=1e-12, rtol=1e-12)
    return solve(target - multiplier * multiplier_scale * region)


def _selection(kernel, local_region):
    shift, pq = local_region
    a, b = sorted(shift)
    c, d = sorted(pq)
    if not np.isfinite([a, b, c, d]).all():
        raise ValueError("Local population bounds must be finite.")
    s = (kernel.shift_ppm >= a) & (kernel.shift_ppm <= b)
    q = (kernel.pq_mhz >= c) & (kernel.pq_mhz <= d)
    region = np.logical_and.outer(s, q).ravel()
    if not region.any():
        raise ValueError("Local population bounds do not include any kernel cells.")
    return region


def _spectral_result(spectrum, selected, peak, predicted):
    reconstructed = spectrum.copy()
    residual = spectrum.copy()
    input_data = np.asarray(spectrum.data).ravel()
    model = np.zeros(input_data.shape, dtype=float)
    difference = np.zeros_like(model)
    model[selected] = peak * predicted
    difference[selected] = input_data[selected] - model[selected]
    reconstructed.data = model.reshape(spectrum.shape)
    residual.data = difference.reshape(spectrum.shape)
    return reconstructed, residual


def _map(data, kernel, name):
    shape = (kernel.shift_ppm.size, kernel.pq_mhz.size)
    result = NDDataset(data.reshape(shape), name=name)
    result.set_coordset(
        y=Coord(kernel.shift_ppm, units="ppm", title="isotropic chemical shift"),
        x=Coord(kernel.pq_mhz, units="MHz", title="quadrupolar product"),
    )
    return result


def fit(
    spectrum,
    kernel,
    *,
    regularization=0.1,
    normalize_columns=False,
    minimum_column_norm=0.0,
    mas=None,
    mas_kernel=None,
    mas_weight=1.0,
    local_region=None,
    local_weight=None,
):
    """Invert a signed 2D MQMAS spectrum, optionally alongside a signed MAS spectrum.

    In the joint fit, one population map predicts both experiments. A
    positive MAS gain and an additive MAS baseline are fitted separately.
    Peak-normalized residuals are averaged over unmasked pixels in each
    experiment, with the MAS RMS weighted by `mas_weight`. Regularization
    penalizes second differences on each normalized parameter axis.

    `normalize_columns=True` is available for MQMAS alone. It regularizes
    the amplitudes on unit-norm columns and converts them back to
    populations. `minimum_column_norm` is a fraction of the largest
    unmasked column norm. Joint fits retain a cell supported by either
    spectrum. Exactly invisible columns are fixed to zero.

    To constrain a sum of populations, supply `local_region=((low_ppm,
    high_ppm), (low_mhz, high_mhz))` and a nonnegative `local_weight`.
    """
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative.")
    if not 0 <= minimum_column_norm <= 1:
        raise ValueError("minimum_column_norm must lie in [0, 1].")
    if (mas is None) != (mas_kernel is None):
        raise ValueError("Supply both mas and mas_kernel for a joint fit.")
    if mas is not None and (
        normalize_columns or not np.isfinite(mas_weight) or mas_weight <= 0
    ):
        raise ValueError(
            "Joint fits use population units and require a positive MAS weight."
        )
    if (local_region is None) != (local_weight is None):
        raise ValueError("Supply both local_region and local_weight.")
    if local_weight is not None and (not np.isfinite(local_weight) or local_weight < 0):
        raise ValueError("local_weight must be finite and nonnegative.")

    q, y, selected, peak = _observations(spectrum, kernel, 2)
    norms = np.linalg.norm(q, axis=0)
    if not np.any(norms):
        raise _UnavailableFitError(
            "The MQMAS experiment has no observable kernel columns."
        )
    support = (norms > 0) & (norms >= minimum_column_norm * norms.max())
    if mas is not None:
        if not (
            np.array_equal(kernel.shift_ppm, mas_kernel.shift_ppm)
            and np.array_equal(kernel.pq_mhz, mas_kernel.pq_mhz)
        ):
            raise ValueError("MQMAS and MAS kernels must share the parameter grid.")
        k, z, mas_selected, mas_peak = _observations(mas, mas_kernel, 1)
        k_mean, z_mean = k.mean(axis=0), z.mean()
        centered = k - k_mean
        zc = z - z_mean
        visible = np.linalg.norm(centered, axis=0)
        support |= (visible > 0) & (visible >= minimum_column_norm * visible.max())
    region = _selection(kernel, local_region) if local_region is not None else None
    if local_weight == 0:
        support &= ~region
    if not support.any() or (local_weight and not (region & support).any()):
        raise _UnavailableFitError(
            "The requested fit has no observable supported columns."
        )

    scale = norms[support] if normalize_columns else np.ones(support.sum())
    design = q[:, support] / scale
    shape = (kernel.shift_ppm.size, kernel.pq_mhz.size)
    curvature = _curvature(shape)[:, support]
    penalty = (
        np.sqrt(regularization / y.size)
        * np.linalg.norm(design, ord="fro")
        / np.linalg.norm(curvature, ord="fro")
        * curvature
    )
    gram = (design.T @ design) / y.size + penalty.T @ penalty
    rhs = design.T @ y / y.size
    constraint = None
    if local_weight:
        constraint = (region[support] / scale, local_weight)
    gain = baseline = None
    if mas is None:
        coefficients = _solve(gram, rhs, constraint)
    else:
        m = centered[:, support]
        factor = mas_weight**2 / z.size
        mgram, mrhs = factor * (m.T @ m), factor * (m.T @ zc)

        def evaluate(value):
            f = _solve(gram + value**2 * mgram, rhs + value * mrhs, constraint)
            score = (
                np.mean((design @ f - y) ** 2)
                + mas_weight**2 * np.mean((value * (m @ f) - zc) ** 2)
                + np.linalg.norm(penalty @ f) ** 2
            )
            return score, f

        seed = _solve(gram, rhs, constraint)
        projected = m @ seed
        length = projected @ projected
        if length == 0 or projected @ zc <= 0:
            initial = np.linalg.norm(zc) / max(
                np.linalg.norm(m, ord="fro"), np.finfo(float).tiny
            )
        else:
            initial = (projected @ zc) / length
        if not np.isfinite(initial) or initial <= 0 or not np.any(m):
            raise _UnavailableFitError(
                "MAS gain is unidentifiable on the supported columns."
            )
        center = np.log(initial)
        for span in (3.0, 6.0):
            search = minimize_scalar(
                lambda log_gain: evaluate(np.exp(log_gain))[0],
                bounds=(center - span, center + span),
                method="bounded",
                options={"xatol": 0.015},
            )
            if search.success and abs(search.x - center) < span - 0.03:
                break
        else:
            raise _FitConvergenceError(
                "The positive MAS gain search did not reach an interior minimum."
            )
        gain = np.exp(search.x)
        _, coefficients = evaluate(gain)
        baseline = z_mean - gain * (k_mean[support] @ coefficients)

    populations = np.zeros(norms.size)
    populations[support] = coefficients / scale
    predicted = q @ populations
    reconstructed, residual = _spectral_result(spectrum, selected, peak, predicted)
    error = np.sqrt(np.mean((y - predicted) ** 2))
    objective = error**2 + np.linalg.norm(penalty @ coefficients) ** 2
    extra = {}
    if mas is not None:
        predicted_mas = gain * (k @ populations) + baseline
        mr, me = _spectral_result(mas, mas_selected, mas_peak, predicted_mas)
        mas_rms = np.sqrt(np.mean((z - predicted_mas) ** 2))
        objective += mas_weight**2 * mas_rms**2
        extra = dict(
            mas_reconstructed=mr,
            mas_residual=me,
            mas_rms=mas_rms,
            mas_gain=gain,
            mas_baseline=baseline,
        )
    return FitResult(
        population=_map(populations, kernel, "MQMAS population"),
        amplitude=_map(populations * norms, kernel, "MQMAS amplitude"),
        reconstructed=reconstructed,
        residual=residual,
        rms=error,
        objective=objective,
        **extra,
    )


def profile(spectrum, kernel, mas, mas_kernels, *, local_region, weights, **options):
    """Re-fit at each imposed weight and select the best supplied MAS width.

    `mas_kernels` maps candidate Gaussian FWHM values in Hz to kernels
    for the same spectrum and parameter grid. Results retain both residuals
    and the chosen width. On each trial, the gain and remaining population
    variables are reoptimized. Include None in weights for the free fit.
    """
    candidates = tuple((float(width), model) for width, model in mas_kernels.items())
    if not candidates or any(not np.isfinite(w) or w < 0 for w, _ in candidates):
        raise ValueError("Supply at least one finite, nonnegative MAS width.")
    points = []
    for weight in weights:
        fits = (
            (
                width,
                fit(
                    spectrum,
                    kernel,
                    mas=mas,
                    mas_kernel=model,
                    local_region=local_region if weight is not None else None,
                    local_weight=weight,
                    **options,
                ),
            )
            for width, model in candidates
        )
        width, result = min(fits, key=lambda pair: pair[1].objective)
        points.append(
            ProfilePoint(None if weight is None else float(weight), width, result)
        )
    return tuple(points)


@dataclass(frozen=True)
class _RegularizationTrial:
    regularization: float
    mqmas_only: FitResult | None
    joint: FitResult | None
    reasons: dict


def _scan_display(rows):
    joint = any("joint_mqmas_rms" in row for row in rows)
    headers = ["Regularization", "MQMAS-only RMS / peak (%)"]
    keys = ["mqmas_rms"]
    if joint:
        headers.extend(("Joint MQMAS RMS / peak (%)", "Joint MAS RMS / peak (%)"))
        keys.extend(("joint_mqmas_rms", "joint_mas_rms"))
    reasons = any(row["reasons"] for row in rows)
    if reasons:
        headers.append("Unavailable reason")
    values = []
    for row in rows:
        cells = [str(row["regularization"])]
        for key in keys:
            value = row.get(key)
            if value is None or not np.isfinite(value):
                cells.append("—")
            elif abs(value) > np.finfo(float).max / 100:
                cells.append(f"{value:.6g} × 100")
            else:
                cells.append(f"{100 * value:.6g}")
        if reasons:
            cells.append(
                "; ".join(f"{key}: {value}" for key, value in row["reasons"].items())
            )
        values.append(cells)
    return headers, values


def _scan_html(rows):
    headers, values = _scan_display(rows)
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>"
        for row in values
    )
    return (
        '<div class="scp-output" style="overflow-x:auto"><table><caption>MQMAS regularization scan</caption><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


class _RegularizationRow(dict):
    def _repr_html_(self):
        return _scan_html([self])


@dataclass(frozen=True)
class MQMASRegularizationScan:
    """Ordered trials retaining separate MQMAS-only and optional joint fits.

    ``rows`` has individual notebook display; ``to_dict()`` exports detached
    settings, raw peak-relative RMS fractions and availability codes, without
    embedding spectrum arrays. ``trials`` keeps all full FitResult objects.
    Selection and display never refit or choose a preferred regularization.
    """

    trials: tuple
    parameters: dict
    _history: tuple
    _with_mas: bool

    def __iter__(self):
        return iter(self.trials)

    def __len__(self):
        return len(self.trials)

    @property
    def history_entries(self):
        """Return detached observations, kernel grids and scan provenance."""
        return deepcopy(list(self._history))

    def to_dict(self):
        """Export exact RMS fractions, settings, strengths and failure reasons."""
        rows = []
        for trial in self.trials:
            row = {
                "regularization": trial.regularization,
                "parameters": deepcopy(self.parameters),
                "mqmas_rms": None if trial.mqmas_only is None else trial.mqmas_only.rms,
                "reasons": deepcopy(trial.reasons),
            }
            if self._with_mas:
                row.update(
                    joint_mqmas_rms=None if trial.joint is None else trial.joint.rms,
                    joint_mas_rms=None if trial.joint is None else trial.joint.mas_rms,
                )
            present = [
                row[key]
                for key in ("mqmas_rms", "joint_mqmas_rms", "joint_mas_rms")
                if key in row
            ]
            available = sum(
                value is not None and np.isfinite(value) for value in present
            )
            row["status"] = (
                "available"
                if available == len(present)
                else "partial"
                if available
                else "unavailable"
            )
            rows.append(row)
        return rows

    @property
    def rows(self):
        """Return detached dictionaries with a native one-row table."""
        return [_RegularizationRow(row) for row in self.to_dict()]

    def select(self, *, regularization):
        """Select all trials at an exact supplied strength without recomputing."""
        trials = tuple(
            trial for trial in self.trials if trial.regularization == regularization
        )
        if not trials:
            raise KeyError(regularization)
        return type(self)(
            trials, deepcopy(self.parameters), self._history, self._with_mas
        )

    def _repr_html_(self):
        return _scan_html(self.to_dict())

    def __repr__(self):
        headers, values = _scan_display(self.to_dict())
        return (
            "MQMAS regularization scan\n"
            + " | ".join(headers)
            + "\n"
            + "\n".join(" | ".join(row) for row in values)
        )


def scan_regularization(
    spectrum,
    kernel,
    *,
    regularization,
    mas=None,
    mas_kernel=None,
    mas_weight=1.0,
    minimum_column_norm=0.0,
):
    """Fit each explicit regularization strength with the existing MQMAS engine.

    Each trial runs MQMAS alone and, if MAS is supplied, the joint fit with
    default population normalization and no local population constraint.
    Remaining settings are explicit keyword arguments shared by every trial.
    RMS retains the engine's maximum absolute unmasked observation reference.
    The table alone converts fractions to percentages; precise values and full
    FitResults remain accessible. A smaller residual does not select a best
    population estimate or establish scientific validity.

    Supply a nonempty iterable of finite nonnegative numerical strengths.
    Missing MAS/kernel pairs, mismatched coordinates/grids and malformed
    settings are errors. Expected unavailable support, numerical range and
    convergence failures retain the affected fit as None with its reason;
    other exceptions propagate. Inputs and kernels are not modified.
    """
    strengths = tuple(
        value.item() if isinstance(value, np.generic) else value
        for value in regularization
    )
    if not strengths or any(
        isinstance(v, (bool, np.bool_))
        or np.ndim(v)
        or not np.isrealobj(v)
        or not np.isfinite(v)
        or v < 0
        for v in strengths
    ):
        raise ValueError("regularization requires finite nonnegative scalar strengths")
    if any(
        not np.isfinite(float(value)) or value != float(value) for value in strengths
    ):
        raise ValueError("Strengths must be exactly representable in float64")
    if (mas is None) != (mas_kernel is None):
        raise ValueError("Supply both mas and mas_kernel for a joint scan")
    if (
        not np.isfinite(mas_weight)
        or mas_weight <= 0
        or not 0 <= minimum_column_norm <= 1
    ):
        raise ValueError(
            "Supply a positive MAS weight and minimum_column_norm in [0,1]"
        )

    def validate(observation, model, dimension):
        if not isinstance(model, Kernel):
            raise TypeError("Expected an MQMAS inversion Kernel")
        axes = _axes(observation, dimension)
        if len(axes) != len(model.axes_ppm) or any(
            not np.array_equal(a, b) for a, b in zip(axes, model.axes_ppm)
        ):
            raise ValueError("Spectrum coordinates do not match the kernel")
        if np.iscomplexobj(observation.data):
            raise ValueError("Pass the phased real spectrum")

    validate(spectrum, kernel, 2)
    if mas is not None:
        validate(mas, mas_kernel, 1)
        if not (
            np.array_equal(kernel.shift_ppm, mas_kernel.shift_ppm)
            and np.array_equal(kernel.pq_mhz, mas_kernel.pq_mhz)
        ):
            raise ValueError("MQMAS and MAS kernels must share the parameter grid")
    parameters = {"mas_weight": mas_weight, "minimum_column_norm": minimum_column_norm}
    trials = []
    expected_errors = (
        _UnavailableFitError,
        _FitConvergenceError,
        FloatingPointError,
        OverflowError,
        np.linalg.LinAlgError,
    )
    for strength in strengths:
        reasons = {}

        def run(label, **options):
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    result = fit(
                        spectrum,
                        kernel,
                        regularization=strength,
                        minimum_column_norm=minimum_column_norm,
                        **options,
                    )
            except expected_errors as error:
                reasons[label] = str(error)
                return None
            if not np.isfinite(result.rms) or (
                label == "joint"
                and (result.mas_rms is None or not np.isfinite(result.mas_rms))
            ):
                reasons[label] = "Non-finite RMS returned by the fit"
            return result

        qfit = run("MQMAS only")
        joint = (
            run("joint", mas=mas, mas_kernel=mas_kernel, mas_weight=mas_weight)
            if mas is not None
            else None
        )
        trials.append(_RegularizationTrial(float(strength), qfit, joint, reasons))
    history = [{"source": "mqmas", "history": spectrum.history_entries}]
    if mas is not None:
        history.append({"source": "mas", "history": mas.history_entries})

    def grid(model):
        return {
            "axes_ppm": [axis.tolist() for axis in model.axes_ppm],
            "shift_ppm": model.shift_ppm.tolist(),
            "pq_mhz": model.pq_mhz.tolist(),
        }

    history.append(
        {
            "operation": "scan_regularization",
            "parameters": {**deepcopy(parameters), "regularization": list(strengths)},
            "mqmas_kernel": grid(kernel),
            "mas_kernel": None if mas_kernel is None else grid(mas_kernel),
            "rms_reference": "Maximum absolute unmasked intensity of each observation",
        }
    )
    return MQMASRegularizationScan(
        tuple(trials), deepcopy(parameters), tuple(history), mas is not None
    )
