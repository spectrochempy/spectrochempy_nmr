"""Autophase complex 1D NMR spectra and optionally correct their real baseline."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING

import numpy as np

from spectrochempy import Baseline
from spectrochempy import CoordSet
from spectrochempy import NDDataset
from spectrochempy import ur
from spectrochempy.utils.print import DisplayItem, DisplaySection, _render_sections
from spectrochempy.core.dataset.nddataset import _history_selection_value
from spectrochempy_nmr import _check_nmrglue_installation


if TYPE_CHECKING:
    from nmrglue.process.proc_autophase import PhaseEstimate


@dataclass(frozen=True)
class AutoPhaseResult:
    """Estimate, phased complex spectrum, and optional real baseline outputs.

    Display the result directly in a notebook for correction angles, output
    availability and solver diagnostics. Angles describe the relative correction
    on the input grid: p0 at index zero and p1 across the full grid, in degrees.
    Scores retain the estimator's definition (dimensionless for ACME, degrees
    for DISPA); the result does not store the method or infer score units.
    Display formatting leaves the estimate and output datasets unchanged.
    """

    estimate: PhaseEstimate
    phased: NDDataset | None
    baseline: NDDataset | None = None
    corrected: NDDataset | None = None

    def _display_fields(self):
        estimate = self.estimate
        summary = [
            ("Estimation", "Converged" if estimate.success else "Did not converge"),
            ("Phase at index zero (p0)", f"{estimate.p0:.6g} °"),
            ("Phase across the full grid (p1)", f"{estimate.p1:.6g} °"),
        ]
        outputs = []
        for label, output in (
            ("Complex spectrum (phased)", self.phased),
            ("Real baseline (baseline)", self.baseline),
            ("Corrected real spectrum (corrected)", self.corrected),
        ):
            if output is None:
                value = "Not produced"
            else:
                units = (
                    f"{output.units:~P}"
                    if output.units is not None
                    else "units not specified"
                )
                value = f"NDDataset — shape {output.shape}, {units}"
            outputs.append((label, value))
        diagnostics = [
            ("Solver message", str(estimate.message)),
            ("Score before", f"{estimate.score_before:.6g}"),
            ("Score after", f"{estimate.score_after:.6g}"),
            ("Function evaluations", str(estimate.nfev)),
        ]
        return summary, outputs, diagnostics

    def __repr__(self):
        summary, outputs, diagnostics = self._display_fields()
        lines = ["Automatic phase correction"]
        lines.extend(f"  {key}: {value}" for key, value in summary + outputs)
        lines.extend(f"  {key}: {value}" for key, value in diagnostics)
        return "\n".join(lines)

    def _repr_html_(self):
        summary, outputs, diagnostics = self._display_fields()
        sections = [
            DisplaySection(
                role,
                title,
                [
                    # Escape here: supported older Core renderers treat field
                    # values as HTML, while newer ones escape them themselves.
                    DisplayItem(
                        "html",
                        '<div class="scp-output section" style="display:grid;'
                        "grid-template-columns:minmax(0,1fr) auto minmax(0,1.4fr);"
                        'gap:0.5em;overflow-wrap:anywhere">'
                        f'<div class="attr-name">{escape(key)}</div><div>:</div>'
                        f'<div class="attr-value">{escape(value)}</div></div>',
                    )
                    for key, value in fields
                ],
            )
            for role, title, fields in (
                ("summary", "", summary),
                ("data", "Outputs", outputs),
                ("data", "Diagnostics", diagnostics),
            )
        ]
        return (
            '<div class="scp-output"><details open>'
            "<summary>Automatic phase correction</summary>"
            f"{_render_sections(sections)}</details></div>"
        )


def autophase(spectrum, *, exclude=None, baseline_options=None, apply=True, **options):
    """Estimate a relative correction on the full grid of a 1D NMR spectrum.

    True samples in the boolean array `exclude` are excluded from estimation
    along with the dataset mask. The dataset mask is retained on the output.
    Estimator options are passed to nmrglue-ng's `estimate_phase`, including
    `method`, `order`, `fixed_p1`, `references` and the provisional `baseline_mask`.

    Pass `apply=False` for diagnostics only. If the estimate fails to converge,
    the result contains diagnostics alone. Pass `baseline_options` to fit a
    separate baseline on the phased real channel using the core `Baseline` processor.
    For the fit, masked samples are filled by linear interpolation in sample
    index, with nearest valid values at the ends. The output mask is retained.
    Experimental ``baseline_options={"model": "distribution", "distribution_width": 20}``
    requires a core build providing that model. It uses sample-point windows;
    broad weak peaks can be removed as background. Inspect the returned baseline
    and peak areas. Masked values are interpolated on an unmasked working copy
    for this fit, and the source mask is restored on the outputs.
    Use the phased complex intermediate for further phase corrections. Its
    linear phase metadata is relative to this call's input, with the previous
    phase state recorded in history.
    """
    _check_nmrglue_installation()
    from nmrglue.process import proc_autophase  # noqa: PLC0415

    data = spectrum.data
    coord = spectrum.coord(spectrum.dims[0]) if spectrum.ndim == 1 else None
    if isinstance(coord, CoordSet):
        coord = coord.default
    units = coord.units if coord is not None else None
    if (
        spectrum.ndim != 1
        or not np.iscomplexobj(data)
        or coord is None
        or spectrum.meta.get("data_domain") == "time"
        or (
            units is not None
            and not (
                units.dimensionless or units.dimensionality == ur.Hz.dimensionality
            )
        )
        or spectrum.meta.get("isfreq") == [False]
    ):
        raise ValueError("autophase requires a complex 1D frequency-domain spectrum")
    if "mask" in options:
        raise TypeError("use exclude to mask samples for phase estimation")
    if not apply and baseline_options is not None:
        raise ValueError("baseline correction requires apply=True")
    if (
        baseline_options is not None
        and str(baseline_options.get("model", "")).lower() == "distribution"
        and "distribution" not in Baseline.class_traits()["model"].values
    ):
        raise ValueError(
            "distribution baseline requires a SpectroChemPy build providing "
            "Baseline(model='distribution')"
        )
    mask = np.broadcast_to(spectrum.mask, data.shape).copy()
    if exclude is not None:
        exclude = np.asarray(exclude)
        if exclude.shape != data.shape or exclude.dtype != bool:
            raise ValueError("exclude must be a boolean array matching the spectrum")
        mask |= exclude

    if "references" in options:
        options["references"] = tuple(tuple(ref) for ref in options["references"])
    estimate = proc_autophase.estimate_phase(data, mask=mask, **options)
    if not apply or not estimate.success:
        return AutoPhaseResult(estimate, None)

    phased = spectrum.copy()
    phased.data = proc_autophase.ps(data, p0=estimate.p0, p1=estimate.p1)
    metadata = phased.meta
    previous_phase = {
        key: [_history_selection_value(value) for value in metadata[key]]
        for key in ("phased", "phc0", "phc1", "pivot", "exptc", "physical_pivots")
        if metadata.get(key) is not None
    }
    readonly = metadata.readonly
    metadata.readonly = False
    try:
        metadata.phased = [True]
        metadata.phc0 = [estimate.p0 * ur.degree]
        metadata.phc1 = [estimate.p1 * ur.degree]
        metadata.pivot = [0]
        metadata.exptc = [0]
        if "physical_pivots" in metadata:
            metadata.physical_pivots = [False]
    finally:
        metadata.readonly = readonly
    parameters = {
        "method": options.get("method", "acme"),
        "order": int(options.get("order", 0)),
        "p0_deg": estimate.p0,
        "p1_deg": estimate.p1,
        "pivot_index": 0,
        "size": data.size,
        "previous_phase_metadata": previous_phase,
    }
    if options.get("fixed_p1") is not None:
        parameters["fixed_p1_deg"] = float(options["fixed_p1"])
    if np.any(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        parameters["excluded_index_ranges"] = edges.reshape(-1, 2).tolist()
    if len(options.get("references", ())):
        parameters["references"] = [
            [int(value) for value in ref] for ref in options["references"]
        ]
    if options.get("baseline_mask") is not None:
        anchors = np.asarray(options["baseline_mask"]) & ~mask
        edges = np.flatnonzero(np.diff(np.r_[False, anchors, False]))
        parameters["baseline_anchor_index_ranges"] = edges.reshape(-1, 2).tolist()
    phased._append_history_entry(
        operation="nmr.autophase",
        parameters=parameters,
        message="Applied relative automatic NMR phase correction",
    )
    if baseline_options is None:
        return AutoPhaseResult(estimate, phased)

    absorption = phased.real
    processor = Baseline(**baseline_options)
    dataset_mask = np.broadcast_to(absorption.mask, data.shape)
    if not np.isfinite(absorption.data[~dataset_mask]).all():
        raise ValueError(
            "baseline correction requires finite unmasked absorption samples"
        )
    fit_input = absorption
    if dataset_mask.any():
        # Some core models remove the mask during the fit.
        points = np.arange(data.size)
        filled = absorption.data.copy()
        filled[dataset_mask] = np.interp(
            points[dataset_mask], points[~dataset_mask], filled[~dataset_mask]
        )
        fit_input = absorption.copy()
        fit_input.data = filled
        if processor.model == "distribution":
            fit_input.remove_masks()
    processor.fit(fit_input)
    baseline = processor.baseline
    if processor.model == "distribution":
        baseline.mask = dataset_mask
    corrected = absorption.copy()
    corrected.data = absorption.data - baseline.data
    corrected._append_history_entry(
        operation="baseline_correction",
        parameters={
            "model": processor.model,
            "masked_sample_fill": "linear_index" if dataset_mask.any() else None,
            "options": {
                key: _history_selection_value(value)
                for key, value in baseline_options.items()
            },
            **(
                {
                    "experimental": True,
                    "distribution_width": processor.distribution_width,
                }
                if processor.model == "distribution"
                else {}
            ),
        },
        message=f"Corrected baseline using {processor.model}",
    )
    return AutoPhaseResult(estimate, phased, baseline, corrected)
