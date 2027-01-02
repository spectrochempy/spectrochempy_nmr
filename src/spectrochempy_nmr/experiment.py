"""
NMR Experiment model for SpectroChemPy.

Provides ``scp.nmr.Experiment``, an NMR-specific scientific interpretation
layer built on top of an existing ``NDDataset``.

All vendor-specific metadata interpretation is centralised in
:mod:`spectrochempy_nmr.nmr_metadata`.  This module consumes only the
canonical :class:`~spectrochempy_nmr.nmr_metadata.NMRMetadata` object and
never references Bruker-specific field names (``nuc1``, ``pulprog``,
``FnMODE``, ``datatype``, etc.) directly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING
from typing import cast

import numpy as np

from spectrochempy.core.units import Quantity
from spectrochempy.core.units import ur

from .processing._fft_grid import descending_fft_grid

if TYPE_CHECKING:
    from spectrochempy.core.dataset.nddataset import NDDataset


_APODIZATION_ALLOWED_PARAMS = {
    "em": ("lb",),
    "gm": ("lb", "gb"),
    "sp": ("ssb", "pow"),
}


class _DefaultSentinel:
    """Private default marker with a stable signature representation."""

    def __init__(self, rendered: str):
        self._rendered = rendered

    def __repr__(self) -> str:
        return self._rendered


_UNSET_NONE = _DefaultSentinel("None")
_UNSET_ZERO = _DefaultSentinel("0.0")
_DEFAULT_APODIZATION = cast(str | None, _UNSET_NONE)
_DEFAULT_LB = cast(float | Quantity | None, _UNSET_NONE)
_DEFAULT_GB = cast(float | Quantity | None, _UNSET_NONE)
_DEFAULT_SSB = cast(float | None, _UNSET_NONE)
_DEFAULT_POW = cast(float | None, _UNSET_NONE)
_DEFAULT_SIZE = cast(int | None, _UNSET_NONE)
_DEFAULT_PHASE = cast(str | None, _UNSET_NONE)
_DEFAULT_PHC0 = cast(float, _UNSET_ZERO)
_DEFAULT_PHC1 = cast(float, _UNSET_ZERO)


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------


class ExperimentValidation:
    """Structured validation report for an NMR Experiment."""

    def __init__(self):
        self._errors: list[str] = []
        self._warnings: list[str] = []
        self._info: list[str] = []

    def add_error(self, msg: str) -> None:
        self._errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self._warnings.append(msg)

    def add_info(self, msg: str) -> None:
        self._info.append(msg)

    @property
    def errors(self) -> list[str]:
        return list(self._errors)

    @property
    def warnings(self) -> list[str]:
        return list(self._warnings)

    @property
    def info(self) -> list[str]:
        return list(self._info)

    @property
    def is_valid(self) -> bool:
        return len(self._errors) == 0

    def __repr__(self) -> str:
        lines = []
        if self._errors:
            lines.append("Errors:")
            for e in self._errors:
                lines.append(f"  - {e}")
        if self._warnings:
            lines.append("Warnings:")
            for w in self._warnings:
                lines.append(f"  - {w}")
        if self._info:
            lines.append("Info:")
            for i in self._info:
                lines.append(f"  - {i}")
        return "\n".join(lines) if lines else "Validation passed."


# ---------------------------------------------------------------------------
# Experiment class
# ---------------------------------------------------------------------------


class Experiment:
    """
    NMR-specific scientific interpretation of an NDDataset.

    Wraps an existing dataset and provides NMR-specific classification,
    validation, and state-aware processing orchestration.  Does **not**
    copy, subclass, or mutate the underlying dataset.

    Public processing covers validated 1D experiments and FFT-only
    processing of explicitly normalized raw 2D QF, States, States-TPPI and echo/anti-echo acquisitions.

    Parameters
    ----------
    dataset : NDDataset or list of NDDataset
        The NMR dataset (or list of datasets for pseudo-2D experiments)
        to interpret.

    Examples
    --------
    >>> import spectrochempy as scp
    >>> fid = scp.nmr.read(path)
    >>> experiment = scp.nmr.Experiment(fid)
    >>> experiment.summary()
    >>> spectrum = experiment.process(
    ...     apodization="em", lb=10.0, phase="manual", phc0=45.0
    ... )
    """

    def __init__(self, dataset):
        from spectrochempy.core.dataset.nddataset import NDDataset  # noqa: PLC0415

        # Accept a single NDDataset or a list of them
        if isinstance(dataset, NDDataset):
            self._datasets = [dataset]
            self._dataset = dataset
        elif isinstance(dataset, (list, tuple)):
            if not dataset:
                msg = "Experiment requires at least one dataset."
                raise ValueError(msg)
            for i, ds in enumerate(dataset):
                if not isinstance(ds, NDDataset):
                    msg = (
                        f"All items must be NDDataset instances, "
                        f"got {type(ds).__name__} at index {i}."
                    )
                    raise TypeError(msg)
            self._datasets = list(dataset)
            self._dataset = dataset[0]
        else:
            msg = (
                f"Experiment requires an NDDataset or a list of NDDatasets, "
                f"got {type(dataset).__name__}."
            )
            raise TypeError(msg)

        self._classification = self._classify()

    # ------------------------------------------------------------------
    # Core access
    # ------------------------------------------------------------------

    @property
    def dataset(self) -> NDDataset:
        """The primary source dataset (first dataset for lists)."""
        return self._dataset

    @property
    def datasets(self) -> list[NDDataset]:
        """All datasets (useful for pseudo-2D series)."""
        return list(self._datasets)

    @property
    def is_multi_dataset(self) -> bool:
        """Whether this Experiment wraps multiple datasets."""
        return len(self._datasets) > 1

    # ------------------------------------------------------------------
    # Classification helpers
    # ------------------------------------------------------------------

    def _meta(self):
        """Return the metadata object of the primary dataset."""
        return self._dataset.meta

    def _has_meta(self) -> bool:
        """Return True if the dataset has usable NMR metadata."""
        meta = self._meta()
        return meta is not None and len(meta) > 0

    def _classify(self) -> dict:
        """
        Build a classification dict from canonical NMR metadata.

        All vendor-specific extraction happens in
        :func:`spectrochempy_nmr.nmr_metadata.extract_nmr_metadata`.
        This method consumes only the resulting
        :class:`~spectrochempy_nmr.nmr_metadata.NMRMetadata` fields.
        """
        from .nmr_metadata import NMRMetadata  # noqa: PLC0415
        from .nmr_metadata import extract_nmr_metadata  # noqa: PLC0415

        meta = self._meta()
        nmr_meta: NMRMetadata = extract_nmr_metadata(meta, ndim=self._dataset.ndim)

        # Fallback: when metadata is empty, infer basic shape from the
        # dataset itself.  This handles non-NMR or metadata-less datasets.
        if nmr_meta.ndim == 0 and self._dataset.ndim > 0:
            ndim = self._dataset.ndim
            domains = tuple("unknown" for _ in range(ndim))
            nmr_meta = NMRMetadata(
                ndim=ndim,
                domains=domains,
                encoding=None,
                nuclei=None,
                pulse_program=None,
                source_kind="unknown",
                datatype=None,
                iscomplex=None,
                spectral_width_hz=None,
                spectrometer_freq_mhz=None,
            )

        # Store for later use by validate() and properties.
        self._nmr_meta = nmr_meta

        cls: dict = {}
        cls["ndim"] = nmr_meta.ndim
        cls["domains"] = nmr_meta.domains
        cls["encoding"] = nmr_meta.encoding
        cls["nuclei"] = nmr_meta.nuclei
        cls["pulse_program"] = nmr_meta.pulse_program
        cls["source_kind"] = nmr_meta.source_kind
        cls["datatype"] = nmr_meta.datatype
        cls["iscomplex"] = nmr_meta.iscomplex

        # Summarised domain (vendor-neutral helper).
        from .nmr_metadata import summarise_domain  # noqa: PLC0415

        cls["domain"] = summarise_domain(nmr_meta.domains)

        return cls

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def ndim(self) -> int:
        """Number of data dimensions."""
        return self._classification["ndim"]

    @property
    def domains(self) -> tuple[str, ...]:
        """Per-dimension domain: ``'time'`` or ``'frequency'``."""
        return self._classification["domains"]

    @property
    def domain(self) -> str:
        """Summarized domain: ``'time'``, ``'frequency'``, ``'mixed'``, or ``'unknown'``."""
        return self._classification["domain"]

    @property
    def encoding(self) -> tuple[str, ...] | None:
        """Per-dimension quadrature encoding."""
        return self._classification["encoding"]

    @property
    def nuclei(self) -> tuple[str, ...] | None:
        """Observed nucleus per dimension."""
        return self._classification["nuclei"]

    @property
    def experiment_type(self) -> str | None:
        """Best-guess experiment type from pulse program (may be ``None``)."""
        return self._classification.get("pulse_program")

    @property
    def source_kind(self) -> str:
        """
        Source data classification.

        One of: ``'fid'``, ``'ser'``, ``'processed_1d'``,
        ``'processed_2d'``, ``'partially_processed'``, ``'unknown'``.
        """
        return self._classification["source_kind"]

    @property
    def datatype(self) -> str | None:
        """Reader-reported datatype (``'FID'``, ``'SER'``, ``'1D'``, ``'2D'``)."""
        return self._classification.get("datatype")

    # ---- Boolean state flags ----

    @property
    def is_time_domain(self) -> bool:
        """True if all dimensions are in time domain."""
        return self.domain == "time"

    @property
    def is_frequency_domain(self) -> bool:
        """True if all dimensions are in frequency domain."""
        return self.domain == "frequency"

    @property
    def is_mixed_domain(self) -> bool:
        """True if dimensions span both time and frequency domains."""
        return self.domain == "mixed"

    @property
    def is_raw(self) -> bool:
        """True if the data appears to be raw (unprocessed) time-domain."""
        return self.source_kind in ("fid", "ser")

    @property
    def is_processed(self) -> bool:
        """True if the data appears to be fully processed frequency-domain."""
        return self.source_kind in ("processed_1d", "processed_2d")

    @property
    def is_processable(self) -> bool:
        """
        True if the data can be meaningfully processed further.

        Time-domain data is processable (FFT, apodization, etc.).
        Frequency-domain data is processable (phasing, baseline, etc.).
        Mixed-domain and unknown data are not processable in this PR.
        """
        return self.domain in ("time", "frequency")

    @property
    def _supports_qf_fft(self) -> bool:
        return (
            self.ndim == 2
            and self._nmr_meta.normalized_interop
            and self.is_time_domain
            and self.encoding in (("QF", "DQD"), ("DQD", "QF"))
        )

    @property
    def _supports_tppi_fft(self) -> bool:
        return (
            self.ndim == 2
            and self.is_time_domain
            and self._nmr_meta.normalized_interop
            and self.encoding == ("TPPI", "QSIM")
        )

    @property
    def _supports_states_fft(self) -> bool:
        return (
            self.ndim == 3
            and self._nmr_meta.normalized_interop
            and self.is_time_domain
            and self.encoding in (("STATES", "DQD"), ("STATES-TPPI", "DQD"))
        )

    @property
    def _supports_echo_antiecho_fft(self) -> bool:
        return (
            self.ndim == 3
            and self._nmr_meta.normalized_interop
            and self.is_time_domain
            and self.encoding == ("ECHO-ANTIECHO", "DQD")
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> ExperimentValidation:
        """
        Validate NMR-specific requirements of the dataset.

        Uses canonical :class:`~spectrochempy_nmr.nmr_metadata.NMRMetadata`
        fields — no Bruker-specific field names are referenced.

        Returns
        -------
        ExperimentValidation
            Report with ``errors``, ``warnings``, and ``info`` lists.
        """
        report = ExperimentValidation()

        if not self._has_meta():
            report.add_error("Dataset has no metadata — cannot interpret as NMR data.")
            return report

        nmr_meta = self._nmr_meta

        # --- Check essential metadata for time-domain ---
        if self.is_time_domain:
            sw = nmr_meta.spectral_width_hz
            if sw is None or not any(v is not None for v in sw):
                report.add_error(
                    "Missing spectral width — cannot construct frequency axis."
                )

            sfo = nmr_meta.spectrometer_freq_mhz
            if sfo is None or not any(v is not None for v in sfo):
                if nmr_meta.normalized_interop:
                    report.add_warning(
                        "Spectrometer frequency unknown; FFT remains in Hz."
                    )
                else:
                    report.add_error(
                        "Missing spectrometer frequency — cannot construct ppm axis."
                    )

            encoding = self.encoding
            if encoding is not None:
                unsupported = {"QSEQ"}
                for e in encoding:
                    if e in unsupported:
                        report.add_error(
                            f"Encoding '{e}' is not supported by the FFT pipeline."
                        )
            else:
                report.add_warning("No encoding information available — FFT may fail.")

            if self.nuclei is None:
                report.add_warning("No nucleus information available.")

        # --- Warnings for missing optional info ---
        if self.nuclei is None:
            report.add_warning("Nucleus unknown — frequency axis labeling unavailable.")

        if self.experiment_type is None:
            report.add_warning(
                "Pulse program unknown — experiment type cannot be inferred."
            )

        # --- Info ---
        if self.source_kind == "fid":
            report.add_info("Raw 1D FID detected.")
        elif self.source_kind == "ser":
            report.add_info("Raw 2D SER detected.")
            if self._supports_tppi_fft:
                report.add_info("TPPI FFT processing is available.")
            elif self._supports_qf_fft:
                report.add_info("Normalized 2D QF FFT processing is available.")
            elif self._supports_states_fft:
                report.add_info(
                    f"Normalized {self.encoding[0]} 2D FFT processing is available."
                )
            elif self._supports_echo_antiecho_fft:
                report.add_info("Echo/anti-echo FFT processing is available.")
            else:
                report.add_warning(
                    "Multi-dimensional NMR processing is not part of the current "
                    "public supported workflow."
                )
        elif self.source_kind == "processed_1d":
            report.add_info("Processed 1D spectrum detected — no FFT required.")
        elif self.source_kind == "processed_2d":
            report.add_info("Processed 2D spectrum detected — no FFT required.")
            report.add_warning(
                "Multi-dimensional NMR processing is not part of the current "
                "public supported workflow."
            )
        elif self.source_kind == "partially_processed":
            report.add_info("Partially processed multi-dimensional data detected.")
            report.add_warning(
                "Multi-dimensional NMR processing is not part of the current "
                "public supported workflow."
            )

        return report

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def prepare_fid(
        self,
        *,
        remove_dc_offset: bool = False,
        digital_filter: str | None = None,
        normalize_scan_gain: bool = False,
    ) -> NDDataset:
        """Prepare a copy of a normalized complex 1D FID before processing.

        Select complex-mean subtraction, the provider's time-domain digital
        filter, and scan/gain normalization explicitly. Existing corrections
        are retained and never repeated.

        Parameters
        ----------
        remove_dc_offset : bool
            Subtract the complex mean of the FID.
        digital_filter : {"time", None}
            Use "time" for provider time-domain correction or None to skip this step.
        normalize_scan_gain : bool
            Normalize by the recorded scan count and receiver gain.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        if (
            self.is_multi_dataset
            or self.ndim != 1
            or not (self.is_time_domain and self._nmr_meta.normalized_interop)
        ):
            raise ValueError("FID preparation requires one normalized 1D acquisition")
        from .processing.fid_preparation import prepare_fid  # noqa: PLC0415

        return prepare_fid(
            self.dataset,
            remove_dc_offset=remove_dc_offset,
            digital_filter=digital_filter,
            normalize_scan_gain=normalize_scan_gain,
        )

    def abs2(self, *, order=5, limits=None, ranges=None):
        """Subtract a polynomial baseline from RR along each F2 row.

        Set the degree with ``order`` (0–5). Give optional correction
        ``limits=(low, high)`` and peak-free fit ``ranges`` in F2 axis units.
        Without fit ranges, iteratively exclude peaks from the polynomial fit.
        Return a new dataset.

        Parameters
        ----------
        order : int
            Polynomial degree from 0 to 5.
        limits : tuple of float, optional
            Optional (low, high) interval to correct, in the selected axis units.
        ranges : sequence of pairs, optional
            Optional peak-free fit intervals in the selected axis units. By default,
            exclude peaks automatically.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._topspin_baseline("x", order=order, limits=limits, ranges=ranges)

    def abs1(self, *, order=5, limits=None, ranges=None):
        """Subtract a polynomial baseline from RR along each F1 column.

        Options have the same meaning as for ``abs2()``, in F1 axis units.

        Parameters
        ----------
        order : int
            Polynomial degree from 0 to 5.
        limits : tuple of float, optional
            Optional (low, high) interval to correct, in the selected axis units.
        ranges : sequence of pairs, optional
            Optional peak-free fit intervals in the selected axis units. By default,
            exclude peaks automatically.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._topspin_baseline("y", order=order, limits=limits, ranges=ranges)

    def _topspin_baseline(self, dim, **options):
        from .processing.topspin_commands import correct_baseline

        if self.is_multi_dataset:
            raise ValueError("Baseline correction requires a single 2D spectrum")
        return correct_baseline(self.dataset, self.domains, dim, **options)

    def rr(self):
        """Return the TopSpin RR plane as a real 2D dataset."""
        return self._spectral_component("rr")

    def ri(self):
        """Return the TopSpin RI plane as a real 2D dataset."""
        return self._spectral_component("ri")

    def ir(self):
        """Return the TopSpin IR plane as a real 2D dataset."""
        return self._spectral_component("ir")

    def ii(self):
        """Return the TopSpin II plane as a real 2D dataset."""
        return self._spectral_component("ii")

    @property
    def RR(self):
        """Return the same plane as :meth:`rr`."""
        return self.rr()

    @property
    def RI(self):
        """Return the same plane as :meth:`ri`."""
        return self.ri()

    @property
    def IR(self):
        """Return the same plane as :meth:`ir`."""
        return self.ir()

    @property
    def II(self):
        """Return the same plane as :meth:`ii`."""
        return self.ii()

    def _spectral_component(self, component):
        from .processing.topspin_commands import extract_component

        if self.is_multi_dataset:
            raise ValueError("Component extraction requires a single 2D spectrum")
        return extract_component(self.dataset, self.domains, component)

    def rser(self, row):
        """Return the raw FID numbered ``row`` in TopSpin's 1-based convention.

        For an ordinary matrix, ``rser(1)`` is ``dataset[0, :].squeeze("y")``.
        For paired acquisitions, consecutive FIDs are the two branches of
        the same F1 increment.

        Parameters
        ----------
        row : int
            One-based index of the stored FID.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._topspin_slice("rser", row)

    def rsr(self, row):
        """Return the F2 spectrum at a 1-based row number.

        For an ordinary matrix, ``rsr(1)`` selects ``dataset[0, :]``.
        For paired spectra, combine the F1-real components along F2.

        Parameters
        ----------
        row : int
            One-based index of the F2 row.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._topspin_slice("rsr", row)

    def rsc(self, column):
        """Return the F1 trace at a 1-based column number.

        For a real matrix, ``rsc(1)`` selects ``dataset[:, 0]``.
        For paired spectra, combine the F2-real components along F1.
        After F2-only processing, the F1 trace is still in the time domain.

        Parameters
        ----------
        column : int
            One-based index of the F1 column.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._topspin_slice("rsc", column)

    def wsr(self, row, trace):
        """Replace a 1-based F2 row with a modified ``rsr()`` trace in a copy.

        Parameters
        ----------
        row : int
            One-based index of the F2 row to replace.
        trace : NDDataset
            Replacement 1D dataset with matching coordinates and units.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._replace_topspin_slice("wsr", row, trace)

    def wsc(self, column, trace):
        """Replace a 1-based F1 column with a modified ``rsc()`` trace in a copy.

        Parameters
        ----------
        column : int
            One-based index of the F1 column to replace.
        trace : NDDataset
            Replacement 1D dataset with matching coordinates and units.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        return self._replace_topspin_slice("wsc", column, trace)

    def _replace_topspin_slice(self, command, number, trace):
        from .processing.topspin_commands import replace_slice

        if self.is_multi_dataset:
            raise ValueError("Trace replacement requires a single 2D dataset")
        return replace_slice(self.dataset, self.domains, command, number, trace)

    def _topspin_slice(self, command, number):
        from .processing.topspin_commands import select_slice

        if self.is_multi_dataset:
            raise ValueError("Slice extraction requires a single 2D dataset")
        return select_slice(self.dataset, self.domains, command, number)

    def apk2d(self, *, reference_row=1, per_row=False, exclude=None, **options):
        """Estimate and apply automatic phase along F2.

        By default, estimate the phase on one 1-based reference row and
        apply it to the whole dataset. For a series of complex spectra,
        use ``per_row=True`` to estimate each row independently. Pass the
        same exclusion mask and estimator options as to ``scp.nmr.apk()``.
        For spectral series, the output records relative phase angles in
        its history and retains the input phase metadata as provenance.

        Parameters
        ----------
        reference_row : int
            One-based row used for a common F2 phase.
        per_row : bool
            Estimate phase separately for each row of a complex spectral series.
        exclude : array-like of bool, optional
            Boolean mask of samples to exclude from phase estimation.
        **options : keyword arguments
            Additional options for the phase estimator, such as order.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        from .processing.topspin_commands import estimate_f2_phase, phase_f2_rows

        if self.is_multi_dataset or self.domains[-1:] != ("frequency",):
            raise ValueError("apk2d requires one dataset with frequency-domain F2")
        mqmas = self.dataset.meta.get("stage") == "mqmas_xf2"
        if mqmas and not per_row:
            estimate = estimate_f2_phase(
                self.rsr(reference_row), reference_row, exclude, options
            )
            return self.xf2p(phc0=estimate.p0, phc1=estimate.p1, pivot=0)
        return phase_f2_rows(
            self.dataset, self.rsr, reference_row, per_row, exclude, options
        )

    def symmetrize(self, *, frequency_grid=None):
        """Take the symmetric minimum of a real magnitude spectrum on Hz axes.

        Parameters
        ----------
        frequency_grid : pair of array-like, optional
            Output F1 and F2 frequencies in Hz. By default retain both axes.
            Interpolation precedes the symmetric minimum. Exchanged frequencies
            outside the acquired spectral grid contribute zero.

        Returns
        -------
        NDDataset
            Real magnitude spectrum with symmetric amplitudes.
        """
        from .processing.symmetrize import symmetrize_minimum

        if self.is_multi_dataset:
            raise ValueError("Symmetrization requires a single spectrum")
        return symmetrize_minimum(self.dataset, frequency_grid=frequency_grid)

    def select_coherence(self, coherence_order=3):
        """Select 3Q or 5Q from paired phase-cycle FIDs read with ``read()``.

        The excitation phases and 0/180 scan pairs are projected onto the
        requested harmonic. The returned complex States E1/E2 dataset is
        normalized per excitation phase and supports the common XF2 workflow.
        The input phase-cycle dataset remains available for other selections.

        Parameters
        ----------
        coherence_order : int
            3Q (default), or 5Q for eleven excitation phases.

        Returns
        -------
        NDDataset
            Uncorrected time-domain States E1/E2 FIDs.
        """
        from .processing.phase_cycle import select_coherence

        if self.is_multi_dataset:
            raise ValueError(
                "select_coherence requires a single phase-cycle acquisition"
            )
        return select_coherence(self.dataset, coherence_order=coherence_order)

    def xf2(
        self,
        *,
        size,
        direct_points=None,
        correct_digital_filter=True,
        echo_window=None,
        mqecho=None,
    ):
        """Transform F2 of a calibrated normalized States MQMAS or STMAS acquisition.

        Supply the F2 FFT size and optionally the number of acquired F2
        points to retain. By default, compensate the digital group delay
        on the frequency grid. For shifted echoes, pass
        ``echo_window=(slope, sigma)`` with ``sigma`` in seconds. Alternatively,
        ``mqecho=(slope, lb_hz)`` averages exponential windows centered at
        ±slope × t1 relative to the group-delay-corrected time origin.
        The same weights apply to both States branches on the acquired grid.

        Parameters
        ----------
        size : int
            F2 FFT size in points.
        direct_points : int, optional
            Number of acquired complex F2 samples to retain. By default, retain the
            available samples up to the FFT size.
        correct_digital_filter : bool
            Compensate the recorded digital group delay on the F2 frequency grid.
        echo_window : tuple of float, optional
            Shifted Gaussian window as (slope, sigma), with sigma in seconds.
        mqecho : tuple of float, optional
            Symmetric exponential window as (slope, line broadening in Hz). Supply only
            one window option.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        from .processing.mqmas import xf2  # noqa: PLC0415

        if self.is_multi_dataset:
            raise ValueError("XF2 requires a single States acquisition")
        return xf2(
            self.dataset,
            size=size,
            direct_points=direct_points,
            correct_digital_filter=correct_digital_filter,
            echo_window=echo_window,
            mqecho=mqecho,
        )

    def xf2p(self, *, phc0=0.0, phc1=0.0, pivot=0):
        """Apply a common F2 phase in degrees to both States branches.

        Use the SpectroChemPy phase sign convention and an F2 pivot in
        sample indices. Pass the returned dataset to ``xfshear()``.

        Parameters
        ----------
        phc0 : float
            Zero-order F2 phase in degrees.
        phc1 : float
            First-order F2 phase in degrees.
        pivot : int
            Pivot as a zero-based F2 sample index.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        from .processing.mqmas import xf2p  # noqa: PLC0415

        if self.is_multi_dataset:
            raise ValueError("XF2 phase requires one complex XF2 dataset")
        return xf2p(self.dataset, phc0=phc0, phc1=phc1, pivot=pivot)

    def xfshear(
        self,
        *,
        size,
        spin=None,
        coherence_order=None,
        f1_shift=0.0,
        ratio=None,
        f1_scale=None,
        experiment=None,
    ):
        """Shear phased States data, reconstruct F2 quadrature, and transform F1.

        Supply the F1 FFT size. The optional F1 shift uses isotropic ppm. The result contains all four spectral components.

        Parameters
        ----------
        size : int
            F1 FFT size in points.
        spin : float, optional
            Resolved from normalized ``acquisition.nuclear_spin`` (or ``spin``)
            and the observed isotope. Supply only when neither is available.
            Contradictory spin information is rejected.
        coherence_order : int, optional
            MQMAS order when ``experiment`` is omitted (default 3). An explicit
            order must agree with the selected experiment.
        experiment : {"MQMAS", "3QMAS", "5QMAS", "STMAS", "ZQ-TROSY"}, optional
            Select automatic coefficients and F1 calibration. The default is
            MQMAS, using ``coherence_order``. This does not select quadrature
            reconstruction, which is determined by the acquisition.
        f1_shift : float
            F1 shift in isotropic ppm for MQMAS/STMAS. ZQ-TROSY follows the AU
            convention: shift in F2-carrier ppm while retaining the F1 reference.
        ratio : float, optional
            Advanced signed shear coefficient, supplied with ``f1_scale`` to
            override automatic coefficients. No spin is needed in this mode;
            omit ``spin`` and ``coherence_order``. ``experiment="ZQ-TROSY"``
            still selects its independent F1 reference.
        f1_scale : float, optional
            Advanced positive F1 scale divisor, supplied together with ``ratio``.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        from .processing.mqmas import xfshear  # noqa: PLC0415

        if self.is_multi_dataset:
            raise ValueError("XFSHEAR requires one phased XF2 dataset")
        return xfshear(
            self.dataset,
            size=size,
            spin=spin,
            coherence_order=coherence_order,
            f1_shift=f1_shift,
            ratio=ratio,
            f1_scale=f1_scale,
            experiment=experiment,
        )

    def stmas_shear(self, *, size, f1_shift=0.0, spin=None):
        """Shear phased XF2 with automatic inner-satellite STMAS coefficients.

        Select the F1 FFT size and an isotropic shift in ppm. The output
        contains the same four spectral components as ``xfshear()``.
        Coefficients follow the resolved quadrupolar spin; supply ``spin``
        only if absent from metadata and isotope lookup. Its historical shift
        direction is retained: ``f1_shift=a`` maps to
        ``xfshear(experiment="STMAS", f1_shift=-a)``.
        """
        from .processing.mqmas import stmas_shear

        if self.is_multi_dataset:
            raise ValueError("STMAS shear requires one phased XF2 dataset")
        return stmas_shear(self.dataset, size=size, f1_shift=f1_shift, spin=spin)

    def prepare_xfshear(
        self,
        *,
        size,
        direct_points=None,
        correct_digital_filter=True,
        echo_window=None,
        mqecho=None,
    ):
        """Transform F2 and retain both complex States branches for inspection.

        Supply the final FFT sizes as (F1, F2). The uncorrected acquisition
        is read with both digital filter and DC correction disabled. Set
        ``direct_points`` to keep the F2 acquisition interval fixed while
        increasing the F2 size for zero filling. XF2 corrects the Bruker
        group delay on the frequency grid before phase inspection.
        Set ``correct_digital_filter=False`` to disable this step.
        For a shifted-echo acquisition, ``echo_window=(slope, sigma)``
        applies a Gaussian along F2 centered at the group delay plus
        ``slope * t1`` for each increment. Supply ``sigma`` in seconds.
        Alternatively, pass ``mqecho=(slope, lb_hz)`` for the symmetric
        exponential window described in ``xf2()``.

        Parameters
        ----------
        size : tuple of int
            Final FFT sizes as (F1, F2), in points.
        direct_points : int, optional
            Number of acquired complex F2 samples to retain. By default, retain the
            available samples up to the FFT size.
        correct_digital_filter : bool
            Compensate the recorded digital group delay on the F2 frequency grid.
        echo_window : tuple of float, optional
            Shifted Gaussian window as (slope, sigma), with sigma in seconds.
        mqecho : tuple of float, optional
            Symmetric exponential window as (slope, line broadening in Hz). Supply only
            one window option.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        from .processing.mqmas import prepare_xfshear  # noqa: PLC0415

        if self.is_multi_dataset:
            raise ValueError("XFSHEAR requires a single States acquisition")
        return prepare_xfshear(
            self.dataset,
            size=size,
            direct_points=direct_points,
            correct_digital_filter=correct_digital_filter,
            echo_window=echo_window,
            mqecho=mqecho,
        )

    def replay_xfshear(
        self, *, spin=None, coherence_order=3, phc0=0.0, phc1=0.0, pivot=0, f1_shift=0.0
    ):
        """Complete XFSHEAR on the complex result of prepare_xfshear().

        Apply the same zero- and first-order F2 phase in degrees to all
        rows and both States branches before shearing. The pivot is an F2
        sample index. The optional F1 shift in isotropic ppm moves signal
        within the window with the AU reference adjustment. This method
        includes the F1 FFT and returns all four spectral components.

        Parameters
        ----------
        spin : float, optional
            Defaults to the spin of the recorded isotope. An explicit value
            must agree with the isotope table.
        coherence_order : int
            Multiple-quantum coherence order. The default is 3.
        f1_shift : float
            Shift of the spectrum within the F1 window, in isotropic ppm.
        phc0 : float
            Zero-order F2 phase in degrees.
        phc1 : float
            First-order F2 phase in degrees.
        pivot : int
            Pivot as a zero-based F2 sample index.

        Returns
        -------
        NDDataset
            The resulting dataset.
        """
        from .processing.mqmas import replay_xfshear  # noqa: PLC0415

        if self.is_multi_dataset:
            raise ValueError("XFSHEAR requires one complex XF2 dataset")
        return replay_xfshear(
            self.dataset,
            spin=spin,
            coherence_order=coherence_order,
            phc0=phc0,
            phc1=phc1,
            pivot=pivot,
            f1_shift=f1_shift,
        )

    def process(
        self,
        *,
        apodization: str | None = _DEFAULT_APODIZATION,
        lb: float | Quantity | None = _DEFAULT_LB,
        gb: float | Quantity | None = _DEFAULT_GB,
        ssb: float | None = _DEFAULT_SSB,
        pow: float | None = _DEFAULT_POW,
        size: int | None = _DEFAULT_SIZE,
        phase: str | None = _DEFAULT_PHASE,
        phc0: float = _DEFAULT_PHC0,
        phc1: float = _DEFAULT_PHC1,
        reference: str | Mapping | None = None,
        echo_antiecho: str | None = None,
        digital_filter: str | None = None,
        bruker_group_delay: float | None = None,
        replay: str | Mapping | None = None,
        tppi_reference: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> NDDataset:
        """
        State-aware NMR processing.

        Applies only operations that are scientifically appropriate for the
        current data domain.  Never modifies the source dataset.

        Processing covers validated 1D experiments and FFT-only processing
        of explicitly normalized raw 2D QF, States, States-TPPI and echo/anti-echo acquisitions,
        as well as native Agilent TPPI.

        Parameters
        ----------
        apodization : str, optional
            Apodization function name (``'em'``, ``'gm'``, ``'sp'``).
            Only accepted for time-domain data. Frequency-domain datasets
            reject explicit apodization requests.
        lb : float or Quantity, optional
            Explicit line-broadening parameter for ``'em'`` and Lorentzian
            term for ``'gm'``. If omitted, the selected core apodization
            function uses its own default.
        gb : float or Quantity, optional
            Explicit Gaussian broadening parameter for ``'gm'``. If omitted,
            the selected core apodization function uses its own default.
        ssb : float, optional
            Explicit sine-bell shift parameter for ``'sp'``. Must be positive
            when provided. If omitted, the selected core apodization function
            uses its own default.
        pow : float, optional
            Explicit exponent parameter for ``'sp'``. Only ``1`` and ``2`` are
            accepted by the public API. If omitted, the selected core
            apodization function uses its own default.
        size : int, optional
            Zero-fill target size. Only applied to time-domain data; normalized
            frequency spectra reject a non-null target size.
        phase : str, optional
            ``'manual'`` to apply explicit ``phc0``/``phc1``,
            ``'metadata'`` to apply the dataset's current phase metadata via
            ``pk()``, or ``None`` for no phasing. ``'metadata'`` uses the
            dataset's own ``meta.phc0`` / ``meta.phc1`` state when present; it
            does not replay ``vendor_profile`` or TopSpin ``procs`` values.
        phc0 : float
            Zero-order phase correction in degrees (manual mode).
        phc1 : float
            First-order phase correction in degrees (manual mode).

        reference : str or mapping, optional
            For normalized 2D FFTs, supply F1 and F2 mappings with a positive
            ``reference_frequency_mhz``, zero-based ``point_index`` and known
            ``ppm``. Optional ``source`` records processing/acquisition/unknown.
            This calibrates coordinates after FFT without changing data.
            For 1D, select an explicit normalized frequency-axis candidate. Interop spectra stay
            on the core Hz grid when omitted; no chemical zero is guessed.
        echo_antiecho : str, optional
            The normalized echo/anti-echo component arrangement uses
            Rance–Kay reconstruction with no additional F1 sign alternation.
            ``"rance-kay"`` can be supplied explicitly; the historical
            ``"bruker-rance-kay"`` spelling remains an alias.
        digital_filter : str, optional
            Select "time" to correct and shorten a supported Bruker 1D
            FID or echo/anti-echo SER, or "phase" for NMRPipe FT -df on
            echo/anti-echo data. For a raw Bruker QSIM 1D FID, select
            "pknl" to apply the fractional group delay on the final FFT grid.
            This mode uses the processing ppm reference, supports exponential
            apodization and optional manual phase angles at the first bin,
            and defaults to the recorded FFT size when ``size`` is omitted.
            For TPPI, "none" explicitly retains a known unapplied delay
            without correction, or "phase" compensates it on the F2 FFT grid
            before the real F1 transform, without trimming samples. The default
            still rejects nonzero TPPI delays.
        bruker_group_delay : float, optional
            Override the group delay in complex F2 samples. With a method
            selected, the default is to resolve it from acquisition metadata.
            Supplying a delay alone selects "phase".
        replay : str or mapping, optional
            A serialized ``topspin-xfb-v1`` plan can be supplied explicitly for
            normalized QF, States, States-TPPI or echo/anti-echo input. Its shape,
            widths and quadrature must match. It supplies all processing
            parameters; individual overrides are rejected. Select "topspin" to replay recorded DQD 1D EFP or supported
            uniform 2D XFB processing parameters.
            Read the uncorrected acquisition. Replay uses the
            processing ppm grid and retains the FID's scan/gain normalization.
            Other processing options cannot be combined with replay.

        tppi_reference : tuple, optional
            Two (observation MHz, carrier ppm) pairs in F1, F2 order for
            native Agilent TPPI. The default returns carrier-relative Hz.

        Returns
        -------
        NDDataset
            Processed dataset (copy of the source).

        Raises
        ------
        RuntimeError
            If the data domain does not support the requested operations.
        NotImplementedError
            If the dataset is multi-dimensional and outside the normalized
            raw 2D processing profiles.
        ValueError
            If an apodization parameter combination is incompatible with the
            selected apodization mode.
        """

        ds = self._dataset
        if ds.meta.get("quadrature_mode") == "paired-phase-cycle-2d":
            raise ValueError(
                "Call Experiment.select_coherence() before processing phase-cycle FIDs"
            )
        if ds.meta.get("bruker_nus") is not None:
            raise NotImplementedError(
                "Bruker NUS F1 requires schedule-aware reconstruction"
            )
        explicit_arguments = {
            "apodization": apodization is not _UNSET_NONE,
            "lb": lb is not _UNSET_NONE,
            "gb": gb is not _UNSET_NONE,
            "ssb": ssb is not _UNSET_NONE,
            "pow": pow is not _UNSET_NONE,
            "size": size is not _UNSET_NONE,
            "phase": phase is not _UNSET_NONE,
            "phc0": phc0 is not _UNSET_ZERO,
            "phc1": phc1 is not _UNSET_ZERO,
        }

        if replay is not None:
            if not isinstance(replay, Mapping) and replay != "topspin":
                raise ValueError('replay must be "topspin" or an explicit XFB plan')
            if any(explicit_arguments.values()) or any(
                value is not None
                for value in (
                    reference,
                    echo_antiecho,
                    digital_filter,
                    bruker_group_delay,
                    tppi_reference,
                )
            ):
                raise ValueError(
                    "TopSpin replay uses only the recorded processing parameters"
                )
            if isinstance(replay, Mapping):
                from .interop import _normalize_states_components, _plain  # noqa: PLC0415
                from .processing.topspin_xfb import replay_xfb  # noqa: PLC0415

                mode = {
                    ("QF", "DQD"): "qf",
                    ("STATES-TPPI", "DQD"): "states-tppi",
                    ("STATES", "DQD"): "states",
                    ("ECHO-ANTIECHO", "DQD"): "echo-antiecho",
                }.get(tuple(self.encoding or ()))
                if (
                    not self._nmr_meta.normalized_interop
                    or not self.is_time_domain
                    or mode is None
                ):
                    raise ValueError(
                        "XFB plan requires a qualified normalized raw 2D acquisition"
                    )
                result, applied = replay_xfb(
                    _normalize_states_components(ds), plan=replay, mode=mode
                )
                return self._attach_scp_processing_trace(
                    result,
                    requested={
                        "replay": "explicit-topspin-xfb-plan",
                        "plan": _plain(replay),
                    },
                    applied=applied,
                )
            from spectrochempy_nmr.processing.topspin_replay import (  # noqa: PLC0415
                replay_dqd_efp,
            )

            if ds.ndim == 1:
                result, applied = replay_dqd_efp(ds)
            else:
                from spectrochempy_nmr.processing.topspin_xfb import (  # noqa: PLC0415
                    replay_xfb,
                )

                result, applied = replay_xfb(ds)
            return self._attach_scp_processing_trace(
                result, requested={"replay": replay}, applied=applied
            )

        apodization = None if apodization is _UNSET_NONE else apodization
        lb = None if lb is _UNSET_NONE else lb
        gb = None if gb is _UNSET_NONE else gb
        ssb = None if ssb is _UNSET_NONE else ssb
        pow = None if pow is _UNSET_NONE else pow
        size = None if size is _UNSET_NONE else size
        phase = None if phase is _UNSET_NONE else phase
        phc0 = 0.0 if phc0 is _UNSET_ZERO else phc0
        phc1 = 0.0 if phc1 is _UNSET_ZERO else phc1

        if self._supports_tppi_fft and digital_filter not in (None, "none", "phase"):
            raise ValueError("TPPI digital_filter must be None, 'none' or 'phase'")
        if digital_filter == "pknl":
            if self.is_multi_dataset:
                raise ValueError("QSIM PKNL requires one FID at a time")
            if any(
                value is not None
                for value in (reference, echo_antiecho, bruker_group_delay)
            ):
                raise ValueError(
                    "QSIM PKNL uses the recorded group delay and ppm reference"
                )
            return self._process_qsim_pknl(
                ds,
                apodization=apodization,
                lb=lb,
                gb=gb,
                ssb=ssb,
                pow=pow,
                size=size,
                phase=phase,
                phc0=phc0,
                phc1=phc1,
                explicit_arguments=explicit_arguments,
            )

        supports_echo = self._supports_echo_antiecho_fft
        if supports_echo and echo_antiecho not in (
            None,
            "rance-kay",
            "bruker-rance-kay",
        ):
            raise ValueError("Unsupported echo/anti-echo reconstruction")
        if echo_antiecho is not None and not supports_echo:
            raise ValueError(
                "echo_antiecho requires an imported raw echo/anti-echo FID"
            )
        if digital_filter not in (None, "phase", "time") and not (
            self._supports_tppi_fft and digital_filter == "none"
        ):
            raise ValueError('digital_filter must be "phase", "time" or "pknl"')
        prepare_time_filter = digital_filter == "time" and self.ndim == 1
        if prepare_time_filter:
            ds = self.prepare_fid(digital_filter="time")
        if digital_filter is not None and not (
            supports_echo or prepare_time_filter or self._supports_tppi_fft
        ):
            raise ValueError(
                "digital_filter requires a supported 1D or echo/anti-echo acquisition"
            )
        if bruker_group_delay is not None and not supports_echo:
            raise ValueError(
                "bruker_group_delay requires an imported raw echo/anti-echo FID"
            )
        if tppi_reference is not None and not self._supports_tppi_fft:
            raise ValueError("tppi_reference requires a TPPI acquisition")
        if self._supports_tppi_fft:
            if (
                any(
                    value is not None
                    for value in (
                        apodization,
                        lb,
                        gb,
                        ssb,
                        pow,
                        size,
                        phase,
                        replay,
                    )
                )
                or phc0
                or phc1
            ):
                raise ValueError("TPPI processing supports FFT and referencing only")
            from .processing.tppi import process_tppi  # noqa: PLC0415

            if reference is not None and tppi_reference is not None:
                raise ValueError("choose point anchors or tppi_reference, not both")
            result = process_tppi(
                ds,
                self._nmr_meta.spectral_width_hz,
                tppi_reference,
                digital_filter=digital_filter,
            )
            requested = (
                {} if tppi_reference is None else {"tppi_reference": tppi_reference}
            )
            filter_trace = {}
            if digital_filter is not None:
                requested["digital_filter"] = digital_filter
                filter_trace["digital_filter"] = {
                    **dict(result.meta.acquisition["digital_filter"]),
                    "method": digital_filter,
                }
            if reference is not None:
                from .processing.interop_reference import _reference_interop_2d  # noqa: PLC0415

                result = _reference_interop_2d(result, reference)
                requested["reference"] = dict(result.meta.frequency_reference["axes"])
            return self._attach_scp_processing_trace(
                result,
                requested=requested,
                applied={
                    "fft": True,
                    "fft_order": ("F2", "F1"),
                    "fft_convention": (
                        "var2pipe -noaswap",
                        "FT -df" if digital_filter == "phase" else "FT -nodf",
                        "ZF 2N",
                        "FT -real",
                    ),
                    **requested,
                    **filter_trace,
                },
            )
        if self._supports_qf_fft or self._supports_states_fft or supports_echo:
            if (
                any(
                    value is not None
                    for value in (apodization, lb, gb, ssb, pow, phase)
                )
                or (size is not None and not self._supports_qf_fft)
                or phc0
                or phc1
            ):
                raise ValueError("normalized 2D processing supports FFT only")
            if self._supports_states_fft or supports_echo:
                from .processing.digital_filter import resolve_group_delay  # noqa: PLC0415
                from .processing.channel_interop import process_echo_antiecho_fft  # noqa: PLC0415
                from .processing.channel_interop import process_states_fft  # noqa: PLC0415

                widths = self._nmr_meta.spectral_width_hz
                from .interop import _normalize_states_components  # noqa: PLC0415

                ds = _normalize_states_components(ds)
                reconstruction = {}
                indirect_fft = direct_fft = "NMRPipe FT -nodf"
                filter_trace = {}
                if supports_echo:
                    method = digital_filter
                    if method is None and bruker_group_delay is not None:
                        method = "phase"
                    delay, delay_source = None, None
                    if method is not None:
                        delay, delay_source = resolve_group_delay(
                            ds, bruker_group_delay
                        )
                    result = process_echo_antiecho_fft(
                        ds,
                        widths,
                        digital_filter=method,
                        group_delay=delay,
                        delay_source=delay_source,
                    )
                    if echo_antiecho is not None:
                        reconstruction["echo_antiecho"] = echo_antiecho
                    if result.meta.get("digital_filter") is not None:
                        result.meta.bruker_digital_filter = dict(
                            result.meta.digital_filter
                        )
                    if digital_filter is not None:
                        reconstruction["digital_filter"] = digital_filter
                    if bruker_group_delay is not None:
                        reconstruction["bruker_group_delay"] = float(bruker_group_delay)
                    if method is not None:
                        filter_trace["digital_filter"] = dict(
                            result.meta.digital_filter
                        )
                    if method == "phase":
                        direct_fft = "NMRPipe FT -df"
                else:
                    alternate = self.encoding[0] == "STATES-TPPI"
                    result = process_states_fft(ds, widths, alternate=alternate)
                    if alternate:
                        indirect_fft = "NMRPipe FT -alt"
                if reference is not None:
                    from .processing.interop_reference import _reference_interop_2d  # noqa: PLC0415

                    result = _reference_interop_2d(result, reference)
                    reconstruction["reference"] = dict(
                        result.meta.frequency_reference["axes"]
                    )
                return self._attach_scp_processing_trace(
                    result,
                    requested=reconstruction,
                    applied={
                        **reconstruction,
                        **filter_trace,
                        **({"echo_antiecho": "rance-kay"} if supports_echo else {}),
                        "fft": True,
                        "fft_order": ("F2", "F1"),
                        "fft_convention": (
                            direct_fft,
                            "NMRPipe TP",
                            indirect_fft,
                        ),
                    },
                )
            from .processing.qf_interop import process_qf_fft  # noqa: PLC0415

            result = process_qf_fft(ds, self._nmr_meta.spectral_width_hz, size=size)
            reference_trace = {}
            if reference is not None:
                from .processing.interop_reference import _reference_interop_2d  # noqa: PLC0415

                result = _reference_interop_2d(result, reference)
                reference_trace = {
                    "reference": dict(result.meta.frequency_reference["axes"])
                }
            return self._attach_scp_processing_trace(
                result,
                requested={
                    **({} if size is None else {"size": tuple(result.shape)}),
                    **reference_trace,
                },
                applied={
                    "fft": True,
                    "fft_order": ("F2", "F1"),
                    "fft_convention": ("NMRPipe FT -nodf", "NMRPipe FT -neg"),
                    **reference_trace,
                },
            )

        if self.ndim > 1:
            from .processing.fft_validation import (  # noqa: PLC0415
                _require_known_f1_quadrature,
            )

            for encoding in self.encoding or ():
                _require_known_f1_quadrature(encoding)
            msg = (
                "Outside supported normalized raw 2D profiles, public NMR processing supports "
                "only validated 1D experiments."
            )
            raise NotImplementedError(msg)

        if self._nmr_meta.normalized_interop and self.is_time_domain:
            import numpy as np  # noqa: PLC0415
            from spectrochempy import ur  # noqa: PLC0415

            if not np.iscomplexobj(ds.data):
                raise ValueError("normalized interop FFT requires complex samples")
            axis = ds.coord(0)
            if axis.units is None or not axis.units.is_compatible_with(ur.s):
                raise ValueError(
                    "normalized interop FFT requires a calibrated time axis"
                )
            values = np.asarray(axis.to("s").data)
            spacing = np.diff(values)
            acquisition = ds.meta.get("acquisition", {})
            sw = acquisition.get("spectral_width_hz")
            if sw is not None:
                if isinstance(sw, (bool, np.bool_)) or not isinstance(
                    sw, (int, float, np.integer, np.floating)
                ):
                    raise ValueError("invalid normalized spectral width")
                try:
                    sw = float(sw)
                except (ValueError, OverflowError) as exc:
                    raise ValueError("invalid normalized spectral width") from exc
                if not np.isfinite(sw) or sw <= 0:
                    raise ValueError("invalid normalized spectral width")
            if (
                values.size < 2
                or not np.isfinite(values).all()
                or np.any(spacing <= 0)
                or not np.allclose(spacing, spacing[0], rtol=1e-9, atol=1e-14)
                or (
                    sw is not None
                    and not np.allclose(spacing, 1 / sw, rtol=1e-9, atol=1e-14)
                )
            ):
                raise ValueError(
                    "normalized interop FFT requires the declared uniform time grid"
                )
            if np.any(ds.mask):
                raise ValueError(
                    "normalized interop FFT does not support masked samples"
                )
        if reference is not None and not self._nmr_meta.normalized_interop:
            raise ValueError("explicit reference requires normalized interop data")

        if self.is_time_domain:
            result = self._process_time_domain(
                ds,
                apodization=apodization,
                lb=lb,
                gb=gb,
                ssb=ssb,
                pow=pow,
                size=size,
                phase=phase,
                phc0=phc0,
                phc1=phc1,
                explicit_arguments=explicit_arguments,
                physical_fft=reference is not None,
                prepare_time_filter=prepare_time_filter,
            )
        elif self.is_frequency_domain:
            if self._nmr_meta.normalized_interop:
                if size is not None:
                    raise ValueError(
                        "normalized frequency spectra cannot request time-domain zero filling"
                    )
                if phase is not None and not self._nmr_meta.iscomplex[0]:
                    raise ValueError(
                        "phase correction requires an available imaginary component"
                    )
            self._reject_frequency_domain_apodization_requests(
                apodization,
                lb=lb,
                gb=gb,
                ssb=ssb,
                pow=pow,
            )
            result = self._process_frequency_domain(
                ds,
                phase=phase,
                phc0=phc0,
                phc1=phc1,
                explicit_arguments=explicit_arguments,
            )
        else:
            msg = f"Cannot process data in '{self.domain}' domain"
            raise RuntimeError(msg)
        if reference is not None:
            from .processing.interop_reference import reference_interop_1d  # noqa: PLC0415

            result = reference_interop_1d(result, reference=reference)
            trace = result.meta.nmr_processing["scp_processing"]
            requested = dict(trace["requested"])
            applied = dict(trace["applied"])
            requested["reference"] = reference
            applied["frequency_reference"] = dict(result.meta.frequency_reference)
            result = self._attach_scp_processing_trace(
                result, requested=requested, applied=applied
            )
        return result

    def _process_qsim_pknl(
        self,
        ds,
        *,
        apodization,
        lb,
        gb,
        ssb,
        pow,
        size,
        phase,
        phc0,
        phc1,
        explicit_arguments,
    ):
        from .processing.topspin_replay import process_qsim_pknl  # noqa: PLC0415

        apodization_kwargs = self._validate_apodization_arguments(
            apodization, lb=lb, gb=gb, ssb=ssb, pow=pow
        )
        if apodization is not None and apodization.lower() != "em":
            raise ValueError("QSIM PKNL supports only exponential apodization")
        if phase not in (None, "manual") or (phase is None and (phc0 or phc1)):
            raise ValueError(
                "QSIM PKNL accepts phase=None or explicit manual phase angles"
            )
        if not np.isfinite([phc0, phc1]).all():
            raise ValueError("QSIM PKNL requires finite phase angles")
        lb_hz = None
        if apodization is not None:
            lb_hz = self._as_hz_quantity(apodization_kwargs.get("lb", 1.0)).magnitude
        result, filter_trace = process_qsim_pknl(
            ds, size=size, lb_hz=lb_hz, phase_zero=phc0, phase_first=phc1
        )
        requested = self._build_requested_trace(
            explicit_arguments,
            apodization=apodization,
            apodization_kwargs=apodization_kwargs,
            size=size,
            phase=phase,
            phc0=phc0,
            phc1=phc1,
        )
        applied = {
            "digital_filter": filter_trace,
            "fft": True,
            "axis_calibration": "procs",
        }
        if apodization is not None:
            applied.update(apodization="em", lb=lb_hz * ur.Hz)
        if phase == "manual":
            applied["phase"] = self._build_applied_phase_trace(
                phase, phc0=phc0, phc1=phc1
            )
        return self._attach_scp_processing_trace(
            result, requested={**requested, "digital_filter": "pknl"}, applied=applied
        )

    def _reject_frequency_domain_apodization_requests(
        self,
        apodization: str | None,
        *,
        lb: float | Quantity | None,
        gb: float | Quantity | None,
        ssb: float | None,
        pow: float | None,
    ) -> None:
        """Reject explicit apodization requests on already transformed spectra."""
        provided = {
            "apodization": apodization,
            "lb": lb,
            "gb": gb,
            "ssb": ssb,
            "pow": pow,
        }
        non_null = [name for name, value in provided.items() if value is not None]
        if not non_null:
            return

        names = ", ".join(non_null)
        msg = (
            "Frequency-domain datasets cannot accept apodization requests in "
            f"Experiment.process(). Received: {names}. Use apodization only on "
            "time-domain FIDs, or call process() without apodization arguments "
            "to preserve the existing frequency-domain workflow."
        )
        raise RuntimeError(msg)

    def _process_time_domain(
        self,
        ds: NDDataset,
        *,
        apodization: str | None,
        lb: float | Quantity | None,
        gb: float | Quantity | None,
        ssb: float | None,
        pow: float | None,
        size: int | None,
        phase: str | None,
        phc0: float,
        phc1: float,
        explicit_arguments: dict[str, bool],
        physical_fft: bool,
        prepare_time_filter: bool,
    ) -> NDDataset:
        """Process time-domain data: apodize → zero-fill → FFT → phase."""
        work = ds.copy()

        # 1. Apodization
        apodization_kwargs = self._validate_apodization_arguments(
            apodization,
            lb=lb,
            gb=gb,
            ssb=ssb,
            pow=pow,
        )
        requested = self._build_requested_trace(
            explicit_arguments,
            apodization=apodization,
            apodization_kwargs=apodization_kwargs,
            size=size,
            phase=phase,
            phc0=phc0,
            phc1=phc1,
        )
        applied: dict[str, object] = {}
        if prepare_time_filter:
            requested["digital_filter"] = "time"
            correction = ds.meta.acquisition["digital_filter"]
            previous = self.dataset.meta.acquisition.get("digital_filter")
            if correction != previous:
                applied["digital_filter"] = dict(correction)
        if apodization is not None:
            work = self._apply_apodization(work, apodization, **apodization_kwargs)
            applied["apodization"] = apodization.lower()
            applied.update(self._normalize_trace_mapping(apodization_kwargs))

        # 2. Zero-filling / FFT sizing
        if size is not None:
            initial_size = int(work.shape[-1])
            from spectrochempy.processing.fft.zero_filling import (  # noqa: PLC0415
                zf_size,
            )

            work = zf_size(work, size=size)
            if int(work.shape[-1]) != initial_size:
                applied["zero_filling"] = {"size": int(work.shape[-1])}

        # Keep the recorded angles available for an explicit metadata phase.
        # Neutralize them before FFT for compatibility with older core versions.
        phase_metadata = {
            key: work.meta.get(key)
            for key in ("phased", "phc0", "phc1", "exptc", "pivot", "physical_pivots")
        }
        work.meta.readonly = False
        for key in ("phc0", "phc1", "exptc", "pivot"):
            work.meta[key] = [0] * work.ndim
        work.meta.physical_pivots = [False] * work.ndim
        work = work.fft(_interop_physical_fft=physical_fft)
        work.meta.readonly = False
        work.meta.pivot = [0] * work.ndim
        work.meta.physical_pivots = [False] * work.ndim
        work.meta.readonly = True
        applied["fft"] = True

        # 3b. Encoding-specific intermediate phase convention adjustments
        work = self._apply_default_post_fft_phase(work)

        # 4. Phase correction
        if phase is not None:
            if phase == "metadata":
                work.meta.readonly = False
                for key, value in phase_metadata.items():
                    if value:
                        work.meta[key] = value
                if not phase_metadata["phased"]:
                    work.meta.phased = [False] * work.ndim
            work = self._apply_phase(work, phase, phc0=phc0, phc1=phc1)
            applied["phase"] = self._build_applied_phase_trace(
                phase,
                phc0=phc0,
                phc1=phc1,
            )

        # 5. Preserve the public display while explicit physical referencing
        # keeps the canonical grid for the reference transformation.
        legacy_display = not physical_fft and ds.meta.get("acquisition", {}).get(
            "legacy_presentation"
        )
        calibrated = (
            work
            if self._nmr_meta.normalized_interop and not legacy_display
            else self._calibrate_1d_spectral_axis(work)
        )
        if self._axis_calibration_changed_axis(work, calibrated):
            applied["axis_calibration"] = str(calibrated.coord(0).units)
        return self._attach_scp_processing_trace(
            calibrated,
            requested=requested,
            applied=applied,
        )

    def _process_frequency_domain(
        self,
        ds: NDDataset,
        *,
        phase: str | None,
        phc0: float,
        phc1: float,
        explicit_arguments: dict[str, bool],
    ) -> NDDataset:
        """Process frequency-domain data: phase only (no re-FFT)."""
        work = ds.copy()
        requested = self._build_requested_trace(
            explicit_arguments,
            apodization=None,
            apodization_kwargs={},
            size=None,
            phase=phase,
            phc0=phc0,
            phc1=phc1,
        )
        applied: dict[str, object] = {}

        if phase is not None:
            work = self._apply_phase(work, phase, phc0=phc0, phc1=phc1)
            applied["phase"] = self._build_applied_phase_trace(
                phase,
                phc0=phc0,
                phc1=phc1,
            )

        return self._attach_scp_processing_trace(
            work,
            requested=requested,
            applied=applied,
        )

    def _build_requested_trace(
        self,
        explicit_arguments: dict[str, bool],
        *,
        apodization: str | None,
        apodization_kwargs: dict[str, float | Quantity],
        size: int | None,
        phase: str | None,
        phc0: float,
        phc1: float,
    ) -> dict[str, object]:
        """Record only the arguments explicitly provided by the user."""
        requested: dict[str, object] = {}
        if explicit_arguments["apodization"]:
            requested["apodization"] = apodization
        for name, value in apodization_kwargs.items():
            if explicit_arguments[name]:
                requested[name] = self._normalize_trace_value(name, value)
        if explicit_arguments["size"]:
            requested["size"] = int(size) if size is not None else None
        if explicit_arguments["phase"]:
            requested["phase"] = phase
        if explicit_arguments["phc0"]:
            requested["phc0"] = self._normalize_trace_value("phc0", phc0)
        if explicit_arguments["phc1"]:
            requested["phc1"] = self._normalize_trace_value("phc1", phc1)
        return requested

    def _normalize_trace_mapping(
        self,
        mapping: dict[str, float | Quantity],
    ) -> dict[str, object]:
        """Normalize trace values to a persistence-friendly public shape."""
        return {
            name: self._normalize_trace_value(name, value)
            for name, value in mapping.items()
        }

    def _normalize_trace_value(
        self,
        name: str,
        value: float | int | str | Quantity | None,
    ) -> object:
        """Normalize trace values with the public units expected by the contract."""
        if name in {"lb", "gb"} and value is not None:
            return self._as_hz_quantity(value)
        if name in {"phc0", "phc1"} and value is not None:
            return float(value) * ur.deg
        if name == "size" and value is not None:
            return int(value)
        return value

    def _as_hz_quantity(self, value: float | Quantity) -> Quantity:
        """Represent frequency-like processing values as quantities in Hz."""
        if isinstance(value, Quantity):
            return value.to(ur.Hz)
        return float(value) * ur.Hz

    def _build_applied_phase_trace(
        self,
        mode: str,
        *,
        phc0: float,
        phc1: float,
    ) -> dict[str, object]:
        """Record only the phase information actually consumed by the phase step."""
        phase_trace: dict[str, object] = {"mode": mode}
        if mode == "manual":
            phase_trace["phc0"] = self._normalize_trace_value("phc0", phc0)
            phase_trace["phc1"] = self._normalize_trace_value("phc1", phc1)
        return phase_trace

    def _axis_calibration_changed_axis(
        self, before: NDDataset, after: NDDataset
    ) -> bool:
        """Return True when the final calibration step changed the public axis."""
        before_coord = before.coord(0)
        after_coord = after.coord(0)
        if str(before_coord.units) != str(after_coord.units):
            return True
        if before_coord.title != after_coord.title:
            return True
        return not np.array_equal(
            np.asarray(before_coord.data), np.asarray(after_coord.data)
        )

    def _attach_scp_processing_trace(
        self,
        ds: NDDataset,
        *,
        requested: dict[str, object],
        applied: dict[str, object],
    ) -> NDDataset:
        """Attach the SpectroChemPy processing trace to the result dataset only."""
        readonly = ds.meta.readonly
        ds.meta.readonly = False

        existing = getattr(ds.meta, "nmr_processing", None)
        nmr_processing = dict(existing) if existing is not None else {}
        nmr_processing["observed_state"] = {
            "processing_history": "spectrochempy_process_recorded"
        }
        nmr_processing["scp_processing"] = {
            "requested": requested,
            "applied": applied,
        }
        ds.meta["nmr_processing"] = nmr_processing
        ds.meta.readonly = readonly
        return ds

    def _validate_apodization_arguments(
        self,
        apodization: str | None,
        *,
        lb: float | Quantity | None,
        gb: float | Quantity | None,
        ssb: float | None,
        pow: float | None,
    ) -> dict[str, float | Quantity]:
        """Validate the explicit public apodization contract."""
        provided = {
            "lb": lb,
            "gb": gb,
            "ssb": ssb,
            "pow": pow,
        }
        non_null = {
            name: value for name, value in provided.items() if value is not None
        }

        if apodization is None:
            if non_null:
                names = ", ".join(sorted(non_null))
                msg = (
                    "Explicit apodization parameters require an apodization mode. "
                    f"Received parameters without apodization: {names}."
                )
                raise ValueError(msg)
            return {}

        func_name = apodization.lower()
        if func_name not in _APODIZATION_ALLOWED_PARAMS:
            msg = (
                f"Unknown apodization function: {func_name!r}. Use 'em', 'gm', or 'sp'."
            )
            raise ValueError(msg)

        allowed = set(_APODIZATION_ALLOWED_PARAMS[func_name])
        invalid = sorted(name for name in non_null if name not in allowed)
        if invalid:
            names = ", ".join(invalid)
            msg = (
                f"Apodization {func_name!r} does not accept parameter(s): {names}. "
                f"Allowed parameters: {', '.join(_APODIZATION_ALLOWED_PARAMS[func_name])}."
            )
            raise ValueError(msg)

        validated: dict[str, float | Quantity] = {}
        for name in _APODIZATION_ALLOWED_PARAMS[func_name]:
            value = provided[name]
            if value is None:
                continue
            validated[name] = self._validate_apodization_parameter(
                func_name, name, value
            )
        return validated

    def _validate_apodization_parameter(
        self,
        func_name: str,
        param_name: str,
        value: float | Quantity,
    ) -> float | Quantity:
        """Validate one explicit apodization parameter."""
        if param_name in {"lb", "gb"}:
            return self._validate_frequency_like_parameter(func_name, param_name, value)
        if param_name == "ssb":
            if isinstance(value, Quantity):
                msg = f"Parameter 'ssb' for apodization {func_name!r} must be a plain scalar."
                raise TypeError(msg)
            if not isinstance(value, Real):
                msg = f"Parameter 'ssb' for apodization {func_name!r} must be a real scalar."
                raise TypeError(msg)
            magnitude = float(value)
            if not np.isfinite(magnitude):
                msg = f"Parameter 'ssb' for apodization {func_name!r} must be finite."
                raise ValueError(msg)
            if magnitude <= 0.0:
                msg = "Parameter 'ssb' for apodization 'sp' must be strictly positive."
                raise ValueError(msg)
            return magnitude
        if param_name == "pow":
            if isinstance(value, Quantity):
                msg = f"Parameter 'pow' for apodization {func_name!r} must be a plain scalar."
                raise TypeError(msg)
            if not isinstance(value, Real):
                msg = f"Parameter 'pow' for apodization {func_name!r} must be a real scalar."
                raise TypeError(msg)
            magnitude = float(value)
            if not np.isfinite(magnitude):
                msg = f"Parameter 'pow' for apodization {func_name!r} must be finite."
                raise ValueError(msg)
            if magnitude not in (1.0, 2.0):
                msg = "Parameter 'pow' for apodization 'sp' must be 1 or 2."
                raise ValueError(msg)
            return int(magnitude)

        msg = f"Unsupported apodization parameter {param_name!r}."
        raise ValueError(msg)

    def _validate_frequency_like_parameter(
        self,
        func_name: str,
        param_name: str,
        value: float | Quantity,
    ) -> float | Quantity:
        """Validate frequency-like explicit apodization parameters."""
        if isinstance(value, Quantity):
            if value.dimensionality != ur.Hz.dimensionality:
                msg = (
                    f"Parameter {param_name!r} for apodization {func_name!r} must "
                    "have frequency units compatible with Hz."
                )
                raise ValueError(msg)
            magnitude = float(value.magnitude)
        else:
            if not isinstance(value, Real):
                msg = (
                    f"Parameter {param_name!r} for apodization {func_name!r} must "
                    "be a real scalar or a Quantity."
                )
                raise TypeError(msg)
            magnitude = float(value)

        if not np.isfinite(magnitude):
            msg = f"Parameter {param_name!r} for apodization {func_name!r} must be finite."
            raise ValueError(msg)
        return value

    def _apply_apodization(self, ds: NDDataset, func_name: str, **kwargs) -> NDDataset:
        """Apply an apodization function by name."""
        func_name = func_name.lower()
        from spectrochempy.processing.fft.apodization import em  # noqa: PLC0415
        from spectrochempy.processing.fft.apodization import gm  # noqa: PLC0415
        from spectrochempy.processing.fft.apodization import sp  # noqa: PLC0415

        apodizers = {
            "em": em,
            "gm": gm,
            "sp": sp,
        }
        if func_name not in apodizers:
            msg = (
                f"Unknown apodization function: {func_name!r}. Use 'em', 'gm', or 'sp'."
            )
            raise ValueError(msg)
        return apodizers[func_name](ds, **kwargs)

    def _apply_phase(
        self, ds: NDDataset, mode: str, *, phc0: float, phc1: float
    ) -> NDDataset:
        """Apply phase correction."""
        from spectrochempy.processing.fft.phasing import pk  # noqa: PLC0415

        # Ensure phased metadata exists — processed data from readers
        # may have phased=None, which pk() cannot handle.
        # The reader sets meta.readonly=True; unlock before patching.
        work = ds.copy()
        work.meta.readonly = False
        if getattr(work.meta, "phased", None) is None:
            work.meta["phased"] = [False] * work.ndim
        if getattr(work.meta, "phc0", None) is None:
            work.meta["phc0"] = [0.0] * work.ndim
        if getattr(work.meta, "phc1", None) is None:
            work.meta["phc1"] = [0.0] * work.ndim
        if getattr(work.meta, "exptc", None) is None:
            work.meta["exptc"] = [0.0] * work.ndim
        if getattr(work.meta, "pivot", None) is None:
            work.meta["pivot"] = [0.0] * work.ndim

        if mode == "manual":
            return pk(work, phc0=phc0, phc1=phc1, rel=True)
        if mode == "metadata":
            return pk(work)
        msg = f"Unknown phase mode: {mode!r}. Use 'manual' or 'metadata'."
        raise ValueError(msg)

    def _apply_default_post_fft_phase(self, ds: NDDataset) -> NDDataset:
        """
        Apply encoding-specific convention fixes after the first FFT pass.

        For 2D Bruker Echo-Antiecho data, a -90° zero-order phase on the
        direct-dimension spectrum provides the correct intermediate convention
        before the second transform along F1. Without this step, the final real
        spectrum remains in quadrature relative to the TopSpin processed
        reference even though the magnitude peak is correctly positioned.
        """
        encoding = self.encoding or ()
        if self.ndim >= 2 and "ECHO-ANTIECHO" in encoding:
            return self._apply_phase(ds, "manual", phc0=-90.0, phc1=0.0)
        return ds

    def _calibrate_1d_spectral_axis(self, ds: NDDataset) -> NDDataset:
        """
        Normalize the final 1D frequency axis to ppm when possible.

        Some readers preserve enough information for ``fft()`` to create a
        frequency-domain axis in Hz but not to complete the final ppm
        calibration automatically.  The canonical NMR metadata already carries
        the spectrometer frequency and nucleus information, so finalize the
        public 1D output here in a vendor-independent way.
        """
        if ds.ndim != 1:
            return ds

        coord = ds.coord(0)
        sfo = self._nmr_meta.spectrometer_freq_mhz
        sw_hz = self._nmr_meta.spectral_width_hz
        nuclei = self._nmr_meta.nuclei
        if not sfo or sfo[0] is None:
            return ds

        work = ds.copy()
        work.meta.readonly = False
        coord = work.coord(0)
        from spectrochempy.core.units import ur  # noqa: PLC0415

        acquisition = self.dataset.meta.get("acquisition", {})
        origin = self.dataset.origin
        if (
            (
                origin in {"agilent", "jeol", "tecmag", "simpson"}
                or (
                    not origin
                    and not self.dataset.meta.get("origin")
                    and acquisition.get("legacy_presentation")
                )
            )
            and self.source_kind == "fid"
            and sw_hz
            and sw_hz[0] is not None
            and coord.size
        ):
            raw_offset = self.dataset.meta.get("offset") or [None]
            offset_ppm = float(
                acquisition.get("carrier_offset_ppm", raw_offset[0]) or 0.0
            )

            ppm_width = float(sw_hz[0]) / float(sfo[0])
            ppm_axis = descending_fft_grid(coord.size, ppm_width, offset_ppm)

            from spectrochempy.core.dataset.coord import Coord  # noqa: PLC0415

            newcoord = Coord(ppm_axis, units="ppm", rounding=False, sigdigits=15)
            newcoord.meta["acquisition_frequency"] = float(sfo[0]) * ur.MHz
            work.set_coordset(newcoord)
            coord = newcoord
        else:
            if str(coord.units) == "ppm":
                return work
            coord.meta["acquisition_frequency"] = float(sfo[0]) * ur.MHz
            coord.ito("ppm")

        if nuclei and nuclei[0]:
            nucleus = str(nuclei[0])
            match = re.match(r"([^a-zA-Z]+)([a-zA-Z]+)", nucleus)
            nucleus_label = rf"$^{{{match[1]}}}{match[2]}$" if match else nucleus
            coord.title = rf"$\delta\ {nucleus_label}$"

        return work

    # ------------------------------------------------------------------
    # Summary and representation
    # ------------------------------------------------------------------

    def _summary_fields(self) -> list[tuple[str, str]]:
        fields = [
            ("dimensions", str(self.ndim)),
            ("source kind", self.source_kind),
            ("domain", " × ".join(self.domains)),
        ]
        if self.nuclei:
            fields.append(("nuclei", " × ".join(self.nuclei)))
        if self.encoding:
            fields.append(("encoding", " × ".join(self.encoding)))
        fields.append(("processable", "yes" if self.is_processable else "no"))
        if self._supports_tppi_fft:
            fields.append(("public processing", "TPPI FFT"))
        elif self._supports_qf_fft:
            fields.append(("public processing", "normalized 2D QF FFT only"))
        elif self._supports_states_fft:
            fields.append(
                ("public processing", f"normalized {self.encoding[0]} 2D FFT only")
            )
        elif self._supports_echo_antiecho_fft:
            fields.append(("public processing", "echo/anti-echo FFT"))
        elif self.ndim >= 2:
            fields.append(("public processing", "1D only"))
        return fields

    def summary(self) -> str:
        """Return a concise human-readable summary of the experiment."""
        lines = [f"  {key}: {value}" for key, value in self._summary_fields()]
        return "\n".join(["NMR Experiment", *lines])

    def _repr_html_(self) -> str:
        """Display acquisition metadata without rendering the underlying arrays."""
        from spectrochempy_nmr._result_display import _result_html

        fields = self._summary_fields()
        shape = " × ".join(map(str, self.dataset.shape))
        if self.is_multi_dataset:
            fields.extend(
                [
                    ("datasets", str(len(self._datasets))),
                    ("first dataset shape", shape),
                ]
            )
        else:
            fields.append(("shape", shape))
        report = self.validate()
        errors, warnings = report.errors, report.warnings
        diagnostics = [("Error", message) for message in errors]
        diagnostics.extend(("Warning", message) for message in warnings)
        if diagnostics:
            counts = f"Errors: {len(errors)} · Warnings: {len(warnings)}"
            fields.append(("metadata checks", counts))
        return _result_html("NMR Experiment", fields, (), diagnostics)

    def __repr__(self) -> str:
        kind = self.source_kind
        doms = " × ".join(self.domains)
        nucs = " × ".join(self.nuclei) if self.nuclei else "?"
        return (
            f"Experiment(kind={kind!r}, domain={doms!r}, "
            f"nuclei={nucs!r}, ndim={self.ndim})"
        )
