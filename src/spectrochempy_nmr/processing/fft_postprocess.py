"""NMR-specific post-processing for FFT results (axis labels, ppm conversion)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from numbers import Real

import numpy as np

from spectrochempy.core.dataset.coord import Coord  # noqa: PLC0415
from spectrochempy.core.units import ur

from ._fft_grid import descending_fft_grid
from .fft_validation import _positive_scalar


def _meta_dim_index(new, dim):
    """Resolve the metadata index matching the target dataset dimension."""
    if isinstance(dim, str):
        return new.dims.index(dim)
    axis, _ = new.get_axis(dim, negative_axis=False)
    return axis


def _install_legacy_fft_spacing():
    """Supply the nominal step of generated FFT grids on older Core."""
    original = Coord.spacing
    if hasattr(Coord, "_remember_uniform_grid") or original.fget.__module__ == __name__:
        return

    @original.getter
    def spacing(coord):
        measured = original.fget(coord)
        step = coord.meta.get("nmr_fft_step_hz")
        if (
            isinstance(step, Real)
            and np.isfinite(step)
            and step < 0
            and coord.units == ur.Hz
            and coord.linear
            and coord.size > 1
            and measured is not None
            and np.ndim(measured.magnitude)
        ):
            # Use the same stored values as the original spacing property.
            # Coord.data can round a separate display view on older Core.
            values = coord._data
            intervals = np.diff(values)
            roundoff = 4 * np.spacing(np.max(np.abs(values)))
            if np.all(intervals < 0) and np.allclose(
                intervals, step, rtol=0, atol=roundoff
            ):
                return step * ur.Hz
        return measured

    Coord.spacing = spacing


def _descending_fft_hz_coord(size, width, center):
    bins = descending_fft_grid(size, width, center)
    coord = Coord(bins, units="Hz", rounding=False, sigdigits=15)
    if not hasattr(Coord, "_remember_uniform_grid"):
        coord.meta["nmr_fft_step_hz"] = -width / size
    return coord


def _apply_interop_fft_presentation(dataset, dim, *, ppm, physical, acquisition=None):
    if acquisition is None:
        acquisition = dataset.meta.get("acquisition", {})
    display = acquisition.get("fft_display_axis")
    if physical:
        width = acquisition.get("spectral_width_hz")
        if width is not None:
            size = dataset.shape[dataset.dims.index(dim)]
            bins = (np.arange(size, dtype=float) - size // 2) * (float(width) / size)
            dataset.coordset[dim] = Coord(
                bins, units="Hz", title="frequency", rounding=False, sigdigits=15
            )
        if acquisition.get("fft_initial_phase") is not None:
            from spectrochempy import ur  # noqa: PLC0415

            dataset.meta.phc0 = [0 * ur.degree]
            dataset.meta.phc1 = [0 * ur.degree]
        return
    if display is None:
        return
    from spectrochempy import ur  # noqa: PLC0415

    if (
        not isinstance(display, Mapping)
        or display.get("grid") != "inclusive-endpoints"
        or display.get("direction") != "decreasing"
    ):
        raise ValueError("unsupported interop FFT display grid")
    center = float(display["center_hz"])
    width = float(display["spectral_width_hz"])
    frequency = float(display["reference_frequency_mhz"])
    if not np.isfinite([center, width, frequency]).all() or min(width, frequency) <= 0:
        raise ValueError("invalid interop FFT display calibration")
    axis = dataset.coordset[dim]
    size = axis.size
    acquisition_width = acquisition.get("spectral_width_hz")
    if size > 1 and acquisition_width is not None:
        measured_width = np.ptp(axis.data) * size / (size - 1)
        if not np.isclose(measured_width, acquisition_width, rtol=1e-3, atol=0):
            return
    # The provider descriptor supplies the calibration for the new FFT grid.
    coord = _descending_fft_hz_coord(size, width, center)
    coord.name = dim
    coord.show_datapoints = False
    coord.meta["acquisition_frequency"] = frequency * ur.MHz
    nucleus = acquisition.get("nucleus") or ""
    match = re.fullmatch(r"(\d+)([a-zA-Z]+)", nucleus)
    label = f"^{{{match[1]}}}{match[2]}" if match else nucleus
    coord.title = f"${label}$ frequency"
    if ppm:
        coord.ito("ppm")
        coord.title = rf"$\delta\ {label}$"
    if "physical_axis" in acquisition:
        values = coord.data
        if not np.isfinite(values).all() or not np.all(values[1:] < values[:-1]):
            raise ValueError("unrepresentable interop FFT display grid")
    dataset.coordset[dim] = coord


def _topspin_xf2_reference(dataset):
    acquisition = dataset.meta.get("acquisition", {})
    try:
        sw = acquisition["spectral_width_hz"][-1]
        sf = acquisition["reference_frequency_mhz"][-1]
        carrier = acquisition["acquisition_frequency_mhz"][-1]
        valid = all(
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
            and value > 0
            for value in (sw, sf, carrier)
        )
    except (KeyError, TypeError, IndexError):
        valid = False
    if not valid:
        raise ValueError(
            "XF2 requires a finite positive F2 reference in normalized acquisition"
        )
    return sw, sf, carrier


def _topspin_xf2_axis(dataset, size):
    sw, sf, carrier = _topspin_xf2_reference(dataset)
    axis = Coord(
        descending_fft_grid(size, sw / sf, (carrier - sf) * 1e6 / sf),
        units="ppm",
        title="F2 chemical shift",
        rounding=False,
        sigdigits=15,
    )
    axis.meta["reference_frequency"] = sf * ur.MHz
    return axis


def _fft_postprocess_result(new, dim=-1, inv=False, **kwargs):
    """
    Apply NMR-specific coordinate creation and unit conversion after FFT.

    This handler is registered on ``fft.postprocess_result`` and recreates
    the spectral axis when the dataset carries NMR metadata (``sfo1``,
    ``bf1``, ``sw_h``, ``nuc1``).
    """
    if kwargs.get("convention") == "topspin-xf2":
        axis = _topspin_xf2_axis(new, new.shape[-1])
        new.coordset[dim] = axis
        readonly = new.meta.readonly
        new.meta.readonly = False
        if not new.meta.phased:
            new.meta.phased = [False] * new.ndim
        new.meta.phased[-1] = True
        for name, zero in (
            ("phc0", 0 * ur.degree),
            ("phc1", 0 * ur.degree),
            ("pivot", 0),
            ("exptc", 0),
            ("physical_pivots", False),
        ):
            values = list(new.meta.get(name) or [zero] * new.ndim)
            values[-1] = zero
            new.meta[name] = values
        new.meta.readonly = readonly
        return new

    if new.meta.get("quadrature_mode") == "series-stored-2d":
        readonly = new.meta.readonly
        new.meta.readonly = False
        flags = list(new.meta.isfreq)
        flags[_meta_dim_index(new, dim)] = not inv
        if new.meta.acquisition.get("legacy_presentation") is not None:
            new.meta.data_domain = (
                "frequency" if all(flags) else "mixed" if any(flags) else "time"
            )
        new.meta.readonly = readonly
        return new

    if new.meta.get("quadrature_mode") == "simpson-stored-complex-2d":
        readonly = new.meta.readonly
        new.meta.readonly = False
        flags = list(new.meta.isfreq)
        flags[_meta_dim_index(new, dim)] = not inv
        new.meta.isfreq = flags
        if all(flags):
            new.meta.data_domain, new.meta.stage = "frequency", "spectrum"
        elif any(flags):
            new.meta.data_domain, new.meta.stage = "mixed", "mixed"
        else:
            new.meta.data_domain, new.meta.stage = "time", "acquisition"
        new.meta.readonly = readonly
        return new

    if new.meta.get("quadrature_mode") in (
        "states-stored-2d",
        "tppi-stored-2d",
        "f2-traces-stored-2d",
    ):
        readonly = new.meta.readonly
        new.meta.readonly = False
        new.meta.stage = "acquisition" if inv else "F2-spectrum"
        new.meta.data_domain = "time" if inv else "mixed"
        if new.meta.quadrature_mode == "f2-traces-stored-2d":
            index = _meta_dim_index(new, dim)
            flags = list(new.meta.isfreq)
            flags[index] = not inv
            new.meta.isfreq = flags
        new.meta.readonly = readonly
        return new

    if getattr(new.meta, "component_axis", None) == "c":
        transformed = new.dims[-1]
        if transformed == "x" and new.meta.stage == "acquisition":
            new.meta.readonly = False
            new.meta.stage = "F2-spectrum"
            new.meta.readonly = True
        if new.meta.storage_profile == "bruker-states-trace-pairs":
            new.meta.readonly = False
            if transformed == "x":
                idx = new.dims.index("y")
                pending = new.meta.encoding[idx]
                if pending.startswith("PENDING-F2:"):
                    new.meta.encoding[idx] = "INDIRECT:" + pending.removeprefix(
                        "PENDING-F2:"
                    )
                    new.meta.stage = "F2-spectrum"
            elif transformed == "y":
                new.meta.stage = "spectrum"
                new.meta.component_labels = ("F1_R", "F1_I")
                new.coordset["c"] = Coord.arange(2, dims="c", labels=["F1_R", "F1_I"])
            new.meta.readonly = True

    if new.ndim == 1 and (
        new.meta.get("quadrature_mode") == "complex-1d"
        or new.meta.get("acquisition", {}).get("frequency_axis") is not None
    ):
        readonly = new.meta.readonly
        new.meta.readonly = False
        try:
            new.meta.data_domain = "time" if inv else "frequency"
            if not inv:
                axis = new.dims[_meta_dim_index(new, dim)]
                _apply_interop_fft_presentation(
                    new,
                    axis,
                    ppm=kwargs.get("ppm", True),
                    physical=kwargs.get("_interop_physical_fft", False),
                )
            reference = new.meta.get("frequency_reference")
            if inv and reference:
                size = new.shape[0]
                dwell = 1 / (size * reference["bin_width_hz"])
                coord = Coord(
                    np.arange(size) * dwell,
                    units="s",
                    rounding=False,
                    sigdigits=15,
                )
                coord.title = "time"
                new.set_coordset(coord)
                new.meta.last_frequency_reference = dict(reference)
                new.meta.frequency_reference = None
            elif inv:
                acquisition = new.meta.get("acquisition", {})
                if acquisition.get("fft_display_axis") is not None:
                    width = acquisition["spectral_width_hz"]
                    axis = new.dims[_meta_dim_index(new, dim)]
                    new.coordset[axis] = Coord(
                        np.arange(new.shape[0]) * (1e6 / width),
                        units="us",
                        title="time",
                        rounding=False,
                        sigdigits=15,
                    )
        finally:
            new.meta.readonly = readonly
        return new

    presentation = new.meta.get("fft_presentation")
    if presentation is not None:
        index = _meta_dim_index(new, dim)
        dimension = new.dims[index]
        descriptor = presentation[dimension]
        transformed = set(new.meta.get("fft_presentation_transformed", ()))
        if inv:
            if dimension in transformed:
                new.data = np.conj(new.data)
                transformed.remove(dimension)
            size = new.shape[index]
            new.coordset[dimension] = Coord(
                np.arange(size) / descriptor["spectral_width_hz"],
                units="s",
                title="time",
                rounding=False,
                sigdigits=15,
            )
        else:
            transformed.add(dimension)
            _apply_interop_fft_presentation(
                new,
                dimension,
                ppm=kwargs.get("ppm", True),
                physical=False,
                acquisition=descriptor,
            )
        readonly = new.meta.readonly
        new.meta.readonly = False
        new.meta.fft_presentation_transformed = tuple(
            name for name in presentation if name in transformed
        )
        flags = list(new.meta.isfreq)
        flags[index] = not inv
        f2 = next(
            i
            for i, name in enumerate(new.dims)
            if name in presentation and presentation[name]["physical_axis"] == "F2"
        )
        new.meta.encoding = []
        for name in new.dims:
            if name not in presentation:
                new.meta.encoding.append("CHANNELS")
                continue
            item = presentation[name]
            encoding = item.get("encoding", "CONJUGATE-FFT")
            if item["physical_axis"] == "F1" and not flags[f2]:
                encoding = "PENDING-F2:" + encoding
            new.meta.encoding.append(encoding)
        physical_flags = [
            flag
            for name, flag in zip(new.dims, flags, strict=True)
            if name in presentation
        ]
        if new.meta.component_axis == "c" and all(physical_flags):
            new.meta.stage = "spectrum"
            if new.meta.quadrature_mode in ("states", "states-tppi"):
                if new.meta.quadrature_mode == "states-tppi":
                    new.meta.tppi_alternation_state = "applied"
                new.meta.component_labels = ("F1_R", "F1_I")
                new.coordset["c"] = Coord.arange(2, dims="c", labels=["F1_R", "F1_I"])
            elif new.meta.quadrature_mode == "echo-antiecho-stored-2d":
                new.meta.echo_antiecho_reconstruction = "public-branch-fft"
        new.meta.data_domain = (
            "frequency"
            if all(physical_flags)
            else "mixed"
            if any(physical_flags)
            else "time"
        )
        new.meta.readonly = readonly
        return new

    # Only act when NMR metadata is present
    if not hasattr(new.meta, "sfo1") or new.meta.sfo1 is None:
        return new

    x = new.coordset[dim]
    size = x.size
    meta_idx = _meta_dim_index(new, dim)

    sfo1 = new.meta.sfo1[meta_idx]
    bf1 = new.meta.bf1[meta_idx] if new.meta.bf1 is not None else None
    sf = new.meta.sf[meta_idx] if new.meta.sf is not None else None
    if not inv and (
        not _positive_scalar(sfo1)
        or not _positive_scalar(sf)
        or (kwargs.get("ppm", True) and not _positive_scalar(bf1))
    ):
        # Keep the core frequency grid when the vendor reference is unavailable.
        if new.meta.isfreq is not None:
            new.meta.isfreq[meta_idx] = True
        return new
    sw = new.meta.sw_h[meta_idx]

    nuc1 = new.meta.nuc1[meta_idx] if new.meta.nuc1 is not None else None
    if nuc1:
        m = re.match(r"([^a-zA-Z]+)([a-zA-Z]+)", nuc1)
        nucleus = "^{" + m[1] + "}" + m[2] if m is not None else ""
    else:
        nucleus = ""

    if not inv:
        # time → frequency
        newcoord = _descending_fft_hz_coord(size, sw.to("Hz").m, (sfo1 - sf).to("Hz").m)
        newcoord.show_datapoints = False
        newcoord.name = x.name
        newcoord.title = f"${nucleus}$ frequency"
        # Store acquisition frequency for ppm conversion context
        if _positive_scalar(bf1):
            newcoord.meta["acquisition_frequency"] = bf1

        ppm = kwargs.get("ppm", True)
        if ppm:
            newcoord.ito("ppm")
            newcoord.title = rf"$\delta\ {nucleus}$"

        new.coordset[dim] = newcoord
    else:
        # frequency/ppm → time
        # Replace the generic core-created coordinate with a proper NMR time axis.
        deltat = (1.0 / sw.to("Hz")).to("us")

        newcoord = Coord(np.arange(size) * deltat, rounding=False, sigdigits=15)
        newcoord.name = x.name
        newcoord.title = "time"
        new.coordset[dim] = newcoord

    if getattr(new.meta, "isfreq", None) is not None:
        new.meta.isfreq[meta_idx] = not inv

    return new
