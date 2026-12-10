"""Synthetic complex NMR profiles delegated to the Core profile helpers."""

import spectrochempy as scp


def lorentzian(
    x,
    *,
    center,
    height=None,
    area=None,
    fwhm=None,
    gamma=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    """Construct an independent complex frequency-domain Lorentzian spectrum.

    Parameters
    ----------
    x : Coord or NDDataset
        Unit-bearing 1D frequency or chemical-shift grid (Hz-compatible or ppm).
        A dataset must have a single coordinate; its values are not used.
        Coordinates and masks are copied, in their original order.
    center : float or Quantity
        Continuous center. Bare values use the coordinate unit.
    height, area : float or Quantity, optional
        Exactly one signed intensity: absorption height at the center or
        continuous absorption area, before phase rotation. Area has signal
        times coordinate units; no sampling-step normalization is applied.
    fwhm, gamma : float or Quantity, optional
        Exactly one positive absorption FWHM or HWHM. Bare values use the
        coordinate unit. No ppm/Hz conversion or Larmor frequency is inferred.
    signal_unit : str or Unit, optional
        Explicit signal unit. If omitted, a height quantity supplies it, or
        an area quantity supplies it after division by the coordinate unit.
        A bare intensity requires an explicit unit, including dimensionless.
    dispersion_sign : {-1, +1}, optional, default=-1
        Imaginary dispersion sign above the center, independent of grid order.
        The default gives H / (1 + 1j * (x-center)/gamma). This convention is
        explicit; it is not inferred from a Fourier or acquisition setting.

    Returns
    -------
    NDDataset
        Synthetic complex spectrum, with frequency-domain metadata and
        structured history. Its synthetic phase reference is zero at sample
        index zero. Use its existing ``pk`` method for phase rotation.

    Notes
    -----
    Requires a Core build providing ``complex_lorentzian``. Older Core remains
    supported for existing plugin features. No FFT, baseline correction,
    acquisition parameters or quantitative calibration are applied.
    """
    helper = getattr(scp, "complex_lorentzian", None)
    if helper is None:
        raise ImportError(
            "nmr.lorentzian requires a SpectroChemPy Core build providing "
            "complex_lorentzian; install the matching development Core."
        )
    from spectrochempy.core.dataset.nddataset import _history_selection_value

    if isinstance(x, scp.NDDataset):
        if x.ndim != 1:
            raise ValueError("NMR profiles require a unit-bearing 1D grid")
        coord = x.coord(x.dims[0])
    elif isinstance(x, scp.Coord):
        coord = x
    else:
        raise TypeError("Supply a unit-bearing Coord or 1D NDDataset grid")
    if not isinstance(coord, scp.Coord) or coord.units is None:
        raise ValueError("NMR profiles require a single coordinate with declared units")
    if (
        coord.units != scp.ur.ppm
        and coord.units.dimensionality != scp.ur.Hz.dimensionality
    ):
        raise ValueError("NMR profile coordinates must have frequency units or ppm")
    if signal_unit is None:
        if height is not None and hasattr(height, "units"):
            signal_unit = height.units
        elif area is not None and hasattr(area, "units"):
            signal_unit = area.units / coord.units
        else:
            raise ValueError("Declare signal_unit for a bare height or area")
    result = helper(
        x,
        center=center,
        height=height,
        area=area,
        fwhm=fwhm,
        gamma=gamma,
        axis_unit=coord.units,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
    )
    result.meta.data_domain = "frequency"
    result.meta.isfreq = [True]
    result.meta.synthetic = True
    result.meta.phased = [True]
    result.meta.phc0 = [0 * scp.ur.degree]
    result.meta.phc1 = [0 * scp.ur.degree]
    result.meta.pivot = [0]
    result.meta.exptc = [0]
    result.meta.physical_pivots = [False]
    result._append_history_entry(
        operation="nmr.lorentzian",
        parameters={
            key: _history_selection_value(value)
            for key, value in {
                "center": center,
                "height": height,
                "area": area,
                "fwhm": fwhm,
                "gamma": gamma,
                "axis_unit": str(coord.units),
                "signal_unit": str(result.units),
                "dispersion_sign": dispersion_sign,
            }.items()
        },
        message="Constructed a synthetic complex Lorentzian frequency profile",
    )
    return result
