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
    return _profile(
        "lorentzian",
        x,
        center=center,
        height=height,
        area=area,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
        fwhm=fwhm,
        gamma=gamma,
    )


def gaussian(
    x,
    *,
    center,
    fwhm=None,
    sigma=None,
    height=None,
    area=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    """Construct an independent complex Gaussian frequency-domain spectrum.

    Parameters
    ----------
    x : Coord or NDDataset
        Unit-bearing 1D frequency or chemical-shift grid (Hz-compatible or ppm).
        A dataset must have a single coordinate; its values are not used.
        Coordinates and masks are copied in their original order.
    center : float or Quantity
        Explicit continuous center. Bare values use the coordinate unit.
    fwhm, sigma : float or Quantity, optional
        Exactly one positive absorption FWHM or Gaussian standard deviation.
    height, area : float or Quantity, optional
        Exactly one signed intensity: absorption at center or its continuous
        real-line integral before phase rotation. No sample-step normalization.
    signal_unit : str or Unit, optional
        Required for bare intensity, including dimensionless. Otherwise use
        height units or area units divided by coordinate units.
    dispersion_sign : {-1, +1}, optional, default=-1
        Dispersion sign above the center, independent of coordinate order.
        No Fourier convention, acquisition metadata or ppm/Hz conversion is
        inferred.

    Returns
    -------
    NDDataset
        Synthetic complex frequency-domain spectrum with structured history
        and a zero phase reference. Use ``pk`` separately for phase rotation.
        The source is unchanged.

    Notes
    -----
    Requires a Core build providing ``complex_gaussian``. Existing features
    retain their older Core compatibility. Both channels are delegated to
    Core. Area describes only the real absorption, not the absolute integral
    of the complex response. No baseline correction or calibration is applied.
    """
    return _profile(
        "gaussian",
        x,
        center=center,
        height=height,
        area=area,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
        fwhm=fwhm,
        sigma=sigma,
    )


def voigt(
    x,
    *,
    center,
    sigma,
    gamma,
    height=None,
    area=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    """Construct an independent complex Voigt frequency-domain spectrum.

    Parameters
    ----------
    x : Coord or NDDataset
        Unit-bearing 1D frequency or chemical-shift grid (Hz-compatible or ppm).
        A dataset must have a single coordinate; its values are not used.
        Coordinates and masks are copied in their original order.
    center : float or Quantity
        Explicit continuous center. Bare values use the coordinate unit.
    sigma, gamma : float or Quantity
        Nonnegative Gaussian standard deviation and Lorentzian HWHM, not
        both zero. No total Voigt FWHM is inferred.
    height, area : float or Quantity, optional
        Exactly one signed intensity: absorption at center or its continuous
        real-line integral before phase rotation. No sample-step normalization.
    signal_unit : str or Unit, optional
        Required for bare intensity, including dimensionless. Otherwise use
        height units or area units divided by coordinate units.
    dispersion_sign : {-1, +1}, optional, default=-1
        Dispersion sign above the center, independent of coordinate order.
        No Fourier convention, acquisition metadata or ppm/Hz conversion is
        inferred.

    Returns
    -------
    NDDataset
        Synthetic complex frequency-domain spectrum with structured history
        and a zero phase reference. Use ``pk`` separately for phase rotation.
        The source is unchanged.

    Notes
    -----
    Requires a Core build providing ``complex_voigt``. Existing features
    retain their older Core compatibility. Both channels are delegated to
    Core. Area describes only the real absorption, not the absolute integral
    of the complex response. No baseline correction or calibration is applied.
    """
    return _profile(
        "voigt",
        x,
        center=center,
        height=height,
        area=area,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
        sigma=sigma,
        gamma=gamma,
    )


def pseudovoigt(
    x,
    *,
    center,
    fwhm,
    gaussian_fraction,
    height=None,
    area=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    """Construct an independent complex pseudo-Voigt frequency-domain spectrum.

    Parameters
    ----------
    x : Coord or NDDataset
        Unit-bearing 1D frequency or chemical-shift grid (Hz-compatible or ppm).
        A dataset must have a single coordinate; its values are not used.
        Coordinates and masks are copied in their original order.
    center : float or Quantity
        Explicit continuous center. Bare values use the coordinate unit.
    fwhm : float or Quantity
        Positive common absorption FWHM.
    gaussian_fraction : float or dimensionless Quantity
        Gaussian area fraction in [0, 1], including when using height.
        This is a linear mixture, not a Voigt convolution.
    height, area : float or Quantity, optional
        Exactly one signed intensity: absorption at center or its continuous
        real-line integral before phase rotation. No sample-step normalization.
    signal_unit : str or Unit, optional
        Required for bare intensity, including dimensionless. Otherwise use
        height units or area units divided by coordinate units.
    dispersion_sign : {-1, +1}, optional, default=-1
        Dispersion sign above the center, independent of coordinate order.
        No Fourier convention, acquisition metadata or ppm/Hz conversion is
        inferred.

    Returns
    -------
    NDDataset
        Synthetic complex frequency-domain spectrum with structured history
        and a zero phase reference. Use ``pk`` separately for phase rotation.
        The source is unchanged.

    Notes
    -----
    Requires a Core build providing ``complex_pseudovoigt``. Existing features
    retain their older Core compatibility. Both channels are delegated to
    Core. Area describes only the real absorption, not the absolute integral
    of the complex response. No baseline correction or calibration is applied.
    """
    return _profile(
        "pseudovoigt",
        x,
        center=center,
        height=height,
        area=area,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
        fwhm=fwhm,
        gaussian_fraction=gaussian_fraction,
    )


def _profile(
    family, x, *, center, height, area, signal_unit, dispersion_sign, **widths
):
    helper = getattr(scp, "complex_" + family, None)
    if helper is None:
        raise ImportError(
            f"nmr.{family} requires a SpectroChemPy Core build providing "
            f"complex_{family}; install the matching development Core."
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
        **widths,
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
        operation=f"nmr.{family}",
        parameters={
            key: _history_selection_value(value)
            for key, value in {
                "center": center,
                "height": height,
                "area": area,
                **widths,
                "axis_unit": str(coord.units),
                "signal_unit": str(result.units),
                "dispersion_sign": dispersion_sign,
            }.items()
        },
        message=f"Constructed a synthetic complex {family.capitalize()} frequency profile",
    )
    return result
