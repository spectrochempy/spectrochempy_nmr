"""PULSAR declarations for the Core 1.5 Python fitting API."""

from copy import deepcopy

import numpy as np

try:
    from spectrochempy import Model
except ImportError as exc:
    raise ImportError(
        "CentralTransitionModel requires the SpectroChemPy 1.5 fitting API "
        "(or a development Core providing Model and Parameters)."
    ) from exc

from .pulsar_fit import central_model


class CentralTransitionModel(Model):
    """An isolated quadrupolar central transition on a frequency-offset axis.

    Requires the Core 1.5 Python fitting API. Simulation settings are fixed;
    supply all five initial parameters through ``make_params``: ``ampl``,
    ``cq``, ``eta``, ``shift`` and ``fwhm``, optionally prefixed. Frequencies
    and Gaussian FWHM use Hz, and eta is dimensionless in [0, 1]. Choose
    explicit bounds for free physical parameters. Cq and FWHM are nonnegative;
    zero broadening is allowed, but a resolved width is preferable for fitting.

    ``ampl`` is a signed multiplier of simulator bin masses, not a continuous
    integral or a population. Changing the simulator resolution changes this
    intensity convention. There is no automatic baseline, phase correction or
    normalization. The simulation labels bin edges; evaluation uses bin centres,
    then translates by ``shift`` and linearly interpolates, with zero outside
    the simulation window. Leave room for broadening and translated sidebands.

    Parameters
    ----------
    spin : float
        Half-integer spin >= 3/2.
    larmor_hz : float
        Positive physical Larmor frequency in Hz, independent of referencing.
    spinning_hz : float
        Nonnegative MAS rate in Hz; zero selects a static spectrum.
    spectral_width_hz : float
        Positive simulation window in Hz, centred on zero.
    points : int, optional
        Number of simulation bins, at least two.
    accuracy : int, optional
        Powder accuracy from 1 to 64.
    sidebands : int, optional
        Orders on each side of the central band; zero for static spectra.
    pulse : mapping or None, optional
        None selects ideal excitation. A finite rectangular pulse uses
        ``duration_s``, ``rf_hz``, ``phase_deg``, ``receiver_phase_deg`` and
        ``max_rf_step_s`` as in the saved-spectrum adapter.
    prefix : str, optional
        Unique component prefix for additive composition and explicit links.
    signal_unit : str or Unit or None, optional
        Explicit observation unit. Selects typed fitting with an axis in Hz,
        ``ampl`` in signal units, and the other kernel units above. Configure
        backend units and physical diagnostic references on Parameters as
        required by Core. Compatible frequency axes are converted by Core;
        ppm requires a separate explicit reference conversion. If omitted,
        coordinates and parameters are numerical magnitudes in Hz, without
        unit conversion or checking.

    Notes
    -----
    Fixed simulation settings and pulse inputs are copied at construction.
    Powder/RF simulation is cached while cq and eta are unchanged. Physical
    settings are validated by the simulator when evaluated. This model does
    not establish parameter identifiability or experimental validity; check
    resolution, powder accuracy, sideband coverage and residuals separately.
    """

    def __init__(
        self,
        *,
        spin,
        larmor_hz,
        spinning_hz,
        spectral_width_hz,
        points=8192,
        accuracy=16,
        sidebands=0,
        pulse=None,
        prefix="",
        signal_unit=None,
    ):
        settings = deepcopy(
            dict(
                spin=spin,
                larmor_hz=larmor_hz,
                spinning_hz=spinning_hz,
                spectral_width_hz=spectral_width_hz,
                points=points,
                accuracy=accuracy,
                sidebands=sidebands,
                pulse=pulse,
            )
        )
        kernel = central_model(settings)

        def profile(x, ampl, cq, eta, shift, fwhm):
            if not np.isfinite([ampl, cq, eta, shift, fwhm]).all():
                raise ValueError("Central-transition parameters must be finite.")
            if cq < 0 or fwhm < 0 or not 0 <= eta <= 1:
                raise ValueError("Require cq >= 0, fwhm >= 0 and eta in [0, 1].")
            return kernel(x, ampl, cq, eta, shift, fwhm)

        input_units = None
        if signal_unit is not None:
            input_units = {
                "x": "Hz",
                "ampl": signal_unit,
                "cq": "Hz",
                "eta": "dimensionless",
                "shift": "Hz",
                "fwhm": "Hz",
            }
        super().__init__(
            profile, prefix=prefix, input_units=input_units, output_unit=signal_unit
        )
