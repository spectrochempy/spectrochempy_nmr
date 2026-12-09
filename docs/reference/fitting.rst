PULSAR models for Python fitting
================================

``scp.nmr.CentralTransitionModel`` prepares a single quadrupolar site for
``scp.Optimize(model=..., params=...)``. It requires the new Core 1.5 fitting
API, available in the published ``1.5.0rc1`` candidate. Other plugin workflows
retain their existing Core requirements; importing the plugin does not load
this optional fitting interface. The script-based TopSpin adapter is unchanged.

A fit without a callback or script
----------------------------------

This self-contained check uses an analytic Gaussian observation: at Cq = 0
there is no quadrupolar interaction. It qualifies the fitting workflow and
the bin-intensity convention, not a physical quadrupolar model on experimental
data. The observation grid differs from the simulator grid.

.. code-block:: python

    import spectrochempy as scp

    axis = scp.Coord.linspace(-1000, 1500, 401, units="Hz")
    bin_hz = 80000 / (8192 - 1)
    observed = scp.gaussian(
        axis, center=725, area=1.2 * bin_hz, fwhm=115,
        axis_unit="Hz", signal_unit="count",
    )
    model = scp.nmr.CentralTransitionModel(
        spin=2.5, larmor_hz=104.3e6, spinning_hz=10000,
        spectral_width_hz=80000, points=8192, accuracy=2, sidebands=2,
        prefix="al_",
    )
    params = model.make_params(
        al_ampl=scp.Parameter(1, min=0.1, max=2),
        al_cq=scp.Parameter(0, vary=False),
        al_eta=scp.Parameter(0, vary=False),
        al_shift=scp.Parameter(680, min=400, max=1000),
        al_fwhm=scp.Parameter(140, min=50, max=250),
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", method="least_squares",
    ).fit(observed)
    print(fit.result.params["al_shift"].value)
    print(fit.result.params["al_fwhm"].value)
    print(fit.result.diagnostics["success"])
    _ = scp.plot_multiple(
        [observed, fit.result.fitted.squeeze()], labels=["Observed", "Fitted"],
    )
    _ = fit.result.residuals.squeeze().plot(title="Observed minus fitted")

The shift should be close to 725 Hz and FWHM to 115 Hz. Small differences
reflect finite simulation bins and linear interpolation. This numerical model
expects coordinate magnitudes in Hz; it does not infer a conversion from units.
For measured ppm spectra, first declare and apply the chemical-shift reference
to obtain frequency offsets. The Larmor frequency controls the physical
simulation and is independent of that reference conversion.

Intensity, domains and composition
-----------------------------------

``ampl`` multiplies simulator bin masses. It is signed, and is neither a
continuous spectral area nor a population. It depends on the fixed simulator
bin width; the explicit ``bin_hz`` above converts the analytic continuous area
to that convention. Requested MAS orders, excitation and receiver response
also affect the response. No peak or area renormalization is applied during
fitting. Keep the simulation window, bin count and requested orders fixed
when comparing amplitudes.

The numerical kernel uses nonnegative ``cq`` and ``fwhm``, eta in [0, 1], and
a signed frequency-offset ``shift``. Choose bounds explicitly so the solver
stays in these domains. A finite Gaussian width smooths the profile; the
underlying powder deposition and interpolation do not provide globally smooth
derivatives. Increase the powder accuracy, bin resolution and sideband coverage
independently before interpreting an experimental fit. A zero residual does
not establish unique Cq/eta estimates, physical validity or reliable uncertainty.

Two instances with distinct prefixes can be added, as can an explicit
background model. Configure each component through ``make_params``. Link a
second site's width with, for example,
``params["b_fwhm"].set(expr="a_fwhm")``; equal local names do not share
parameters automatically. A personal background can be another ``scp.Model``.
This is additive composition of 1D spectra, not a joint multispectrum fit.

An optional ``pulse`` mapping selects finite rectangular excitation. It has
the five numerical fields ``duration_s``, ``rf_hz``, ``phase_deg``,
``receiver_phase_deg`` and ``max_rf_step_s``. The model copies it at
construction and retains the expert adapter's cq/eta powder/RF cache.

Explicit units
---------------

Supplying ``signal_unit="count"`` selects the typed Core contract: the kernel
axis, cq, shift and FWHM use Hz, eta is dimensionless, and ampl uses count.
Core then converts compatible frequency axes, for example kHz, and rejects
incompatible axes. Supply an explicit unit and backend unit for every
``Parameter``; every free parameter additionally needs a positive physical
``diagnostic_reference``. Use ``bounds_mode="native"``. For example, an
amplitude declaration is
``scp.Parameter(1, min=0.1, max=2, unit="count", backend_unit="count",
diagnostic_reference=1 * scp.ur.count)``. See the
`Core Python model contract
<https://www.spectrochempy.fr/latest/userguide/analysis/python_models.html>`_
for linked units, logarithmic coordinates and local uncertainty qualifications.
Typed and numerical-only components cannot be mixed in one composition.

.. currentmodule:: spectrochempy_nmr

.. py:class:: CentralTransitionModel(*, spin, larmor_hz, spinning_hz, spectral_width_hz, points=8192, accuracy=16, sidebands=0, pulse=None, prefix="", signal_unit=None)

   A ``scp.Model`` subclass with fixed simulation settings and the five
   explicit scalar inputs described above. Spin must be half-integer and
   at least 3/2; powder accuracy is 1 through 64. Settings are checked by
   the simulator at evaluation. Static simulation uses ``spinning_hz=0``
   and ``sidebands=0``. No CSA, coupled spins or general pulse-sequence
   parameters are fitted through this first adapter.

   .. py:method:: make_params(**values)

      Return independent ``scp.Parameters``. Supply all five prefixed names
      with initial scalar magnitudes or explicit ``scp.Parameter`` objects;
      no physical initial values or bounds are guessed. Fitted values are
      available in ``fit.result.params``, separate from these declarations.
