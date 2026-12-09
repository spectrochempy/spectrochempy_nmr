# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [raw] raw_mimetype="text/restructuredtext"
# Recovery fitting and global decomposition
# =========================================
#
# A saturation-recovery series measures signal as a function of recovery delay.
# Read the delay list as a physical coordinate, process only the direct FID
# axis, integrate a fixed resonance window and fit a recovery model. The delay
# axis remains in time units throughout: it is not an F1 Fourier dimension.
#
# This worked example demonstrates reading, processing, integration and
# exponential fitting with SpectroChemPy. It uses the real series in
# ``nmrdata/bruker/tests/nmr/relax/100``, distributed as LCS data through
# ``spectrochempy_data`` under CC BY 4.0. The fitted ``tau`` describes the
# recovery of the selected signal; no chemical-site assignment is needed.
# The :doc:`gallery example </examples/gallery/analysis/plot_processing_nmr_relax>`
# shows the separate global four-component decomposition.
# For the short measurement-to-fit workflow, start with :doc:`relaxation_t1`.
# The native 1D fit below requires Core 1.5.0rc1 or later; see
# :doc:`/getting_started/installation`.
#
# Read the FIDs and recovery delays
# ---------------------------------
#
# This acquisition stores the series in one ``ser`` file and its recovery
# delays in ``vdlist``. Pass the list name explicitly. The reader supplies the
# list values as the secondary coordinate, paired with the stored rows. Do not
# replace nonuniform delays by row indices or an evenly spaced axis.

# %%
import spectrochempy as scp

path = scp.preferences.datadir / "nmrdata/bruker/tests/nmr/relax/100/ser"
raw = scp.nmr.read(path, use_list="vdlist", remove_digital_filter=True)
print(raw.y)

# %% [raw] raw_mimetype="text/restructuredtext"
# Check the delay values and their units before fitting another acquisition.
# Each row must correspond to one list entry. These data use seconds, so the
# fitted recovery constant below is in seconds. Confirm from the acquisition that the list
# represents recovery delays, rather than another pulse-sequence parameter.
# Keep acquisition conditions and intensity scaling comparable across rows.
#
# Window, transform and phase the direct axis
# -------------------------------------------
#
# Use the same 15 Hz exponential window and phase for every row. In this
# example the reader already corrects the digital-filter delay in the time
# domain. Do not apply a second correction later. The following explicit
# operations transform ``x`` only and leave the delay coordinate unchanged.
#
# Estimate one zero-order phase from the longest-delay row, which has a
# strong signal in this acquisition. Use the −140 to −80 ppm band for the
# estimate, then apply that same phase to the complete spectral window at
# every delay. Inspect the full spectra before selecting the integration
# window. Phasing each weak row independently can bias the recovery curve.

# %%
weighted = raw.em(lb=15 * scp.ur.Hz, dim="x")
f2 = weighted.fft(dim="x")
phase = scp.nmr.apk(f2[-1].squeeze()[-140.0:-80.0], order=0, apply=False)
if not phase.estimate.success:
    raise RuntimeError(phase.estimate.message)
print(phase.estimate)
spectrum = f2.pk(phc0=phase.estimate.p0 * scp.ur.deg, phc1=0 * scp.ur.deg)
_ = spectrum.real.plot(
    method="lines",
    palette="viridis",
    colorbar=True,
    title="Saturation recovery — complete spectral window",
)

# %% [raw] raw_mimetype="text/restructuredtext"
# The full window is approximately +458 to −526 ppm. These spectra share one
# intensity scale; no row is normalized to its own maximum. The phase estimate
# for these data is about 104°. A predominantly dispersive line is
# unsuitable for integrating its real component; inspect the phase before
# selecting a signal for the recovery fit.
#
# Zoom into the resonance
# -----------------------
#
# Select −120 to −85 ppm around the silicon signal near −103 ppm, leaving
# room on the left of the line. Plot this region and retain the same data for
# integration below, without further phasing, baseline correction or
# normalization.

# %%
resonance = spectrum[:, -120.0:-85.0].real
_ = resonance.plot(
    method="lines",
    palette="viridis",
    colorbar=True,
    xlim=(-85.0, -120.0),
    title="Same phased spectra — expanded view",
)

# %% [raw] raw_mimetype="text/restructuredtext"
# Inspect both views for absorption, tails and baseline before integration.
# A successful phase estimator is a diagnostic, not proof of an ideal phase
# across the whole window. The imaginary component can also help diagnose
# residual phase errors. The recovery signal below uses the real component;
# magnitude would change the treatment of signed noise and weak signals.
#
# Integrate a consistent resonance window
# ---------------------------------------
#
# Integrate the same −120 to −85 ppm window displayed above for every delay.
# Simpson integration acts on the spectral dimension and returns one area
# per recovery delay.

# %%
signal = resonance.simpson(dim="x")
_ = signal.plot_scatter(marker="o", title="Integrated recovery signal")
print(signal)

# %% [raw] raw_mimetype="text/restructuredtext"
# Check that the window contains the whole resonance without unrelated
# signals. The code retains the measured baseline. If correction is needed,
# use a consistent method and signal-free regions across the series; inspect
# how the integrated areas change. See :doc:`baseline`. A varying baseline
# can masquerade as a change in recovery, and a fixed baseline offset can
# bias a model that assumes zero signal at zero delay.
#
# Fit a saturation-recovery model
# --------------------------------
#
# Describe the measured recovery with one apparent exponential time:
#
# .. math::
#
#    I(t)=I_0\left(1-\exp(-t/\tau)\right).
#
# The model fixes ``I(0)=0`` and approaches ``I0`` at long delay. It has two
# positive fitted parameters: the limiting signal and ``tau``. In an ideal
# saturation-recovery measurement without additional polarization mechanisms,
# this time can represent T1 of the saturated reservoir. Here, retain its
# meaning as an apparent recovery constant for this demonstration. This
# silicon series uses CP readout, so the constant is not automatically an
# intrinsic silicon T1. An inversion-recovery experiment needs its own
# initial condition and model. If saturation is incomplete or several
# components contribute, this two-parameter curve may be inadequate.
#
# Use the native named law, with no user function or parameter script.
# The time values and bounds are quantities converted to the delay coordinate
# unit. The amplitude values use the measured area unit. These are example
# settings to inspect for each acquisition.


# %%
fitter = scp.Optimize(
    model="saturation_recovery",
    parameters={
        "amplitude": {"value": 4000, "bounds": (1, None)},
        "tau": {"value": 2 * scp.ur.s, "bounds": (0.1 * scp.ur.s, None)},
    },
).fit(signal)
result = fitter.result
print("Converged:", result.diagnostics["success"])
print("Apparent recovery time:", result.fitted_parameters["tau"])
prediction = result.fitted
ax = signal.plot_scatter(marker="o", label="Measured area", ylabel="Integrated area")
_ = prediction.plot(ax=ax, clear=False, label="Saturation-recovery fit")
_ = ax.legend()
_ = result.residuals.plot(marker="o", title="Recovery fit residuals")

# %% [raw] raw_mimetype="text/restructuredtext"
# Read ``tau`` with its unit from ``result.fitted_parameters`` (about 2.27 s here).
# The estimate depends on the phase and integration settings above. The fitted
# line connects predictions at the measured delays. Residuals are measured
# minus fitted areas at those same, potentially nonuniform delays.
#
# Assess the fit before interpreting the recovery time
# -----------------------------------------------------
#
# Inspect early and late delays separately. A systematic residual can indicate
# an inappropriate initial condition, baseline error or a recovery that is not
# single exponential. Compare the longest delays with the fitted plateau.
# Without a well-sampled plateau, ``I0`` and ``tau`` can compensate for each other.
# A close visual fit alone does not establish parameter precision.
#
# Try another starting value or change the integration window, then compare
# the fitted curve and residuals. This is a practical way to explore the
# fitting tools on the same signal.
#
# To analyze another resolved band, repeat the integration and fit with that
# band's fixed ppm limits. Do not reuse a result merely because the delay axis
# is shared. Preserve the delay coordinate and its units, phase settings,
# integration limits, model, parameter bounds and residuals with the result.
# See :doc:`cp_buildup` for a series whose independent variable is CP contact
# time rather than recovery delay.


# %% [raw] raw_mimetype="text/restructuredtext"
# Global four-component decomposition
# -----------------------------------
#
# The separate :doc:`gallery example
# </examples/gallery/analysis/plot_processing_nmr_relax>` fits four Voigt
# profiles whose amplitudes follow saturation-recovery laws. All rows
# contribute to one fit; the profile shapes remain constant while their
# amplitudes vary with the physical delay coordinate. One mixing ratio is
# shared across the four profiles.
#
# This is an advanced decomposition, not evidence that each fitted component
# is a distinct chemical site or has an independently identified recovery
# time. The four-band model, phase, bounds, shared ratio and fixed spectral
# shapes are assumptions. Inspect residuals and parameter correlations before
# quantitative interpretation. The Core `global fitting guide
# <https://github.com/spectrochempy/spectrochempy/blob/e888642ab44f2aed82b0ba5ee1247cbc352d6a50/docs/sources/userguide/analysis/global_fitting.py>`_
# explains shared parameters and multi-parameter evolution laws.
