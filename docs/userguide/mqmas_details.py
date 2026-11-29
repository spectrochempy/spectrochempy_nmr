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

# %% [markdown]
# # MQMAS: method fiche

# %% [raw] raw_mimetype="text/restructuredtext"
# Scope
# -----
#
# Run the executable :doc:`mqmas` recipe first. This fiche records the choices
# that change its result; TopSpin comparisons, unwrapped FFT details and
# measured reference figures are evidence-only.

# Data and method
# ---------------
#
# The public example is the Bruker States acquisition of ²⁷Al PST-5/51. Keep
# its complete experiment folder. Retain 2048 acquired complex F2 samples and
# zero-fill to 4096 for XF2; the acquired samples, not the zero fill, set the
# direct-dimension resolution.
#
# MQMAS correlates a 3Q coherence evolving in F1 with the central transition
# detected in F2. Their second-order broadening shifts are proportional, so a
# shear removes the anisotropic part from F1. The F1 position still contains
# both isotropic chemical shift and isotropic second-order quadrupolar shift.
# The observed F2 nucleus (²⁷Al, spin 5/2) determines the shear coefficients
# and the isotropic F1 reference. An unused indirect-isotope default stays as
# metadata; the recorded F1 time increment still sets the frequency spacing.
# See :cite:t:`frydman1995mqmas` for the original MQMAS experiment and
# :cite:t:`fernandez2011quadrupolar` for experimental strategies.

# %% [raw] raw_mimetype="text/restructuredtext"
# Public processing
# -----------------
#
# Transform F2, correct one common F2 phase, apply the shear and F1 transform,
# then display RR. The values below are those of the short recipe.

# %%
import spectrochempy as scp

path = scp.preferences.datadir / "nmrdata/bruker/tests/nmr/MQMAS_27AL_PST5/51/ser"
raw = scp.nmr.read(path)
xf2 = scp.nmr.Experiment(raw).xf2(size=4096, direct_points=2048)
phased = scp.nmr.Experiment(xf2).apk2d(order=0)
spectrum = scp.nmr.Experiment(phased).xfshear(
    size=512, experiment="3QMAS", f1_shift=-20.0
)
_ = scp.nmr.Experiment(spectrum).RR[52.0:25.0, 65.0:20.0].plot(method="contour")

# %% [raw] raw_mimetype="text/restructuredtext"
# Choices that change the map
# ---------------------------
#
# * ``apk2d(order=0)`` applies a phase estimated from one F2 row to every F1
#   increment and both States branches. It corrects F2 only. Inspect the row
#   with ``rsr(1)`` when checking line shape or peak heights.
# * Phase angles are in degrees; the pivot is an F2 sample index. The sign
#   convention follows ``scp.pk()``. To reproduce TopSpin values at pivot zero,
#   reverse the signs of PHC0 and PHC1.
# * For this 3Q ²⁷Al experiment the shear slope is 19/12 and the isotropic F1
#   scale divisor is 17/12. ``xfshear`` applies the ramp during the F1
#   transform and calibrates F1 in isotropic ppm.
# * ``f1_shift=-20.0`` moves the signal into the displayed F1 window. It does
#   not create an absolute chemical-shift calibration. The F1 DFT is periodic;
#   an unsheared preview chooses the period that contains both sites.
#
# ``xfshear`` returns four planes: RR and IR in ``S_R``, RI and II in ``S_I``.
# The short recipe plots RR; other views must be selected explicitly.

# %% [raw] raw_mimetype="text/restructuredtext"
# Optional windows and baseline
# -----------------------------
#
# Keep the same phase and shear when comparing these choices:
#
# * ``xf2(..., echo_window=(19 / 12, 0.0008))`` applies a Gaussian along F2;
#   its center follows the expected echo at each increment, including the
#   digital group delay. The slope and sigma are in seconds.
# * ``xf2(..., mqecho=(19 / 12, 40))`` averages exponential echo and antiecho
#   windows on the group-delay-corrected time grid. Both States branches get
#   the same weights. When a mirrored center lies outside that grid, only its
#   tail overlaps the acquired samples.
# * ``abs2(order=1, limits=(20.0, 65.0), ranges=[(21.0, 24.0), (61.0, 64.0)])``
#   fits a linear baseline along F2 in signal-free regions after the shear.
#
# The unwindowed map is the public reference. Gaussian, symmetric-exponential
# and baseline-corrected variants are processing choices, not new acquisitions.
# Their historical peak-width comparisons stay in the evidence file.

# %% [raw] raw_mimetype="text/restructuredtext"
# Related pages
# -------------
#
# Recipes: :doc:`mqmas`, :doc:`stmas` and :doc:`multiplex_spam`.
#
# The original comparison code, tables and figures are not part of the user
# workflow and are kept out of the published guide.
