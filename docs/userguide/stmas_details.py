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
# # STMAS: method fiche

# %% [raw] raw_mimetype="text/restructuredtext"
# Scope
# -----
#
# Run the executable :doc:`stmas` recipe first. This fiche records the
# acquisition and processing choices that change its result. The archived
# three-panel comparison and its replay code are evidence-only.

# Data and acquisition
# --------------------
#
# The public example is the double-quantum-filtered spin-3/2 ⁸⁷Rb acquisition
# RbNO₃/15. Use its complete experiment folder. The double-quantum filter
# selects the satellite transfer pathway; States phase cycling records two
# adjacent FIDs per indirect increment. The satellite-pathway method is
# described by :cite:p:`fernandez2011quadrupolar`.
#
# ``use_tdeff=True`` keeps the 55 complete States pairs declared by the
# processing status file. One acquired FID has no partner and the remaining
# stored slots are padding. ``indirect_dwell="IN[0]"`` calibrates F1 with the
# recorded increment used by this acquisition; without that override and with
# ``use_tdeff=True``, the reader uses the indirect spectral width instead.
#
# The observed F2 nucleus determines the spin, shear coefficients and sheared
# F1 reference. An unused indirect-isotope default (for example ¹H in this
# header) does not constrain the STMAS geometry; the acquired F1 increment
# still sets the frequency spacing.

# %% [raw] raw_mimetype="text/restructuredtext"
# Public processing
# -----------------
#
# Transform F2, correct one common F2 phase, shear and transform F1, then show
# a complex-derived magnitude view. The values below are those of the short
# recipe.

# %%
import spectrochempy as scp

path = scp.preferences.datadir / "nmrdata/bruker/tests/nmr/RbNO3/15/ser"
raw = scp.nmr.read(path, use_tdeff=True, indirect_dwell="IN[0]")
xf2 = scp.nmr.Experiment(raw).xf2(size=1024)
phased = scp.nmr.Experiment(xf2).apk2d(order=0)
spectrum = scp.nmr.Experiment(phased).xfshear(
    size=512, experiment="STMAS", f1_shift=-0.1
)
view = scp.nmr.Experiment(spectrum)
_ = abs(view.RR + 1j * view.RI)[:, -10.0:-60.0].plot(method="contour")

# %% [raw] raw_mimetype="text/restructuredtext"
# Choices that change the map
# ---------------------------
#
# * ``xf2`` corrects the direct digital-filter delay before the FFT. States-
#   TPPI alternating F1 signs are decoded there; States inputs already have
#   that arrangement. Echo/antiecho inputs use the Rance–Kay conversion to the
#   same arrangement before the shared reconstruction.
# * ``apk2d(order=0)`` corrects one F2 phase for all increments; it does not
#   estimate an F1 phase. Check ``rsr(1)`` before interpreting peak heights.
# * ``experiment="STMAS"`` selects the inner-satellite coefficients derived
#   from the observed ⁸⁷Rb spin: shear ratio −8/9 and isotropic scale divisor
#   17/9. The ratio alone does not calibrate F1; the scale does.
# * ``f1_shift=-0.1`` is in isotropic ppm and chooses the F1 window. The
#   compatibility shortcut ``stmas_shear(f1_shift=0.1)`` uses the opposite
#   historical sign convention for the same public ``xfshear`` result.
#
# ``xfshear`` extends the real F2 spectrum for the Hilbert reconstruction,
# weights the first F1 point by half, applies the same RR central-point
# correction as MQMAS, and returns RR, RI, IR and II. The recipe displays
# ``abs(RR + 1j * RI)`` for visualization; use a named real plane for
# quantitative work.

# %% [raw] raw_mimetype="text/restructuredtext"
# Limits and related pages
# ------------------------
#
# F2 is the detected central transition; F1 is isotropic after the shear and
# still includes the isotropic second-order quadrupolar shift. The F1 DFT is
# periodic, so window bounds are display choices. Zero filling does not create
# acquired resolution. States, States-TPPI and echo/antiecho inputs share this
# route on synthetic data; qualification on a real echo/antiecho acquisition
# remains open.
#
# RbNO₃/15 and the multiplex RbNO₃/206 example share sample and field, which
# supports a visual comparison only. The archived figure had separate panel
# scales and mixed real/magnitude contours; it did not measure relative
# sensitivity and is not repeated here.
#
# Recipes: :doc:`stmas`, :doc:`mqmas` and :doc:`multiplex_spam`.
#
# The original comparison, plotting code and numeric results are not part of
# the user workflow and are kept out of the published guide.
