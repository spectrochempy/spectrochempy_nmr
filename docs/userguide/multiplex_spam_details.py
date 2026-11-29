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
# # Multiplex SPAM: method fiche

# %% [raw] raw_mimetype="text/restructuredtext"
# Scope
# -----
#
# Run the executable :doc:`multiplex_spam` recipe first. This fiche records only
# the acquisition and processing choices that change its result; replay code,
# measured widths and historical figures are evidence-only.
#
# Data and coherence
# ------------------
#
# The public example is the spin-3/2 ⁸⁷Rb acquisition RbNO₃/206. Use its
# complete experiment folder so the paired scans and their parameter files are
# read together. It is the same sample and field as the :doc:`stmas` example,
# which makes a visual side-by-side meaningful; it is not a calibrated
# chemical-shift transfer between the two methods.
#
# A multiplex acquisition stores each phase-cycle scan as a separate FID.
# ``scp.nmr.read(..., phase_cycle="paired")`` declares that layout. The phase
# cycle, not a pulse-program name, sets the available orders: seven excitation
# phases permit 3Q, eleven permit 3Q or 5Q. Select the order explicitly with
# ``select_coherence()``. Do not FFT the paired scans before selection. The
# pulse program and method are described by :cite:t:`malicki2005multiplex`.
#
# An interrupted final cycle is ignored only with ``allow_partial=True``; the
# acquisition descriptor records how many traces were skipped. Complete extra
# cycles or noncontiguous tails are rejected.

# %% [raw] raw_mimetype="text/restructuredtext"
# Public processing
# -----------------
#
# Read the selected States pair, transform F2, correct one common F2 phase,
# shear and transform F1, then display the real-real plane. The values below
# are those of the short recipe.

# %%
import spectrochempy as scp

path = scp.preferences.datadir / "nmrdata/bruker/tests/nmr/RbNO3/206/ser"
raw = scp.nmr.read(path, phase_cycle="paired")
states = scp.nmr.Experiment(raw).select_coherence(3)
xf2 = scp.nmr.Experiment(states).xf2(size=4096)
phased = scp.nmr.Experiment(xf2).apk2d(order=0)
spectrum = scp.nmr.Experiment(phased).xfshear(size=512, f1_shift=7.0)
_ = scp.nmr.Experiment(spectrum).RR[:, -10.0:-60.0].plot(method="contour")

# %% [raw] raw_mimetype="text/restructuredtext"
# Choices that change the map
# ---------------------------
#
# * ``apk2d(order=0)`` estimates a phase from one F2 row and applies it to all
#   increments and both States branches; it does not estimate an F1 phase.
#   Check the first row with ``rsr(1)`` before measuring peak heights.
# * ``xf2(size=4096)`` zero-fills for a finer sampled F2 grid. It does not add
#   experimental resolution; the acquired point count and dwell set that limit.
# * ``xfshear`` derives the 3Q shear and isotropic F1 scale from the observed
#   ⁸⁷Rb spin. For this 3Q pathway the shear coefficient is −7/9 and the F1
#   scale divisor is 34/9.
# * ``f1_shift=7.0`` selects the displayed F1 alias window so both resonance
#   groups remain together. It is a window choice, not an absolute chemical-
#   shift calibration, and it does not force MQMAS and STMAS peaks to coincide.
#
# F2 is the detected ⁸⁷Rb central transition. F1 is the isotropic dimension
# after the shear: it retains isotropic chemical shift and isotropic
# second-order quadrupolar shift. The recorded indirect time increment still
# sets the F1 spacing, and an unused indirect-isotope default does not choose
# the coherence or the shear geometry.
#
# No window is applied in the short recipe. Optional F2 apodization uses
# ``xf2(..., echo_window=(slope, sigma))`` for a Gaussian centered on the
# expected echo, or ``xf2(..., mqecho=(slope, lb_hz))`` to average symmetric
# echo and antiecho exponentials on the group-delay-corrected grid. Both States
# branches receive the same weights; historical slopes, line broadenings and
# their measured effects are evidence-only.

# %% [raw] raw_mimetype="text/restructuredtext"
# Related pages
# -------------
#
# Recipes: :doc:`multiplex_spam`, :doc:`mqmas` and :doc:`stmas`.
#
# The earlier comparison replay, numeric results and storage details are not
# part of the user workflow and are kept out of the published guide.
