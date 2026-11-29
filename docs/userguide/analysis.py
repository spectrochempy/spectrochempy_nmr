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
# Analyzing NMR spectra
# =====================
#
# Use the core analysis tools on the ``NDDataset`` returned by a reader or
# by :doc:`processing_1d` and :doc:`processing_2d`. Begin with a phased spectrum.
# Use its real component for peak finding and integration. On a spectrum
# with several quadrature components, select the physical component you
# want to analyze, typically RR for an absorptive 2D spectrum.
#
# Find peaks and integrate a 1D region
# ------------------------------------
#
# Continue from the :doc:`../getting_started/quickstart` spectrum. Choose a
# :doc:`baseline correction <baseline>` appropriate to the signal. Here, SNIP estimates the
# baseline before peak picking and integration. The intensity threshold and
# integration limits are specific to this example.

# %%
import spectrochempy as scp

fid = scp.nmr.read(
    "nmrdata/bruker/tests/nmr/topspin_1d/1/fid", remove_digital_filter=True
)
spectrum = scp.nmr.Experiment(fid).process(
    apodization="em",
    lb=2.0,
    size=32768,
    phase="manual",
    phc0=52.43836,
    phc1=-16.8366,
)

corrected = spectrum.real.snip()
peaks, properties = corrected.find_peaks(height=50000.0, use_coord=False)
region = corrected[-0.1:1.5]
area = region.trapezoid()

# %% [raw] raw_mimetype="text/restructuredtext"
# The slice uses chemical shifts in ppm. ``use_coord=False`` makes peak width
# and spacing options work in samples. The integral uses the region's
# calibrated axis. You can also use ``region.simpson()`` for Simpson's rule,
# as in the relaxation example below. Choose integration limits that contain the full peak
# and avoid nearby signals when comparing peak areas.
#
# For peak assignment on a plot and fitting overlapped 1D peaks with
# ``scp.Optimize``, see :doc:`/examples/gallery/analysis/plot_processing_nmr`.
#
# Find cross-peaks and integrate a 2D region
# ------------------------------------------
#
# Use the real COSY plane from the NMRPipe exchange example described in
# :doc:`qualification`. Supply both
# frequency dimensions explicitly to peak finding. This example integrates
# a rectangular region in Hz using the core's trapezoid rule along each axis.

# %%
plane = scp.nmr.read(
    scp.preferences.datadir / "nmrdata/nmrpipe/nmrpipe_2d_cosy_example.ft2",
    protocol="interop",
)
result = plane.find_peaks(dims=("y", "x"), as_result=True)
region = plane[2250.0:2450.0, 880.0:1010.0]
area = region.trapezoid(dim="x").trapezoid(dim="y")
_ = region.plot(method="contour")

# %% [raw] raw_mimetype="text/restructuredtext"
# Adjust the bounds to the cross-peak of interest. See the executable
# :doc:`COSY analysis example </examples/gallery/analysis/plot_analyze_cosy_2d>`
# for the contour plots and peak table. For negative peaks, apply
# peak finding to the negated map. Select the same quadrature component and
# sign convention when comparing spectra. Core versions that expose
# ``integrate_region()`` also support physical bounds and an optional
# uncertainty estimate from a noise region.
#
# For segmentation, peak simulation, and multidimensional fitting,
# see the :external+core:doc:`core analysis guide <userguide/analysis/index>`.
# Analyze acquisition series
# ---------------------------
#
# Keep the experimental variable as a series coordinate and process only
# the spectral axis. The guides below explain how to keep a common phase
# and intensity scale, integrate fixed regions and assess a fitted model.
# Each guide links to a short executable gallery recipe.
#
# .. toctree::
#    :maxdepth: 1
#
#    cp_buildup
#    relaxation_t1
