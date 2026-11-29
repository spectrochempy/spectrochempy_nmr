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
# Open your NMR data
# ==================
#
# If your spectrum is already processed in the spectrometer software, open
# it and plot it directly. If you have a recorded signal (a FID), read it
# first, then follow :doc:`processing_1d` or :doc:`processing_2d`.
#
# Choose the right input
# ----------------------
#
# .. list-table::
#    :header-rows: 1
#    :widths: 16 22 30 12 20
#
#    * - Format
#      - Choose
#      - Command
#      - Data
#      - Next action
#    * - Bruker ``fid``
#      - ``sample/1/fid``
#      - ``scp.nmr.read(".../1/fid")``
#      - Raw
#      - :doc:`processing_1d`
#    * - Bruker ``ser``
#      - ``sample/1/ser``
#      - ``scp.nmr.read_topspin(".../1/ser")``
#      - Raw (2D)
#      - :doc:`processing_2d`; :ref:`reading-bruker-f1-mode` if F1 is unknown
#    * - Bruker ``pdata``
#      - ``sample`` with ``expno`` and ``procno``
#      - ``scp.nmr.read_topspin(".../sample", expno=1, procno=1)``
#      - Processed
#      - Plot; :ref:`reading-processed-axis-reference` for the ppm reference
#    * - Agilent/Varian
#      - ``sample.fid`` containing ``fid`` and ``procpar``
#      - ``scp.nmr.read(".../sample.fid")``
#      - Raw
#      - :doc:`processing_1d` or :doc:`processing_2d`; :ref:`reading-agilent-f1-convention` for 2D
#    * - JEOL
#      - ``sample.jdf``
#      - ``scp.nmr.read_jeol(".../sample.jdf")``
#      - Raw
#      - :doc:`processing_1d` or :doc:`processing_2d`
#    * - NMRPipe
#      - ``spectrum.ft2`` or raw ``fid``
#      - ``scp.nmr.read("...", protocol="interop")``
#      - Processed or raw
#      - Plot or process; :ref:`reading-exchange-formats-through-interop`
#    * - nmrML
#      - ``spectrum.nmrML``
#      - ``scp.nmr.read("...", protocol="interop", profile="nmrml-1d")``
#      - Raw or processed
#      - Choose ``read_options``; :ref:`reading-exchange-formats-through-interop`
#    * - JCAMP-DX
#      - ``spectrum.jdx``
#      - ``scp.nmr.read("...", protocol="interop", profile="jcampdx-spectrum-1d")``
#      - Processed
#      - Plot; :ref:`reading-exchange-formats-through-interop`
#
# The recipes below repeat the common cases with concrete paths. The links in
# the table lead to the choices that a file alone cannot settle.
#
# When one import returns several datasets, a warning explains which ones could
# not be combined. Use ``merge=False`` to keep every input separate. The
# conditions for automatic assembly are in :doc:`/reference/readers`.
#
# Open a processed Bruker spectrum
# --------------------------------
#
# This example uses the same public data as the
# :doc:`first recipe </getting_started/quickstart>`.

# %%
import spectrochempy as scp

spectrum = scp.nmr.read_topspin(
    "nmrdata/bruker/tests/nmr/topspin_1d", expno=1, procno=1
)
_ = spectrum.real.plot(xlim=(-2.0, 12.0))

# %% [raw] raw_mimetype="text/restructuredtext"
# To open your own experiment, replace the quoted path by the folder
# containing your experiment numbers. ``expno`` chooses the experiment and
# ``procno`` chooses its processed spectrum. For example, use forward slashes
# even on Windows: ``"C:/Users/YourName/NMR/sample"``. Keep the quotes.
#
# Open a recorded signal
# ----------------------
#
# Choose the call for your instrument and replace the path. These are
# alternatives: run only the one matching your file.
#
# **Bruker:** choose the ``fid`` file inside the numbered experiment folder.

# %% tags=["skip-execution"]
fid = scp.nmr.read("C:/Users/YourName/NMR/sample/1/fid")

# %% [raw] raw_mimetype="text/restructuredtext"
# **Agilent/Varian:** choose the acquisition folder containing ``fid``
# and ``procpar``.

# %% tags=["skip-execution"]
fid = scp.nmr.read_agilent("C:/Users/YourName/NMR/sample.fid")

# %% [raw] raw_mimetype="text/restructuredtext"
# **JEOL:** choose the ``.jdf`` acquisition file.

# %% tags=["skip-execution"]
fid = scp.nmr.read_jeol("C:/Users/YourName/NMR/sample.jdf")

# %% [raw] raw_mimetype="text/restructuredtext"
# After reading a 1D FID, follow :doc:`processing_1d` to produce a spectrum.
# For a file that is already a spectrum, plot it directly.
#
# Open a saved SpectroChemPy spectrum
# -----------------------------------
#
# Use the name you chose when saving it, including the ``.scp`` extension.

# %% tags=["skip-execution"]
spectrum = scp.nmr.read("my-spectrum.scp")
_ = spectrum.real.plot()

# %% [raw] raw_mimetype="text/restructuredtext"
# Next steps
# ----------
#
# * :doc:`exchanging_spectra`: NMRPipe, nmrML, JCAMP-DX and CSDF exchanges.
# * :doc:`reader_workflows`: worked Agilent, SIMPSON and nmrML examples.
# * :doc:`/reference/readers`: options for each reader.
#
# If reading fails, check that the path exists and that the acquisition folder
# includes its parameter files. For the choice you face, go directly to:
#
# * :ref:`reading-decoding-rules`: what the reader decodes and normalizes.
# * :ref:`reading-processed-axis-reference`: which ppm reference a processed
#   Bruker spectrum uses.
# * :ref:`reading-bruker-f1-mode`: F1 is missing or ambiguous.
# * :ref:`reading-agilent-f1-convention`: paired Agilent 2D phase encoding.
# * :ref:`reading-advanced-reader-options`: profiles, ``read_options`` and
#   native readers.
