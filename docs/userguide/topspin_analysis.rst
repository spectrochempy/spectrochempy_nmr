Complementary analyses from TopSpin with xpy3
=============================================

Keep acquisition and routine processing in TopSpin, then analyse a **saved**
processed 1D spectrum with SpectroChemPy. The saved-file recipe below needs no
Bruker SDK: point the workflow at the processed ``pdata`` directory. See
:doc:`pulsar_scope` before choosing a physical model. Optional native
configuration and qualification are described in
:doc:`topspin_analysis_details`.

Recipe: read and analyse a saved spectrum
-----------------------------------------

1. Open and finish processing the spectrum in TopSpin, save the processing
   changes, and note the directory containing its ``1r`` file, such as
   ``.../1/pdata/1``. In a Python environment with SpectroChemPy and this plugin
   installed, run::

       python -m spectrochempy_nmr.topspin_analysis --pdata /data/sample/1/pdata/1 --output /analysis/check-001

2. The output directory must be new, explicit, and outside the entire source
   experiment; existing results are never overwritten. Reading does not write
   to TopSpin. Unsaved display, phase, reference, or baseline changes are not
   necessarily present in the files being read.

3. Read the outputs in that directory. ``spectrum.csv`` contains the ppm axis
   and real observation, ``spectrum.png`` shows the saved data, and
   ``report.json`` records provenance, input hashes, and versions.

The saved-file reader explicitly uses::

    import spectrochempy as scp

    spectrum = scp.nmr.read(str(pdata / "1r"), proc_axis=True).real.squeeze()

``proc_axis=True`` follows the saved processing parameters, not an assumed
acquisition reference. The public reader applies its documented storage and
receiver-gain scaling; do not divide by the receiver gain again. No peak, area,
or scan normalization is added here. Check scaling for other acquisition or
export histories rather than assuming one formula universally.

Run a PULSAR fit (optional later step)
--------------------------------------

The supplied fit is a single-site ²⁷Al central-transition MAS model. It is not a
generic quadrupolar fit. Start with the separate synthetic demonstration::

    python -m spectrochempy_nmr.topspin_analysis --demo --settings examples/topspin/central_transition.json --output /analysis/demo-001

The report labels this as same-model synthetic recovery. It is **not**
experimental validation. The declared settings are explicit and intentionally
limited:

.. literalinclude:: ../../examples/topspin/central_transition.json
   :language: json

* Nucleus **27Al**, spin **5/2**, ideal central-transition excitation, MAS at
  **8000 Hz**, and the default PULSAR magic angle. No CSA, satellites,
  distribution, multiple sites, excitation losses, or anisotropic relaxation.
* The physical Larmor frequency enters the quadrupolar Hamiltonian. It is
  distinct from the chemical-shift reference: offsets are calculated as
  ``(ppm - reference_ppm) * reference_mhz``. Establish both values from the
  field and reference standard for measured data; do not infer the physical
  Larmor frequency from a processed reference alone. The fitted isotropic shift
  is relative to the declared reference, not necessarily the spectral peak.
* The region **[-4000, 3500] Hz** must be fully covered by the observation.
  Cq and eta are fixed in this demonstration. Free amplitude is bounded
  ``[0, 3]``, shift ``[400, 1000]`` Hz, and Gaussian FWHM ``[50, 200]`` Hz.
  A setting ``[v]`` fixes a parameter; ``[initial, lower, upper]`` frees it
  with bounds. Adjust amplitude bounds to the actual reader intensity scale for
  measured data; the synthetic range is not a universal normalization.
* PULSAR returns **bin masses at left edges**, not a spectral density. The
  model moves those coordinates by half the *actual* simulator bin spacing,
  broadens with ``pulsar.broaden()``, translates coordinates by the physical
  shift, then linearly interpolates onto the observed axis. Fill is zero
  outside the simulation support. No reordering of the observation is used.
  Coordinates disable display rounding for smooth fitted translations.
  Because amplitude multiplies a bin mass, its numeric value depends on the
  simulator spacing: compare amplitude times bin width across grids, not raw
  amplitudes. The report records that width; this is not an automatic
  experimental normalization.
* The simulation window and grid are a demonstration, not a universal
  convergence prescription. Repeat with more points, a finer powder mesh,
  wider window, and more orders before interpreting intensities. All requested
  orders must fit the window.
* Baseline treatment is **none**; phase and baseline must already be suitable.
  No intensity rescaling is applied beyond the reader's documented behavior.

For transparency, these are the model and fitting calls used by the workflow
(the analysis has no TopSpin dependency):

.. literalinclude:: ../../src/spectrochempy_nmr/pulsar_fit.py
   :pyobject: central_model
   :language: python

.. literalinclude:: ../../src/spectrochempy_nmr/pulsar_fit.py
   :pyobject: fit_central_transition
   :language: python

After copying and editing the settings for a suitable saved **²⁷Al solid MAS**
spectrum, run from the same SDK-free environment::

    python -m spectrochempy_nmr.topspin_analysis --pdata /data/sample/1/pdata/1 --settings /analysis/my-acquisition.json --output /analysis/fit-001

The nucleus guard refuses other nuclei; it cannot establish that your pulse
sequence or sample is described by this single-site ideal model. That remains
a scientific prerequisite. Freeing Cq and eta is possible but is **not** a
qualification of their joint identifiability from one central band. To run
against the spectrum selected in TopSpin instead, see the optional native
launcher in :doc:`topspin_analysis_details`.

Results and diagnostics
-----------------------

``fit.csv`` contains offset in Hz, observation, model, and
``observation - model`` residual on the fitted region. ``spectrum.png`` overlays
observation and model with residuals beneath. ``report.json`` is strict JSON
and contains settings, source/implementation hashes, versions, numeric
optimized parameters, units, fixed/free flags, bounds, optimizer status and
message, calls, RSS, and RMSE. Parameters and the optimized script are also
printed. ``success`` is the solver's termination flag. When available,
``physical_stationarity_status`` separately checks stationarity; a value of
``not_satisfied`` triggers an explicit warning and must not be read as qualified
physical convergence, even if the solver stopped successfully.

No statistical error bars are exported: numerical convergence neither proves
uniqueness nor justifies a noise model. Inspect residual structure and bound
contacts, vary starting values, and converge the numerical grid. Cq/eta,
isotropic shift, line broadening, and baseline can be correlated. A wrong
model can converge. A failure prints an error and returns a nonzero status; a
nonconverged fit retains diagnostics but is not reported as successful.

All plots are saved with a noninteractive backend. Native xpy3 may show the
printed summary in its text-output window; open the PNG in a normal image
viewer afterwards. No automatic blocking plotting window is opened.
