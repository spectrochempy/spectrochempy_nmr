Complementary analyses from TopSpin with xpy3
============================================================

Keep acquisition and routine processing in TopSpin, then run a complementary
SpectroChemPy analysis on a **saved** spectrum. This first integration reads a
processed 1D spectrum, optionally fits a single-site PULSAR central transition,
and saves parameters, observations, model, residuals and a figure. It makes no
claim about features absent from TopSpin. See :doc:`pulsar_scope` before choosing
a physical model.

Preparation
-----------

Use a separate Python environment with SpectroChemPy, this plugin, and the
Bruker Python API supplied with your TopSpin installation. No Bruker dependency
is added to SpectroChemPy or to the plugin's required dependencies. Verify the
environment before configuring TopSpin::

    /path/to/env/bin/python -c "import sys, importlib.metadata as m; print(sys.version); print(m.version('spectrochempy')); print(m.version('spectrochempy-nmr')); from bruker.api.topspin import Topspin; print(Topspin().getVersion())"

For a new isolated environment, install **this checkout**, which contains the
new workflow modules, and the SDK wheel from the local TopSpin installation::

    python3 -m venv /path/to/env
    /path/to/env/bin/python -m pip install -e /path/to/this/checkout
    /path/to/env/bin/python -m pip install /opt/topspin4.5.0/python/examples/bruker_nmr_api-2.0.0-py3-none-any.whl

Use a Python/core combination offering the fitting APIs below. These commands
are preparation instructions, not changes to the instrument's main environment.
Installing an already released plugin instead of this checkout will not supply
new, unreleased workflow modules.

This workflow uses ``scp.Optimize`` with a custom model and ``FitResult``. It
was exercised with SpectroChemPy 1.4.1.dev59, plugin 0.7.0, nmrglue-ng 1.6.0,
Bruker SDK 2.0.0 and Python 3.14.7 on TopSpin 4.5.0/Linux; it is not a claim
that every older core supported by the plugin offers these fitting outputs.
Use an environment with these APIs, rather than upgrading an instrument's
main environment. Without the SDK, saved-file analysis and autonomous tests
remain usable.

Inspect your installed native ``xpy3`` configuration (``xpy3 -dia`` and the
installation's documentation). In TopSpin 4.5.0 the global property
``PYTHON3_INTERPRETER`` overrides the bundled Python. The default path can be
missing: on the qualification machine ``/opt/topspin4.5.0/python/bin/python3``
was absent and the override was initially unset. Record the old setting before
changing it and restore it after a temporary test. Keep the interpreter's
environment path, not the resolved target of its Python symlink.

If necessary, this configuration-only **Jython** bootstrap temporarily selects
the interpreter for one native xpy3 run. Save it as ``run_scp.py``, edit paths,
and launch it with ``xpy /absolute/path/run_scp.py`` in TopSpin. Jython only
changes configuration; the analysis still runs under native xpy3/CPython::

    from de.bruker.nmr.mfw.root import GlobalSettings

    properties = GlobalSettings.globalProp
    keys = ["PYTHON3_INTERPRETER", "PYTHON3_SCRIPT_EXECUTED"]
    previous = dict((key, properties.getProperty(key)) for key in keys)
    try:
        properties.setProperty("PYTHON3_INTERPRETER", "/path/to/env/bin/python")
        XCMD("xpy3 /path/to/scp_nmr.py --current --output /analysis/check-001", WAIT_TILL_DONE)
    finally:
        for key in keys:
            if previous[key] is None:
                properties.remove(key)
            else:
                properties.setProperty(key, previous[key])

Close xpy3's text-output window to let this bootstrap finish its restoration.
For unattended validation use the capturing opt-in tool described below.

Native ``xpy3`` starts **external CPython**. Jython globals such as ``CURDATA``
are not automatically available. The optional adapter uses::

    from bruker.api.topspin import Topspin

    top = Topspin()
    pdata = top.getDataProvider().getCurrentDatasetIdentifier()

Download :download:`scp_nmr.py <../../examples/topspin/scp_nmr.py>` and
:download:`central_transition.json <../../examples/topspin/central_transition.json>`.
Put the small launcher on TopSpin's configured Python-3 script search path
(or use its absolute path). With the plugin installed in the selected Python
environment, the launcher is complete:

.. literalinclude:: ../../examples/topspin/scp_nmr.py
   :language: python

First check: saved spectrum, without a fit
------------------------------------------------------------

Save processing changes, select a processed 1D spectrum, and run in TopSpin::

    xpy3 scp_nmr.py --current --output /analysis/check-001

The output directory must be **new**, explicit, and outside the entire source
experiment. Existing results are not overwritten. ``spectrum.csv`` contains
the ppm axis and real observation, ``spectrum.png`` shows the data, and
``report.json`` records input hashes and versions. Reading does not write to
TopSpin. Unsaved display, phase, reference or baseline changes are not
necessarily present in the files being read.

The saved-file reader explicitly calls::

    import spectrochempy as scp

    spectrum = scp.nmr.read(str(pdata / "1r"), proc_axis=True).real.squeeze()

``proc_axis=True`` follows saved processing parameters, not an assumed
acquisition reference. The public reader includes its established storage and
receiver-gain scaling: the local int32 check gave ``1r * 2**NC_proc / RG``
with RG=16. Do not divide by RG again. No peak, area or scan normalization is
added here. Check scaling for other acquisition/export histories rather than
assuming this formula universally. Native qualification compares **every**
axis point and intensity to an independent binary/parameter calculation.
No reversal, sign correction, phase or baseline correction masks a disagreement.

PULSAR fit: start with the separate synthetic demonstration
------------------------------------------------------------

Do not fit the supplied model to a liquid-state proton spectrum. In particular,
the installed Cyclosporine example tests connection and reading, **not** a
solid quadrupolar model.

Solid-state examples do exist: the public RbNO₃/15 STMAS guide uses a
two-dimensional ⁸⁷Rb States acquisition (spin 3/2), and RbNO₃/206 is a
three-dimensional Multiplex-MQMAS acquisition. We verified RbNO₃/15 through
the public reader: the selected States data have 55 indirect increments and
1024 direct complex points; the documented STMAS processing produces a
512-by-1024 plane. The local RbNO₃ copies used for that check are authorized
CC BY 4.0 examples; they were unchanged by reading and processing.

These are valuable quadrupolar examples, but not saved processed 1D
``1r`` inputs for this first workflow. The supplied fit configuration is
specifically ²⁷Al, spin 5/2, and the reader rejects the RbNO₃/206 3D input.
Extracting an F2 row from RbNO₃/15 and fitting it would require separate
qualification of the STMAS transfer/phase, row selection, direct-dimension
line shape, ⁸⁷Rb parameters and intensity scale. No such experimental fit is
claimed here. A deliberately separate synthetic demonstration runs::

    xpy3 scp_nmr.py --demo --settings /analysis/central_transition.json --output /analysis/demo-001

This is labeled as same-model synthetic recovery in its report. The fixture
truth is amplitude 1.2, Cq=2.6 MHz, eta=0.55, shift=725 Hz and Gaussian
FWHM=115 Hz. It is not experimental validation.

The supplied settings are explicit and intentionally limited:

.. literalinclude:: ../../examples/topspin/central_transition.json
   :language: json

* Nucleus **27Al**, spin **5/2**, ideal central-transition excitation, MAS at
  **8000 Hz**, default PULSAR magic angle (54.736 degrees). No CSA, satellites,
  distribution, multiple sites, excitation losses or anisotropic relaxation.
* Physical Larmor frequency **100 MHz** enters the quadrupolar Hamiltonian.
  It is distinct from the chemical-shift reference: offsets are calculated as
  ``(ppm - reference_ppm) * reference_mhz``. Here the declared reference is
  0 ppm at 100 MHz. For measured data, establish both values from the field and
  reference standard; do not infer the physical Larmor frequency from a
  processed reference alone. The fitted isotropic shift is relative to this
  declared reference, not necessarily the spectral peak.
* Region **[-4000, 3500] Hz** must be fully covered by the observation.
  Cq and eta are fixed in this first demonstration. Free amplitude is bounded
  [0, 3], shift [400, 1000] Hz, Gaussian FWHM [50, 200] Hz. A setting ``[v]``
  fixes a parameter; ``[initial, lower, upper]`` frees it with bounds. Adjust
  amplitude bounds to the actual reader intensity scale for measured data;
  the synthetic range is not a universal intensity normalization.
* PULSAR returns **bin masses at left edges**, not a spectral density. The
  model moves those coordinates by half the *actual* simulator bin spacing,
  broadens with ``pulsar.broaden()``, translates coordinates by the physical
  shift, then linearly interpolates onto the observed axis. Fill is zero
  outside the simulation support. No reordering of the observation is used.
  Coordinates disable display rounding for smooth fitted translations.
  Because amplitude multiplies a bin mass, its numeric value depends on the
  simulator spacing: halving the bin width approximately doubles the fitted
  amplitude for the same observations. The report records that width; compare
  amplitude times bin width across grids, not raw amplitudes. This changes no
  observed intensity and is not an automatic experimental normalization.
* The simulation covers 80 kHz with 4096 points, accuracy 8 and orders -4...4.
  All requested orders must fit the window. This is a demonstration grid, not
  a universal convergence prescription. Repeat with more points, a finer
  powder mesh, wider window and more orders before interpreting intensities.
* Baseline treatment is **none**; phase and baseline must already be suitable.
  No intensity rescaling is applied beyond the reader's documented behavior.

For transparency, these are the actual model and fitting calls used by the
launcher (the analysis has no TopSpin dependency):

.. literalinclude:: ../../src/spectrochempy_nmr/pulsar_fit.py
   :pyobject: central_model
   :language: python

.. literalinclude:: ../../src/spectrochempy_nmr/pulsar_fit.py
   :pyobject: fit_central_transition
   :language: python

After choosing an appropriate saved **27Al solid MAS** spectrum, copy and edit
the settings for that acquisition, then run::

    xpy3 scp_nmr.py --current --settings /analysis/my-acquisition.json --output /analysis/fit-001

The nucleus guard refuses other nuclei; it cannot establish that your pulse
sequence or sample is described by this single-site ideal model. That remains
a scientific prerequisite. Freeing Cq and eta is possible but is **not** a
qualification of their joint identifiability from one central band.

Results and diagnostics
-----------------------

``fit.csv`` contains offset in Hz, observation, model, and
``observation - model`` residual on the fitted region. ``spectrum.png`` overlays
observation/model with residuals beneath. ``report.json`` is strict JSON and
contains settings, source/implementation hashes, versions, numeric optimized
parameters, units, fixed/free flags, bounds, optimizer status/message, calls,
RSS and RMSE. Parameters and the optimized script are also printed.
``success`` is the solver's termination flag. When available,
``physical_stationarity_status`` separately checks stationarity; a value of
``not_satisfied`` triggers an explicit warning and must not be read as qualified
physical convergence, even if the solver stopped successfully.

No statistical error bars are exported: numerical convergence neither proves
uniqueness nor justifies a noise model. Inspect residual structure and bound
contacts, vary starting values, and converge the numerical grid. Cq/eta,
isotropic shift, line broadening and baseline can be correlated. A wrong
model can converge. A failure prints an error and returns a nonzero status;
a nonconverged fit retains diagnostics but is not reported as successful.

All plots are saved with a noninteractive backend. TopSpin's native xpy3 may
show the printed summary in its text-output window; open the PNG in a normal
image viewer afterwards. No automatic blocking plotting window is opened.

Opt-in finite-pulse TopSpin synthetic example
---------------------------------------------

PULSAR can generate the synthetic observation with an explicit finite RF
pulse, Gaussian linewidth, MAS sidebands and seeded Gaussian noise. Its fitting
model uses the **same finite-pulse PULSAR sequence**, while Cq/eta remain fixed
and amplitude, shift and width are bounded. This is a reproducible software
test, not experimental validation or a pulse-sequence calibration. The complete
physical settings and noise seed are in:

.. literalinclude:: ../../examples/topspin/central_transition_finite_pulse.json
   :language: json

The Bruker Python SDK exposes ``DataProvider.createNMRData()`` and a direct-I/O
processed-data writer. The launcher creates the dataset and writes ``1r`` with
that API::

    from bruker.api.topspin import PROCDATA, Topspin

    top = Topspin()
    provider = top.getDataProvider()
    target = provider.createNMRData(str(root), name, expno=1, procno=1)
    direct = provider.getNMRData(target.getIdentifier(), directIO=True)
    direct.setDataVector(PROCDATA, descending_spectrum)

The helper then sets the synthetic axis/acquisition fields in the JCAMP
parameter files of that **newly created** dataset and verifies it with the
public reader. This is deliberately scoped to the fresh output path; it does
not edit the selected or any pre-existing experiment. With TopSpin connected,
make a new output root and run::

    mkdir -p /analysis/topspin-synthetic
    xpy3 scp_nmr.py --demo --settings /path/to/central_transition_finite_pulse.json --output /analysis/report-finite-001 --write-topspin --topspin-root /analysis/topspin-synthetic --topspin-name PULSAR27AlFinite001

``--topspin-root`` must be an existing directory and ``--topspin-name`` a new
dataset name. The command creates a **new** processed dataset at
``/analysis/topspin-synthetic/PULSAR27AlFinite001/1/pdata/1/1r`` through the
Bruker API, writes a strict report/CSV/PNG in the separate ``--output`` folder,
then re-reads ``1r`` with ``proc_axis=True`` and checks the axis and scaled
intensities. Bruker direct I/O stores int32 values with ``NC_proc`` scaling;
the report records that scale and hashes of ``1r`` and ``procs``. The PULSAR
axis and data order are explicitly mapped to TopSpin's descending-ppm convention.
This is a processed synthetic spectrum, **not** a fabricated raw FID or
acquisition; it is not meant to be reprocessed as if experimentally acquired.

The writer refuses an existing dataset name and refuses any destination within
the currently selected source experiment. It restores the previous TopSpin
selection. TopSpin/SDK support remains optional and is imported only when the
writer is called. The plugin itself does not provide a generic TopSpin writer,
and the SpectroChemPy core has no Bruker dependency. The native opt-in
validation below tests this path using a separate evidence directory; ordinary
pytest never creates TopSpin data.

This operation does **not** write a fitted model back into or over the selected
experimental dataset. It creates only the explicit synthetic example above.

Without TopSpin
---------------

The identical analysis runs from a terminal without the Bruker SDK::

    python -m spectrochempy_nmr.topspin_analysis --pdata /data/sample/1/pdata/1 --settings /analysis/my-acquisition.json --output /analysis/terminal-fit
    python -m spectrochempy_nmr.topspin_analysis --demo --settings examples/topspin/central_transition.json --output /analysis/terminal-demo

To use it from Python, call ``read_saved_1d``, ``frequency_offsets``,
``fit_central_transition``, ``prepare_output`` and ``write_results`` from the
three workflow modules. ``topspin.current_dataset`` is the only SDK adapter.

Validation and next example
---------------------------

Autonomous tests use a small saved binary fixture and a simulated SDK. The fit
is checked both against an independent analytic Gaussian limit and a nonzero
quadrupolar reference built from spin matrices, second-order perturbation,
rotor-time integration and continuous Gaussian lines. These checks fit
amplitude/shift/width with Cq/eta fixed; they are not experimental validation.
The existing PULSAR Hamiltonian and archived-profile checks remain applicable.

In the local independent-reference check, increasing powder accuracy 8 to 16
and simulator points 4096 to 8192 changed shift 727.73 to 727.36 Hz and width
117.14 to 118.98 Hz, versus reference inputs 725 and 115 Hz. Doubling the
window to 160 kHz with 16384 points and orders -8...8 then changed these values
by less than 0.003 Hz. These are finite-grid/model agreement checks, not error
bars. The solver stopped on its cost tolerance but its physical stationarity
check was not satisfied for that independent reference. The separate same-model
native demo did satisfy that check. Do not extrapolate either qualification to
experimental parameter uniqueness or jointly free Cq/eta fits.

An explicit, opt-in native test is available from the checkout::

    python tools/validate_topspin_analysis.py --run --python /path/to/env/bin/python --evidence /persistent/new-evidence-directory

Add ``--write-topspin`` to exercise the optional new-dataset writer. The tool
then creates ``<evidence>/topspin-data/PULSAR_FinitePulse_27Al/1/pdata/1``;
choose a new evidence path, not the source experiment.

It copies the currently selected experiment, hashes original and copy before
and after, temporarily selects the copy and configures xpy3, runs a real read
and a separate synthetic fit, and restores selection and interpreter settings
in ``finally`` blocks. Its captured native log avoids xpy3 output dialogs.
Do not close TopSpin or interrupt the test while temporary settings are active;
``settings-before.json`` and ``input.json`` support recovery after interruption.
The independent native intensity oracle is deliberately restricted to int32
processed pdata. No live test runs automatically in ordinary pytest.

After accepting this first workflow, a small series-PCA example can use the
existing ``scp.PCA`` API (see :doc:`analysis`). Use an explicit list of saved
spectra, comparable nuclei/acquisition and processing conditions, verified
common references and grid, a documented alignment policy and common masks.
Decide whether gain/scan, area or another normalization is physically justified
before stacking spectra; do not silently interpolate or normalize. This page
does not add a generic series platform or claim a native-xpy3 PCA qualification.
