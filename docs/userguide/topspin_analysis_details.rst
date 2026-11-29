TopSpin analysis: native configuration and qualification
=========================================================

Start with :doc:`topspin_analysis` for the saved-file recipe. That recipe uses
``--pdata`` and needs no Bruker SDK. This page documents optional native
launcher configuration, the finite-pulse TopSpin example, and the validation
protocol. It is not required for analysing saved files. See :doc:`pulsar_scope`
for the model scope.

Optional native launcher and SDK
--------------------------------

Download :download:`scp_nmr.py <../../examples/topspin/scp_nmr.py>` and, for a
fit, :download:`central_transition.json
<../../examples/topspin/central_transition.json>`. Put the small launcher on
TopSpin's configured Python-3 script search path (or pass its absolute path)
and install this plugin in the selected Python environment. This workflow uses
``scp.Optimize`` with a custom model and ``FitResult``; the selected
environment must provide those APIs.

No Bruker dependency is added to SpectroChemPy or to the plugin's required
dependencies. The optional Bruker Python API is needed only to resolve the
spectrum selected in TopSpin (``--current``) or to use the finite-pulse writer
below. Use a separate environment rather than changing an instrument's main
environment. For a new isolated environment::

    python3 -m venv .venv
    .venv/bin/python -m pip install -e .

Install the Bruker Python API wheel shipped with your TopSpin installation only
when those optional paths are needed. The environment can be checked with::

    python -c "import importlib.metadata as m; print(m.version('spectrochempy')); print(m.version('spectrochempy-nmr'))"

and, with the optional SDK installed::

    python -c "from bruker.api.topspin import Topspin; print(Topspin().getVersion())"

Native ``xpy3`` starts **external CPython**. Jython globals such as ``CURDATA``
are not automatically available. The optional adapter uses::

    from bruker.api.topspin import Topspin

    top = Topspin()
    pdata = top.getDataProvider().getCurrentDatasetIdentifier()

With the launcher and optional SDK configured, a selected saved spectrum can be
analysed in TopSpin::

    xpy3 /absolute/path/scp_nmr.py --current --output /analysis/check-native-001

The saved-file reader itself remains SDK-free; ``--pdata`` is the direct
alternative.

Jython bootstrap for xpy3 configuration
---------------------------------------

Inspect the installed native ``xpy3`` configuration with ``xpy3 -dia`` and the
installation's documentation. The global property ``PYTHON3_INTERPRETER`` can
override the bundled Python. Record the old setting before changing it and
restore it after a temporary test. Keep the interpreter's environment path, not
the resolved target of its Python symlink.

If necessary, this configuration-only **Jython** bootstrap temporarily selects
the interpreter for one native xpy3 run. Save it as ``run_scp.py``, edit the
paths, and launch it with ``xpy /absolute/path/run_scp.py`` in TopSpin. Jython
only changes configuration; the analysis still runs under native xpy3/CPython::

    from de.bruker.nmr.mfw.root import GlobalSettings

    properties = GlobalSettings.globalProp
    keys = ["PYTHON3_INTERPRETER", "PYTHON3_SCRIPT_EXECUTED"]
    previous = dict((key, properties.getProperty(key)) for key in keys)
    try:
        properties.setProperty("PYTHON3_INTERPRETER", "/absolute/path/to/env/bin/python")
        XCMD("xpy3 /absolute/path/scp_nmr.py --current --output /analysis/check-native-001", WAIT_TILL_DONE)
    finally:
        for key in keys:
            if previous[key] is None:
                properties.remove(key)
            else:
                properties.setProperty(key, previous[key])

Close xpy3's text-output window to let this bootstrap finish its restoration.
For unattended validation, use the capturing opt-in tool described below.

Optional finite-pulse TopSpin export
------------------------------------

PULSAR can generate the synthetic observation with an explicit finite RF
pulse, Gaussian linewidth, MAS sidebands, and seeded Gaussian noise. Its
fitting model uses the **same finite-pulse PULSAR sequence**, while Cq/eta
remain fixed and amplitude, shift, and width are bounded. This is a
reproducible software test, not experimental validation or a pulse-sequence
calibration. The complete physical settings and noise seed are in:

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

The helper then sets the synthetic axis and acquisition fields in the JCAMP
parameter files of that **newly created** dataset and verifies it with the
public reader. The export is deliberately scoped to the fresh output path: it
creates a new processed dataset only and does not edit the selected or any
pre-existing experiment. With TopSpin connected, make a new output root and
run::

    mkdir -p /analysis/topspin-synthetic
    xpy3 /absolute/path/scp_nmr.py --demo --settings /absolute/path/central_transition_finite_pulse.json --output /analysis/report-finite-001 --write-topspin --topspin-root /analysis/topspin-synthetic --topspin-name PULSAR27AlFinite001

``--topspin-root`` must be an existing directory and ``--topspin-name`` a new
dataset name. The command creates a **new** processed dataset at
``/analysis/topspin-synthetic/PULSAR27AlFinite001/1/pdata/1/1r`` through the
Bruker API, writes a strict report/CSV/PNG in the separate ``--output`` folder,
then re-reads ``1r`` with ``proc_axis=True`` and checks the axis and scaled
intensities. Bruker direct I/O stores int32 values with ``NC_proc`` scaling;
the report records that scale and hashes of ``1r`` and ``procs``. The PULSAR
axis and data order are explicitly mapped to TopSpin's descending-ppm
convention. This is a processed synthetic spectrum, **not** a fabricated raw
FID or acquisition; it is not meant to be reprocessed as if experimentally
acquired.

The writer refuses an existing dataset name and refuses any destination within
the currently selected source experiment. It restores the previous TopSpin
selection. TopSpin/SDK support remains optional and is imported only when the
writer is called. The plugin itself does not provide a generic TopSpin writer,
and the SpectroChemPy core has no Bruker dependency. This operation does not
write a fitted model back into or over the selected experimental dataset.
Ordinary pytest never creates TopSpin data.

Validation and qualification protocol
-------------------------------------

Autonomous tests use a small saved binary fixture and a simulated SDK. The fit
is checked both against an independent analytic Gaussian limit and a nonzero
quadrupolar reference built from spin matrices, second-order perturbation,
rotor-time integration, and continuous Gaussian lines. These checks fit
amplitude/shift/width with Cq/eta fixed; they are not experimental validation.
The existing PULSAR Hamiltonian and archived-profile checks remain applicable.

Increasing simulator accuracy and grid size changes fitted shift and width
slightly; these are finite-grid agreement checks, not error bars. The solver's
success flag is distinct from physical stationarity, and neither establishes
unique experimental parameters or jointly free Cq/eta fits.

An explicit, opt-in native test is available from the checkout::

    python tools/validate_topspin_analysis.py --run --python /absolute/path/to/env/bin/python --evidence /analysis/native-evidence

Add ``--write-topspin`` to exercise the optional new-dataset writer. The tool
then creates a separate synthetic dataset under
``<evidence>/topspin-data``; choose a new evidence path, not the source
experiment. It copies the currently selected experiment, hashes the original
and copy before and after, temporarily selects the copy and configures xpy3,
runs a real read and a separate synthetic fit, and restores selection and
interpreter settings in ``finally`` blocks. Its captured native log avoids xpy3
output dialogs. Do not close TopSpin or interrupt the test while temporary
settings are active; ``settings-before.json`` and ``input.json`` support
recovery after interruption. The independent native intensity oracle is
deliberately restricted to int32 processed pdata. No live test runs
automatically in ordinary pytest.
