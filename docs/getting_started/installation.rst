Install the NMR plugin
======================

NMR support is provided by the ``spectrochempy-nmr`` plugin.

Prepare Python and SpectroChemPy
--------------------------------

Follow the `SpectroChemPy installation guide
<https://www.spectrochempy.fr/stable/gettingstarted/install/index.html>`_
for your operating system. It explains how to prepare your Python environment
and install SpectroChemPy and JupyterLab.

Then return here to add the NMR plugin in the same environment.

Install the NMR plugin
----------------------

Open the terminal for the environment you prepared using the Core guide.
The following command goes in that terminal, not in a notebook.

Use the command matching the tool you used in the Core guide. These commands
install the stable pair, SpectroChemPy 1.4.0 and NMR 0.7.0. The candidate
features described below require the explicit RC installation instead.
For older releases, see :doc:`/compatibility`.

**If you used uv:**

.. code-block:: console

   uv pip install "spectrochempy[nmr]==1.4.0" "spectrochempy-nmr==0.7.0"

**If you used pip:**

.. code-block:: console

   python -m pip install "spectrochempy[nmr]==1.4.0" "spectrochempy-nmr==0.7.0"

**If you used conda / mamba:** follow the `Core instructions for installing
the NMR plugin with conda / mamba
<https://www.spectrochempy.fr/stable/gettingstarted/install/install_adds.html#install-adds-plugins>`_,
then continue below.

Test the 0.8.0rc3 candidate
---------------------------

Install the published candidate explicitly in a separate test environment.
The native recovery fit and the PULSAR Python fitting interface used in the
guides require Core ``1.5.0rc2`` or later:

.. code-block:: console

   python -m pip install "spectrochempy==1.5.0rc2" "spectrochempy-nmr==0.8.0rc3"
   python -m pip check

With Conda or mamba, opt into the candidate channel:

.. code-block:: console

   conda install -c spectrocat/label/prerelease -c spectrocat -c conda-forge spectrochempy=1.5.0rc2 spectrochempy-nmr=0.8.0rc3

A normal installation continues to select stable releases. The documentation
version menu exposes ``prerelease`` once its first build is available; selecting
it is explicit and does not change the default ``latest`` or stable route.

Use the latest development documentation
----------------------------------------

The ``latest`` documentation covers changes made after the published
candidate. Use it only with a matching development installation. For the
features included in NMR ``0.8.0rc3``, the explicit candidate installation
above supplies the corresponding Core ``1.5.0rc2`` helpers.

To try them, use a separate test environment with Python 3.11 or newer and
Git installed. Clone the NMR repository, then install it together with the
matching Core revision pinned for its development documentation:

.. code-block:: console

   git clone https://github.com/spectrochempy/spectrochempy_nmr.git spectrochempy-nmr-dev
   cd spectrochempy-nmr-dev
   python -m pip install --upgrade -r docs/requirements-core-development.txt .
   python -m pip check

Keep this checkout when reproducing a development result: ``git rev-parse HEAD``
identifies its NMR revision, and ``docs/requirements-core-development.txt``
identifies the matching Core. Follow ``latest`` for this installation, and
``prerelease`` for the published candidate. Development packages are not
published on the Conda channels. These optional features do not change the
minimum Core requirement of existing plugin workflows.

Open a notebook
---------------

In the same terminal, run:

.. code-block:: console

   python -m jupyter lab

JupyterLab opens in your browser. Under **Notebook**, choose **Python 3**.
A notebook is a page of cells: paste code into a cell and press
**Shift+Enter** to run it. Run the cells from top to bottom. The figures appear
below the code. A line beginning with ``#`` is a comment, not a command.

Continue with :doc:`Your first spectrum <quickstart>`.
The first read may download the example data, so keep an internet connection
for that first run. If it stops early, see
:ref:`incomplete example download <incomplete-example-download>`.

Coming back later
-----------------

Reopen the environment you prepared using the Core installation guide, then
run ``python -m jupyter lab``. Open your saved notebook to continue.

If installation or opening a notebook fails, see
:doc:`installation troubleshooting <troubleshooting>`.
