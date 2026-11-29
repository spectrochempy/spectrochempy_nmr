Installation troubleshooting
============================

Use this page if the recommended :doc:`installation` does not work, or if
you are maintaining an existing environment.

Notebook or Python command not found
------------------------------------

Check that you activated the environment in the same terminal before running
pip or Jupyter. On macOS/Linux, try ``python3`` when creating the environment.
On Windows, use Command Prompt with ``.venv\Scripts\activate.bat``.
If Jupyter shows a different environment, close it and launch it again from
the activated terminal.

Existing and older installations
--------------------------------

The NMR plugin installs ``nmrglue-ng``, which provides the same Python
package (``import nmrglue``) as the original ``nmrglue`` distribution.
Use only one of these distributions per environment. Installing both can
overwrite shared files even if pip reports a successful installation.
The plugin reports the conflict when you access its public API.
If you use the original ``nmrglue`` for other projects, install the NMR
plugin in a separate environment.

For a pip-managed environment already containing the original ``nmrglue``,
remove both distributions before reinstalling the NMR plugin. Removing both
lets pip restore any shared files removed during uninstallation.

.. code-block:: console

   python -m pip uninstall nmrglue nmrglue-ng
   python -m pip install "spectrochempy[nmr]==1.4.0" "spectrochempy-nmr==0.7.0"

If you use SpectroChemPy 1.2.0, install ``spectrochempy-nmr`` directly.
The ``nmr`` extra in that version selects the plugin's 0.2 series.
See :doc:`/compatibility` for version requirements. For workflows marked as
available in development, install the plugin from a source checkout as
described in the :doc:`developer guide </devguide/processing_conventions>`.

The plugin stores associated 2D branches as
:doc:`native complex channels </concepts/hypercomplex>`.

.. _incomplete-example-download:

Incomplete example download
---------------------------

A first read may stop before every file in an example folder has arrived. A
later read then fails on a missing parameter or data file. Prefetch the whole
folder with ``scp.nmr.read(path, download_only=True)``, or remove the incomplete
copy and run the recipe again. See :doc:`example_data` for where examples are
stored.
