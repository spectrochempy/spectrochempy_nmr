Czjzek distributions
~~~~~~~~~~~~~~~~~~~~

Access the distribution module as ``scp.nmr.czjzek``.
See :doc:`../userguide/czjzek` for the tensor noise scale and examples.

.. automodule:: spectrochempy_nmr.czjzek
   :members: CzjzekDistribution, CzjzekSamples, simulate_czjzek

Finite-RF libraries and fitting
--------------------------------

See :doc:`../userguide/czjzek_fit` for the complete two-stage workflow.
The classes and function are available directly through ``scp.nmr``.

.. autoclass:: spectrochempy_nmr.CzjzekRFLibrary
   :members: build, save, load, simulate

.. autofunction:: spectrochempy_nmr.fit_czjzek

.. autoclass:: spectrochempy_nmr.CzjzekFitResult
   :members:

.. autoclass:: spectrochempy_nmr.CzjzekFitStage
   :members:

Result summaries
----------------

Display a fit result directly in a notebook, or use ``print(result)`` in a
console. The final summary always refers to ``result.direct``. Diagnostics
retain the separate library initialization when present; display
``result.interpolated`` or ``result.direct`` to inspect either stage alone.

Parameters use zero-based indices in the order defined by the objective callback.
The result does not store their names or units, or a definition of the objective:
interpret these using the supplied model. Displayed numbers are rounded only for
presentation; ``optimization`` retains the precise SciPy values and diagnostics.
Elapsed times are in seconds. Exact RF propagation counts include library
fallbacks but exclude separately prepared spectra and library construction.
Optimizer convergence does not provide an uncertainty or a scientific
validation of the fitted model.
