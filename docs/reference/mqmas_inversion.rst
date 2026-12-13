MQMAS inversion
~~~~~~~~~~~~~~~

Access the module through ``scp.nmr.mqmas_inversion``. See
:doc:`../userguide/mqmas_inversion_synthetic` for the synthetic workflow.

The inversion accepts phased, real ``NDDataset`` spectra with calibrated
ppm coordinates and optional masks. The MQMAS input is two-dimensional
and the optional MAS input is one-dimensional. Kernel matrices preserve
the order of the spectral axes, including decreasing ppm axes.

The parameter grids are increasing, uniformly spaced vectors with at
least three points each. Supply isotropic shifts in ppm and nonnegative
quadrupolar products in MHz. Population maps store shift on ``y`` and
quadrupolar product on ``x``. Their weights use the MQMAS peak as the
intensity reference. Local population constraints sum cell weights on
this scale. A zero constraint covering every supported cell currently
raises ``ValueError``.

.. automodule:: spectrochempy_nmr.mqmas_inversion
   :members: Kernel, build_kernel, FitResult, fit, ProfilePoint, profile

.. autofunction:: spectrochempy_nmr.mqmas_inversion.mqmas_response

.. autofunction:: spectrochempy_nmr.mqmas_inversion.z_filtered_3qmas_response

.. autofunction:: spectrochempy_nmr.mqmas_inversion.mas_response

Result summaries
----------------

Display a ``FitResult`` directly for a notebook summary, or use ``print(result)``
for a concise console view. Outputs lists the unchanged dataset attributes.
MQMAS and MAS RMS percentages use each observation's maximum absolute unmasked
intensity; the objective also includes regularization. MAS gain and baseline
belong to the peak-normalized model, not the original signal units. These
numbers do not provide uncertainties or establish scientific validity.

Regularization scans
--------------------

``scan_regularization`` calls the same engine for each explicitly supplied
strength, once for MQMAS alone and optionally once for the joint experiment.
Display the scan, ``scan.rows[0]`` or ``scan.select(regularization=0.01)`` directly.
``scan.trials`` retains the complete ``mqmas_only`` and optional ``joint`` fits;
``to_dict()`` exports detached settings, raw RMS fractions and availability codes.
Only the table converts RMS to percentages of each unmasked observation peak.
The scan preserves input order and repeated strengths and never chooses a best
trial. Missing support or known solver failures keep their reasons and do not
remove other trials. Configuration errors propagate. Kernel grids and source
histories remain available through ``history_entries``.

This first scan uses the ordinary population fit without column normalization or
local population constraints. A reduced residual is not a guarantee of a unique
or scientifically reliable population distribution. The synthetic guide retains
the separate checks on grids, masks, RF models and regularization.

.. autofunction:: spectrochempy_nmr.mqmas_inversion.scan_regularization

.. autoclass:: spectrochempy_nmr.mqmas_inversion.MQMASRegularizationScan
   :members:
