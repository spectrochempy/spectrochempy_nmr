:orphan:

Qualification and interoperability
==================================

Interoperability is about the choices you make when opening and processing
data, not about instrument-specific evidence. Use the guides below to decide
which command to run and how to read the axes you get back.

* :doc:`reading_data` — pick the public reader and when to pass an explicit
  ``protocol`` instead of relying on detection.
* :doc:`reading_details` — reader conventions for Bruker, Agilent and other
  formats, including correction and amplitude choices.
* :doc:`reader_workflows` — complete examples from ``scp.nmr.read()`` to
  ``scp.nmr.Experiment``.
* :doc:`processing_2d` — choose the 2D transform route; see
  :ref:`nmr-processing-validation` for runtime input checks.
* :doc:`exchanging_spectra` — export and reload processed spectra.
* :doc:`/reference/interop` and :doc:`/reference/index` — the normalized
  component contract and the API reference by task.

What changes the command
------------------------

* An already processed spectrum is not Fourier transformed again;
  ``process()`` preserves its coordinates and cannot phase a real-only input.
* With normalized interop input, ``conversion_profile`` and
  ``normalize_options`` declare the stored components, signs and time grid.
  That declaration, not the instrument name, determines the array layout.
* ``Experiment.process()`` selects the Fourier reconstruction from the
  normalized components. A saved SCP dataset keeps that contract without the
  original file or vendor metadata.
* For Bruker processing axes, ``proc_axis=True`` uses the processing
  reference; acquisition parameters remain metadata. Check which axis is
  plotted before interpreting ppm values.

What changes the interpretation
-------------------------------

* A processed Hz grid and a chemical-shift axis are different things. A
  reference must be supplied explicitly when the input does not carry one;
  conflicting vendor fields are not resolved by the reader.
* Exchange formats carry supported coordinates, units and origins, but not
  vendor parameters or processing history. Convert or supply what the target
  application needs before export.
* A 2D component or quadrature profile declares an interpretation of stored
  traces; importing components alone does not establish acquired quadrature.

.. _topspin-xfb-replay:

TopSpin XFB replay
------------------

For a uniform Bruker ``ser``, read with ``remove_digital_filter=False`` and
``remove_dc_offset=False``, then call
``Experiment(dataset).process(replay="topspin")``. Replay follows the recorded
F1 and F2 processing status for direct DQD with QF-magnitude, States-TPPI or
echo/anti-echo indirect acquisition. Supported windows are none, exponential
(``WDW=1``, recorded ``LB`` in hertz), sine (``WDW=3``) and squared sine
(``WDW=4``), with ``SSB`` for the sine windows. It also applies first-point
correction, zero filling, phase and F2 ``PKNL``, plus F1 forward linear
prediction when the status requests ``LPfr``.

The result uses the processing ppm axes and keeps the FID scan/gain
normalization. A QF replay is a magnitude matrix; phase-sensitive results use
the same four-plane layout as the processed reader. Replay rejects F2
prediction, other F1 prediction modes, time-domain offsets, reversed axes and
extracted processing grids. Check the recorded status: a replay that runs does
not certify that the chosen processing is scientifically valid.
