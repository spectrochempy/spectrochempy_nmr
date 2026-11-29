Readers
-------

Use ``scp.nmr.read()`` to select a reader by file type or pass a protocol
explicitly. Use the format-specific functions when you already know the
format. See :doc:`/userguide/reading_data` for supported inputs and examples.

.. currentmodule:: spectrochempy_nmr

.. autosummary::
   :nosignatures:
   :toctree: generated

   read
   read_topspin
   read_multiplex_spam
   read_stmas
   read_agilent
   read_jeol
   read_simpson
   read_csdf

For Multiplex SPAM, prefer ``read(path, phase_cycle="paired")`` followed by
``Experiment(raw).select_coherence()``. Reading retains acquired phases;
selection and the common XF2 workflow perform reconstruction.
``read_multiplex_spam()`` is a compatibility shortcut. See
:doc:`/userguide/multiplex_spam`.

JEOL 2D acquisitions
~~~~~~~~~~~~~~~~~~~~

For the qualified uniform two-section layout, explicitly declare the acquisition
quadrature and use the common processing workflow::

   raw = scp.nmr.read("acquisition.jdf", quadrature="qf")
   spectrum = scp.nmr.Experiment(raw).process(size=(2048, 2048))

This override does not infer quadrature from the experiment name. See
:doc:`/userguide/qf_2d` for windows, magnitude and symmetrization.

.. warning::

   The four-section and listed acquisition branches below are incomplete and
   unsupported for a complete two-dimensional reconstruction by the plugin.
   Reading stored sections does not establish their physical F1 quadrature.


For a supported JDF acquisition, select interop to keep the stored section
pairs as separate complex components:

.. code-block:: python

   dataset = scp.nmr.read(
       "hsqc.jdf",
       protocol="interop",
       normalize_options={"conjugation": "none"},
   )

Four-section acquisitions use dimensions ``c, y, x`` for the two
components, F1, and F2. Time coordinates are in seconds. For listed F1
sampling, ``dataset.y`` contains the acquired times and
``dataset.meta.acquisition["nominal_shape"]`` records the full sampling grid.
F1 quadrature remains undetermined and F1 Fourier transformation is guarded.

The dedicated ``read_jeol()`` reader retains the historical interleaved
presentation and signs. Uniform four-section files require a provider
with uniform complex/complex JEOL normalization support.

Automatic import assembly
~~~~~~~~~~~~~~~~~~~~~~~~~

When an import returns several datasets, automatic assembly first checks known
physical facts. Nucleus spellings such as ``H1`` and ``1H`` identify the same
isotope. Vendor acquisition codes such as QSIM and DQD do not contradict each
other when they decode to the same 1D complex representation. For mergeable 1D
traces and observation series, representation follows the current data:
``spectrum.real`` is real even if acquisition metadata still says complex.
Unknown facts stay unknown; these checks do not certify scientific
comparability. Partial legacy declarations are checked independently: a known
nucleus on an unambiguous 1D trace still constrains assembly when domain and
encoding fields are absent, but inputs remain separate if the physical axis
assignment cannot be established.

Compatible 1D spectra and observation-first series can be assembled when their
retained coordinates agree. Physical multidimensional acquisitions stay
separate: concatenating a physical axis would not create a series axis. Slicing
can retain the original acquisition declarations; when they no longer describe
the current dimensions, inputs stay separate instead of aborting the import or
guessing an identity. A warning explains why inputs were kept separate. Use
``merge=False`` to keep all inputs separate explicitly. ``stack`` and
``concatenate`` retain their existing behavior and require the caller to choose
valid axes.

The checks apply to supported reader metadata, normalized interop metadata and
native ``.scp`` restores. Descriptive titles and vendor names alone do not
establish a measurement identity. Native imports require the NMR plugin to be
loaded for these plugin-owned checks.
