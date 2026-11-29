Compatibility and scope
=======================

This documentation describes the recipes built for NMR 0.7.0 with
SpectroChemPy 1.4.0. Use the documentation version that matches your
installation; the development build also covers the Unreleased entries in
:doc:`changelog`.

Older releases remain usable with their own documented versions. The NMR 0.4
series requires SpectroChemPy 1.1.0 or later and nmrglue-ng 1.3.0 or later,
within their respective 1.x series. Use SpectroChemPy 1.2.0 or later for paired
2D data or undetermined indirect quadrature. SpectroChemPy 1.2.1 separates the
FFT from phase correction: in a step-by-step workflow apply the phase with
``pk()`` after the FFT.

See :doc:`userguide/reading_data` for supported formats,
:doc:`userguide/processing_2d` for processing profiles, and
:doc:`getting_started/troubleshooting` for environment errors or incomplete
example downloads.

Automatic import assembly
-------------------------

Automatic assembly checks known nuclear species, time/frequency domains and
decoded real/complex representations before combining imported datasets. It
keeps physically distinct multidimensional acquisitions separate and explains
in a warning when retained metadata cannot establish a common measurement.
Use ``merge=False`` to keep inputs separate explicitly. The complete rules are
in :doc:`reference/readers`.
