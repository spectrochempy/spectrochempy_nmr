Compatibility and scope
=======================

The 0.8.0rc1 candidate documentation uses SpectroChemPy 1.5.0rc1 and
nmrglue-ng 1.6.3. The new Python PULSAR fitting interface requires the Core
1.5 API. Existing plugin workflows retain their previous minimum Core
requirements. Stable NMR 0.7.0 documentation keeps its own Core 1.4.0 runtime.
Use the documentation version matching your installation; the development
build also covers the Unreleased entries in :doc:`changelog`.

With Core 1.5, reader failures are reported directly instead of being hidden
as a ``None`` result. Handle the reader's exception when an acquisition is
unsupported or invalid; this does not add support for previously unsupported
storage profiles.

Synthetic MQMAS/STMAS XF2 and automatic shearing are tested against Core
1.5.0rc1 as well as Core 1.4.0. The plugin accounts for floating-point
roundoff when marking validated uniform raw time axes as FFT-ready, without
depending on coordinate copies to repair their linearity. Irregular raw grids
remain rejected. These repository fixtures do not qualify every external
acquisition or establish vendor replay equivalence.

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
