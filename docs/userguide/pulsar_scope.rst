PULSAR model scope and sequence conversion
==========================================

PULSAR simulates powder spectra under sample rotation, a method introduced in
the original paper :cite:p:`amoureux1995pulsar`. The historical PyPulsar
application by Jean-Paul Amoureux and Christian Fernandez is described in
:cite:p:`pypulsar`; SpectroChemPy NMR provides a modern Python implementation.

Choose a model
--------------

* **PULSAR** calculates one-dimensional powder spectra for chemical-shift
  anisotropy and quadrupolar interactions in static, MAS and variable-angle
  settings. Ideal excitation is available for these spectra. Finite RF
  preparation and detection are handled by pulse-sequence simulation. These
  sequences support up to two RF-active spins with secular isotropic J;
  heteronuclear spin-½ pairs also support dipolar coupling and cross
  polarization. Homonuclear dipolar dynamics are outside this model.
* **MRSimulator** provides a methods library for one- and two-dimensional
  solid-state NMR, including MQVAS and STVAS. See its
  `methods library <https://mrsimulator.readthedocs.io/en/stable/user_guide/methods_library/methods_library.html>`_.
* **SIMPSON** propagates explicit pulse sequences and supports a wider range of
  spin dynamics and couplings. See the
  `SIMPSON project <https://inano.au.dk/about/research-centers-and-projects/nmr/software-and-tools/simpson>`_.

For finite-pulse calculations, use ``Pulse``, ``Delay`` and ``Coherence``
with ``simulate_pulse_sequence()``. The
:doc:`Hahn echo example <../examples/gallery/simulation/plot_pypulsar_hahn>`
shows how to express a historical sequence using this API. Historical
``pypulsar/workspace/models/*.tpl`` files contain Python scripts; they are not
loaded through a compatibility layer. When translating a sequence, preserve
its coherence pathway: the Hahn example selects order ``-1`` before refocusing
to the modern detected ``+1`` coherence.
The gallery echo's ``accuracy=5`` reproduces its demonstration settings; it
is not a convergence qualification.

Durations in the current API are seconds. Local scale factors keep a script
readable without changing that convention::

    from spectrochempy.nmr import pulsar

    us, ms, kHz = 1e-6, 1e-3, 1e3
    pulse = pulsar.Pulse(1.2 * us, 100 * kHz)
    delay = pulsar.Delay(2 * ms)

These are numeric scale factors, without dimensional checking. In old scripts
``usec`` commonly equalled 1 because durations were expressed in microseconds;
copying that value into a modern script changes the duration by a factor of a
million.

Converge the powder calculation
-------------------------------

PULSAR returns bin masses at frequency-bin left edges. Before comparing
relative sideband intensities or fitting measured data, increase the powder
``accuracy`` and number of ``sidebands`` until the envelope and the bands of
interest are stable on the chosen spectral grid. Check that the spectral
window contains the transitions being interpreted. For finite RF sequences,
also reduce ``max_rf_step_s`` to check convergence of pulse propagation.
The :doc:`PULSAR recipe <pulsar>` demonstrates these settings; its example
values are not a convergence guarantee for another spin system.

Synthetic examples
------------------

The :doc:`simulation gallery </examples/gallery/simulation/index>` includes
static and spinning chemical-shift anisotropy, quadrupolar central
transitions, a synthetic fit, and powder patterns with Czjzek disorder. The
:doc:`PULSAR guide <pulsar>` also simulates a spin echo and fits a synthetic
central transition. For measured data, inspect the residuals and repeat a fit
with refined starting values and a finer powder mesh before interpreting
parameters.
