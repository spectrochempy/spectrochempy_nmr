PULSAR simulation and fitting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Access the simulation module as ``scp.nmr.pulsar``.
See :doc:`../userguide/pulsar` for the coordinate and intensity conventions.
See :doc:`fitting` for the Core 1.5 Python central-transition model.

See :doc:`mqmas_inversion` for constructing PULSAR response kernels and
fitting shared MQMAS and MAS populations, including the cached
:func:`~spectrochempy_nmr.mqmas_inversion.mqmas_response` generator.

.. automodule:: spectrochempy_nmr.pulsar
   :members: broaden, simulate_central_transition, simulate_quadrupolar, simulate_csa, simulate_rectangular_pulse, simulate_pulse_sequence, simulate_t1_series, simulate_mqmas, MQMASModel, simulate_coupled_sequence, Pulse, IdealPulse, Delay, Coherence, PassiveJ, SpinSite, PhaseCycle, PulseProgram, SequenceError, parse_sequence, read_sequence, available_sequences, load_sequence

.. raw:: html

   <span id="czjzek-distributions"></span>
   <span id="module-spectrochempy_nmr.czjzek"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekSamples"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekSamples.cq_hz"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekSamples.eta"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekSamples.shift_hz"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekSamples.weights"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution.sigma_hz"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution.cq_hz"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution.eta"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution.shift_hz"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution.shift_sigma_hz"></span>
   <span id="spectrochempy_nmr.czjzek.CzjzekDistribution.sample"></span>
   <span id="spectrochempy_nmr.czjzek.simulate_czjzek"></span>

See :doc:`czjzek` for the distribution API.
