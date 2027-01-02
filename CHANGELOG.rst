Changelog
=========

This changelog covers the independently versioned ``spectrochempy-nmr``
distribution. The sections below describe changes in each plugin release.

Unreleased
----------

* Use ``SW / N`` for the frequency spacing of recalculated NMR FFT axes.
  The carrier sits at bin ``N // 2`` on the descending axes. Reading a
  processed TopSpin spectrum still allows selecting acquisition or saved
  processing calibration. Reprocessing an acquisition can shift reported
  peak positions relative to axes calculated by earlier releases.

0.8.1
-----

* Fix ``scp.stack()`` on TopSpin traces containing structured acquisition
  metadata. Preserve one coordinate value per trace, including repeated
  values, and retain units for varying parameters such as CP contact time.
  (`#235 <https://github.com/spectrochempy/spectrochempy_nmr/pull/235>`_)

* Keep QF magnitude spectra real during TopSpin XFB replay, including when
  the source FID has an explicit complex data type. This preserves the
  number of spectral points with SpectroChemPy 1.5.1.
  (`#236 <https://github.com/spectrochempy/spectrochempy_nmr/pull/236>`_)

0.8.0
-----

* Ship type declarations for editor completion of ``scp.nmr`` with a Core
  version that exposes the plugin namespace in its root stub.
  (`#232 <https://github.com/spectrochempy/spectrochempy_nmr/pull/232>`_)

This release consolidates the 0.8.0 candidate cycle and targets
SpectroChemPy ``1.5.0``. Existing workflows retain their previous
Core requirements.

* Display ``scp.nmr.Experiment`` directly in notebooks with acquisition metadata,
  dataset shape and validation messages. Keep ``summary()`` for plain text.
  (`#230 <https://github.com/spectrochempy/spectrochempy_nmr/pull/230>`_)

* Register the synthetic complex-profile example in the public gallery
  manifest and execute it without downloaded data when the matching Core
  helpers are available. Check both contracts in the candidate CI matrix.
  (`#229 <https://github.com/spectrochempy/spectrochempy_nmr/pull/229>`_)

* Prepare RC2 with cumulative release notes, matching Core RC2 qualification
  and the Conda prerelease route, while retaining RC1 qualification and
  existing runtime dependency requirements.
  (`#228 <https://github.com/spectrochempy/spectrochempy_nmr/pull/228>`_)

* Explain how to install the matching development Core/NMR pair and align
  the fitting reference with the selected documentation channel.
  (`#227 <https://github.com/spectrochempy/spectrochempy_nmr/pull/227>`_)

* Add explicit MQMAS regularization scans with retained MQMAS-only and joint
  fits, readable notebook comparisons and selection without refitting. Preserve
  RMS definitions, exact fractions, numerical failures and source provenance.
  (`#225 <https://github.com/spectrochempy/spectrochempy_nmr/pull/225>`_)

* Show Czjzek fit results and individual stages directly in notebooks and
  consoles, with optimizer status, indexed parameters, objective, elapsed time
  and exact RF propagation counts. Preserve numerical results and both stages.
  (`#223 <https://github.com/spectrochempy/spectrochempy_nmr/pull/223>`_)

* Show MQMAS inversion results directly in notebooks and consoles with
  peak-relative RMS errors, the regularized objective, named dataset outputs
  and optional MAS scaling. Preserve all numerical fields and calculations.
  (`#222 <https://github.com/spectrochempy/spectrochempy_nmr/pull/222>`_)

* Add ``scp.nmr.gaussian``, ``scp.nmr.voigt`` and ``scp.nmr.pseudovoigt``
  for synthetic complex spectra, delegating both channels to the matching
  Core helpers. Reuse explicit units, copied grids/masks, synthetic phase
  reference and provenance. Existing Lorentzian and older-Core features remain
  compatible; each new helper requires its corresponding Core capability.
  (`#221 <https://github.com/spectrochempy/spectrochempy_nmr/pull/221>`_)

* Add ``scp.nmr.lorentzian`` for synthetic complex spectra, using the Core
  ``complex_lorentzian`` helper with explicit intensity units, copied grids and
  masks, frequency-domain metadata and provenance. Phase rotation uses ``pk``.
  This feature requires a Core build providing the new helper.
  (`#220 <https://github.com/spectrochempy/spectrochempy_nmr/pull/220>`_)

* Derive package and plugin versions automatically from the NMR Git tags,
  including development commit counts and a marker for local modifications.
  Keep the same installed version in wheels, source distributions and plugin
  metadata, and adapt CI, release publication and Read the Docs builds.
  (`#219 <https://github.com/spectrochempy/spectrochempy_nmr/pull/219>`_)

* Add readable notebook and console summaries for diffusion fits and DOSY maps,
  with units, named outputs, grid settings, diagnostics and provenance. The
  existing result fields, precision and processing algorithms are unchanged.

* Show automatic phase correction results directly in notebooks with correction
  angles, available outputs and solver diagnostics, plus a compact console view.
  Existing estimates, dataset outputs and processing algorithms are unchanged.

* Modernize recovery and PULSAR fitting guides for Core ``1.5.0rc1``:
  use the native saturation-recovery law and ``CentralTransitionModel``,
  expose named results and rich fit summaries, and stack the PULSAR fit
  above its residuals in one figure.

* Keep validated uniform raw 2D time axes ready for FFT with Core 1.5,
  including MQMAS/STMAS XF2 and quadrature-independent shearing. Account for
  floating-point differences in time grids without relying on copies to
  relinearize them. Preserve physical sampling checks and reject irregular
  raw grids before linearization.

* Prepare ``scp.nmr.CentralTransitionModel`` for the Core 1.5 Python fitting
  API, with named parameters, additive composition, explicit parameter links,
  an optional unit contract and the existing ideal/finite-pulse PULSAR cache
  and observation-grid interpolation. Existing script workflows are retained.
  (`#212 <https://github.com/spectrochempy/spectrochempy_nmr/pull/212>`_)

* Add shared Core and NMR documentation search with explicit version pairs,
  project filters and a local search fallback. Prepare configurable documentation
  URLs and version navigation for the standalone NMR domain.
  (`#210 <https://github.com/spectrochempy/spectrochempy_nmr/pull/210>`_)

* Add an optional TopSpin ``xpy3`` workflow for saved processed 1D spectra,
  including a bounded PULSAR central-transition fit, strict JSON provenance,
  CSV residuals and a nonblocking plot. Bruker SDK imports remain optional.
  Add an opt-in finite-pulse, MAS-sideband, broadened and seeded-noise synthetic
  example that writes a new TopSpin 1D processed dataset through the Bruker SDK
  and verifies both reader round-trips; it never changes the selected experiment.
  (`#202 <https://github.com/spectrochempy/spectrochempy_nmr/pull/202>`_)

* With the matching development Core, automatic import assembly checks known
  NMR nuclei, domains and decoded real/complex representations, including native
  files and nested imports. Compatible 1D series remain mergeable; physical
  multidimensional acquisitions stay separate until an explicit series axis
  can be created. Missing identities remain unknown.
  (`#201 <https://github.com/spectrochempy/spectrochempy_nmr/pull/201>`_)

0.7.0 (2026-11-25)
------------------

* Add an experimental ``Diffusion.dosy`` workflow with a nonnegative
  diffusion map, reconstructed spectra and residuals, accompanied by a
  short DOSY recipe using only ``scp``.
  Reduce PFG data credits to file, author and licence.
  (`#198 <https://github.com/spectrochempy/spectrochempy_nmr/pull/198>`_)

* Qualify the public QSEQ/QSIM JCAMP route against a TopSpin-generated
  pseudo-raw reference. Check codecs, signed FFT planes, ppm axes and explicit
  native NC scaling without changing the JCAMP sample units.
  (`#199 <https://github.com/spectrochempy/spectrochempy_nmr/pull/199>`_)

* Add ``scp.nmr.Diffusion`` for a unit-aware, single-band PFG measurement,
  with measured/fitted areas, residuals and processing provenance. Provide a
  short PEG 600 recipe using scp alone and a separate technical appendix.
  Credit Cassandre Kouvatas under CC BY 4.0.
  (`#197 <https://github.com/spectrochempy/spectrochempy_nmr/pull/197>`_)

* Add a checksum-pinned, read-only qualification tool comparing distribution
  baseline correction with published quinine integrals and known digital
  additions on experimental spectra. Report sampling sensitivity and signed
  area recovery separately from unknown absolute baseline accuracy.
  (`#195 <https://github.com/spectrochempy/spectrochempy_nmr/pull/195>`_)

* Download complete absent STMAS and Multiplex examples directly through
  ``scp.nmr.read(...)``, without a separate preparation step. Reuse complete
  local acquisitions and report incomplete local folders without downloading
  replacements. Simplify the corresponding guides and gallery recipes.
  (`#193 <https://github.com/spectrochempy/spectrochempy_nmr/pull/193>`_)

* Compensate a known TPPI digital-filter delay with explicit
  ``process(digital_filter="phase")`` before F1, preserving F2 size and grids.
  Record the applied correction, reject repeated/invalid correction and retain
  the default delay guard. Qualify four signed planes and ppm axes against
  TopSpin PKNL on both public native CC0 NOESY acquisitions.
  (`#194 <https://github.com/spectrochempy/spectrochempy_nmr/pull/194>`_)

* Allow ``digital_filter="none"`` for a TPPI FFT that explicitly retains a
  known unapplied delay, with provenance in the processing trace. Keep default
  rejection and reject unknown/invalid/already-corrected descriptors. Add a
  reproducible public CC0 native TPPI qualification tool; QSEQ experimental
  acquisitions and filter correction remain unqualified.
  (`#189 <https://github.com/spectrochempy/spectrochempy_nmr/pull/189>`_)

* Process explicitly normalized JCAMP TPPI/QSEQ FIDs through the common TPPI
  FFT, with optional F1/F2 point anchors. Preserve signed components and reject
  declared unknown or nonzero filter delays instead of silently ignoring them.
  Qualification uses controlled synthetic references; native Bruker TPPI/QSEQ
  experiments and full vendor-recipe replay remain outside this scope.
  (`#188 <https://github.com/spectrochempy/spectrochempy_nmr/pull/188>`_)


0.6.0 (2026-11-23)
------------------

* Reject nonfinite or collapsed ppm grids before historical TopSpin XFB
  replay, including stored plans. Share the same coordinate guard with
  explicit recipes; valid grids and spectral values remain unchanged.
  (`#183 <https://github.com/spectrochempy/spectrochempy_nmr/pull/183>`_)

* Support explicit F1/F2 ppm point anchors after the common normalized 2D
  FFT through ``Experiment.process(reference={...})``. Preserve signed
  components, default Hz grids and separate reference/acquisition provenance.
  Accept validated serialized XFB recipes through ``process(replay=plan)``
  for normalized QF, States, States-TPPI and echo/anti-echo inputs; reject
  incompatible acquisitions and unrepresentable ppm coordinates. States
  uses its signed component arrangement without TPPI alternation. Recipes
  retain the supported XFB operations and require matching complete status;
  they do not infer missing vendor parameters or intensity normalization.
  An nmrglue-ng 1.5.0 extension allows an explicit physical QF indirect
  dwell when the declared JCAMP T1 step differs. Existing defaults remain
  unchanged, and TPPI/QSEQ are outside these processing paths.
  (`#182 <https://github.com/spectrochempy/spectrochempy_nmr/pull/182>`_)

* Reject a States conversion profile that contradicts the normalized
  acquisition's declared indirect sampling. Add qualified JCAMP States-family
  and real processed-plane workflows, with signed reference tests and SCP
  round trips. The paired provider extensions require nmrglue-ng 1.5.0.
  (`#180 <https://github.com/spectrochempy/spectrochempy_nmr/pull/180>`_)

* Allow the optional experimental core distribution baseline through
  ``autophase(..., baseline_options={"model": "distribution"})`` when the core
  provides it. Preserve masks on outputs while fitting an interpolated working
  copy, retain the complex intermediate and record effective parameters.
  A core without the model receives an explicit requirement error.
  Broad weak peaks can be removed as background; existing defaults are unchanged.
  (`#175 <https://github.com/spectrochempy/spectrochempy_nmr/pull/175>`_)

* Add parameterized instantaneous rotations through ``ideal`` pulse-program
  instructions and an installed ``ideal`` template. New nitrogen-14 and
  two-sodium-site galleries show ideal MAS excitation and complex spectral
  superposition with unnormalised relative site populations.
  (`#173 <https://github.com/spectrochempy/spectrochempy_nmr/pull/173>`_)


0.5.0
-----

Added
~~~~~

* **Processed-spectrum exchange.** Read and write self-contained CSDF files
  containing one real or complex 1D/2D spectrum with linear frequency axes,
  without requiring ``csdmpy``. JCAMP-DX and CSDF guides show exchange with Dmfit.
  (`#123 <https://github.com/spectrochempy/spectrochempy_nmr/pull/123>`_,
  `#141 <https://github.com/spectrochempy/spectrochempy_nmr/pull/141>`_)
* **Isotope properties.** Expose ``scp.nmr.Isotope`` and infer automatic
  MQMAS/STMAS geometry from the observed F2 nucleus. An unused default
  isotope in an archived F1 header no longer overrides the observed nucleus.
  (`#122 <https://github.com/spectrochempy/spectrochempy_nmr/pull/122>`_,
  `#159 <https://github.com/spectrochempy/spectrochempy_nmr/pull/159>`_,
  `#161 <https://github.com/spectrochempy/spectrochempy_nmr/pull/161>`_)
* **Reusable pulse programs.** Parse parameterized PULSAR programs with
  explicit units, arithmetic, nested loops, simultaneous RF channels and
  indirect-delay increments. Use ``pulsar.available_sequences()`` and
  ``pulsar.load_sequence()`` for the installed template library. Simulate
  indirect-time series with ``pulsar.simulate_t1_series()``.
  (`#138 <https://github.com/spectrochempy/spectrochempy_nmr/pull/138>`_,
  `#157 <https://github.com/spectrochempy/spectrochempy_nmr/pull/157>`_,
  `#167 <https://github.com/spectrochempy/spectrochempy_nmr/pull/167>`_)
* **Experimental Czjzek fitting.** Build finite-RF spectral libraries,
  interpolate chemical-shift distributions, and initialize a two-stage fit
  from a library before direct refinement. Simulations, libraries and fits
  support a consistent receiver bandwidth through ``probe_bandwidth_hz``.
  (`#136 <https://github.com/spectrochempy/spectrochempy_nmr/pull/136>`_,
  `#139 <https://github.com/spectrochempy/spectrochempy_nmr/pull/139>`_,
  `#150 <https://github.com/spectrochempy/spectrochempy_nmr/pull/150>`_,
  `#160 <https://github.com/spectrochempy/spectrochempy_nmr/pull/160>`_)
* **Experimental MQMAS simulation and inversion.** Construct RF-weighted
  analytical MQMAS maps with ``pulsar.simulate_mqmas()`` and reuse responses
  through ``pulsar.MQMASModel``. Fit nonnegative populations on isotropic-shift
  and quadrupolar-product grids, optionally combining MAS and MQMAS data,
  through ``scp.nmr.mqmas_inversion``. Cached RF profiles and kernels can be
  reused across parameter grids and linewidth views.
  (`#149 <https://github.com/spectrochempy/spectrochempy_nmr/pull/149>`_,
  `#152 <https://github.com/spectrochempy/spectrochempy_nmr/pull/152>`_,
  `#154 <https://github.com/spectrochempy/spectrochempy_nmr/pull/154>`_)
* **Heteronuclear dipolar coupling.** Restore coupled propagation for two
  spin-1/2 sites, including finite two-channel RF and dipolar rotor modulation
  during preparation and acquisition. Static and MAS cross-polarization
  examples show contact-time and Hartmann-Hahn matching curves. General
  heteronuclear spin-1/2 pairs are supported; homonuclear dynamics are not.
  (`#168 <https://github.com/spectrochempy/spectrochempy_nmr/pull/168>`_)

Changed
~~~~~~~

* **Common read/process workflow.** Normalize qualified QF, States,
  States-TPPI, TPPI and echo/anti-echo arrangements at import, then process
  through ``Experiment`` using quadrature, components and physical axes.
  Vendor and experiment names do not select the numerical processing path.
  MQMAS processing also accepts native SCP saves with the required descriptors.
  (`#144 <https://github.com/spectrochempy/spectrochempy_nmr/pull/144>`_,
  `#146 <https://github.com/spectrochempy/spectrochempy_nmr/pull/146>`_)
* **Multiplex and STMAS.** Read paired Multiplex SPAM cycles with
  ``read(..., phase_cycle="paired")`` and select 3Q/5Q with
  ``Experiment.select_coherence()`` before XF2, phase and XFSHEAR. STMAS
  acquisitions use the common States reader with an explicit or imported
  indirect dwell. ``read_multiplex_spam()`` and ``read_stmas()`` remain
  compatibility shortcuts.
  (`#120 <https://github.com/spectrochempy/spectrochempy_nmr/pull/120>`_,
  `#147 <https://github.com/spectrochempy/spectrochempy_nmr/pull/147>`_,
  `#151 <https://github.com/spectrochempy/spectrochempy_nmr/pull/151>`_)
* **Shared shearing geometry.** MQMAS and STMAS share the XFSHEAR
  reconstruction. ``3QMAS``, ``5QMAS``, ``STMAS`` and ``ZQ-TROSY`` select
  automatic physical coefficients; explicit ``ratio`` and ``f1_scale`` must
  be supplied together. ZQ-TROSY retains its independent F1 reference.
  (`#148 <https://github.com/spectrochempy/spectrochempy_nmr/pull/148>`_)
* **JEOL QF workflow.** Import uniform two-section JDF data with an explicit
  ``quadrature="qf"`` declaration and process both dimensions through
  ``Experiment``. FFT sizes, physical references and minimum symmetrization
  are generic operations. The historical magnitude helper delegates to this
  path instead of choosing processing from a pulse-program name.
  (`#132 <https://github.com/spectrochempy/spectrochempy_nmr/pull/132>`_,
  `#162 <https://github.com/spectrochempy/spectrochempy_nmr/pull/162>`_)

Breaking changes and migration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Remove ``process_agilent_noesy_states_tppi()`` and
  ``extract_noesy_components()``. Use ``scp.nmr.read()`` with an explicit
  ``quadrature="states-tppi"`` when needed, then ``Experiment(...).process()``
  and the ``RR``, ``RI``, ``IR`` and ``II`` component accessors. The prototype's
  transport option and provisional index axes are not retained. Agilent
  acquisition directories ending in ``.fid`` are recognized before SIMPSON
  file-extension routing.
  (`#145 <https://github.com/spectrochempy/spectrochempy_nmr/pull/145>`_)
* STMAS shearing now returns two complex channels containing RR/RI/IR/II,
  using the common MQMAS reconstruction. Extract a real component or create
  a magnitude view before plotting. ``stmas_shear()`` retains its historical
  F1 shift direction, with spin-dependent inner-satellite coefficients.
  (`#148 <https://github.com/spectrochempy/spectrochempy_nmr/pull/148>`_)
* Echo/anti-echo processing uses Rance-Kay reconstruction by default. The
  historical ``echo_antiecho="bruker-rance-kay"`` argument remains valid.
  Digital-filter correction consumes the imported delay or a caller override.
  (`#144 <https://github.com/spectrochempy/spectrochempy_nmr/pull/144>`_)

Fixed
~~~~~

* Read complete F1 pairs from interrupted Bruker States-TPPI acquisitions
  with zero-filled trailing storage, reporting the effective complex-point
  count while preserving the original parameters.
  (`#121 <https://github.com/spectrochempy/spectrochempy_nmr/pull/121>`_)
* Preserve Bruker NUS F1 indices in storage order and the full grid size for
  paired acquisitions. F2 FFT remains available; F1 requires a schedule-aware
  reconstruction.
  (`#124 <https://github.com/spectrochempy/spectrochempy_nmr/pull/124>`_)
* Calibrate F1 and F2 in the JEOL compatibility reader.
  (`#137 <https://github.com/spectrochempy/spectrochempy_nmr/pull/137>`_)
* Use the dense/NumPy PULSAR fallbacks when Numba import fails or JIT is
  disabled. Orientation workers preserve the caller's floating-point policy.
  (`#131 <https://github.com/spectrochempy/spectrochempy_nmr/pull/131>`_)

Performance
~~~~~~~~~~~

* Accelerate finite-RF propagation with optional tridiagonal and deposition
  backends, parallelize powder orientations, and reuse RF preparation and
  conversion responses across indirect times. The NumPy/dense implementations
  remain available without the optional Numba dependency.
  (`#126 <https://github.com/spectrochempy/spectrochempy_nmr/pull/126>`_,
  `#127 <https://github.com/spectrochempy/spectrochempy_nmr/pull/127>`_,
  `#130 <https://github.com/spectrochempy/spectrochempy_nmr/pull/130>`_,
  `#142 <https://github.com/spectrochempy/spectrochempy_nmr/pull/142>`_)

Documentation and qualification limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Add complete reader, QF/2D processing, phase and baseline workflows,
  reusable pulse-sequence examples, CP/recovery guides, and a global
  relaxation-series fitting example. The shared-profile fitting example
  requires the core API introduced in SpectroChemPy 1.4.0.
  (`#164 <https://github.com/spectrochempy/spectrochempy_nmr/pull/164>`_,
  `#165 <https://github.com/spectrochempy/spectrochempy_nmr/pull/165>`_,
  `#167 <https://github.com/spectrochempy/spectrochempy_nmr/pull/167>`_)
* Real echo/anti-echo XFSHEAR qualification remains open; its common-path
  equivalence is validated on synthetic data. JEOL four-section and listed
  acquisitions remain unsupported for complete reconstruction. Stored JEOL
  section pairs and NUS lists do not establish their physical F1 quadrature.
* The experimental MQMAS generator uses a fixed-transfer, sheared centerband
  model. It omits conversion changes during indirect evolution and correlated
  F1/F2 spinning sidebands. Fitted weights alone do not establish quantitative
  populations, which also depend on excitation, relaxation, broadening and
  calibration.
* The Czjzek PBG1 benchmark retains satellite-band area discrepancies after
  constraining the distribution with 3QMAS. Inferred disorder and predicted
  intensities remain sensitive to sampling and RF-transfer assumptions.


0.4.0
-----

Added
~~~~~

* **Phase and baseline correction.** Estimate complex 1D phase with ACME or
  DISPA and masked reference regions, optionally correct the real-channel
  baseline, or explicitly apply recorded phase with
  ``Experiment.process(phase="metadata")``. ``scp.nmr.apk()`` aliases
  ``autophase()``. Use ``Experiment.apk2d()`` for a shared F2 phase on MQMAS
  XF2 data or for shared or individual phasing of complex spectral series.
  (#95, #99, #106, #112)
* **2D processing and traces.** Use TopSpin-style ``abs1()``, ``abs2()``,
  ``rser()``, ``rsr()``, ``rsc()``, ``wsr()``, and ``wsc()`` on
  ``Experiment``. Process supported native Agilent TPPI acquisitions.
  (#106, #109, #110)
* **Bruker States MQMAS.** Process F2, inspect and apply a common phase, and
  shear with ``xf2()``, ``xf2p()``, and ``xfshear()``. The staged workflow
  supports F2 group-delay correction, an integrated F1 FFT, optional F1
  shift and isotropic calibration, and symmetric ``mqecho`` apodization.
  (#96, #98, #115)
* **JCAMP-DX exchange.** Export real processed 1D spectra with
  ``scp.nmr.write_jcamp()`` and read them back with
  ``scp.read_jcamp()`` in SpectroChemPy 1.3.0. (#104)
* **Experimental powder simulation.** PULSAR supports quadrupolar and CSA
  interactions, spinning bands, RF preparation and secular isotropic
  J coupling. Standard and extended Czjzek EFG distributions support
  reproducible tensor sampling and ensemble simulation. The gallery includes
  simulation examples and a central-transition fit with ``Optimize``.
  (#86, #114, #116)

Changed
~~~~~~~

* Bruker FID and SER imports leave the digital filter uncorrected by default.
  Correct supported acquisitions during processing or restore correction at
  import with ``remove_digital_filter=True``. (#96)

Fixed
~~~~~

* Read Bruker SER traces and transform F2 when the F1 acquisition mode is
  unknown. Supply the mode when transforming F1. (#117)
* Guard the Agilent indirect transform when phase metadata is missing and
  resolve the Bruker echo/anti-echo group delay at import. (#87, #88)
* Report conflicting installations of ``nmrglue`` and ``nmrglue-ng`` when
  accessing the plugin API. (#103, #105)

Documentation and validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Clarify reader options, add processing and simulation examples, and improve
  navigation between the NMR and core guides. (#100, #101, #102, #108, #113,
  #114, #115, #116, #117)
* Qualify replay of saved TopSpin XFB plans and compare Bruker PFG diffusion
  against TopSpin exports. (#90, #91, #92, #93, #107)


0.3.0
-----

Added
~~~~~

* Replay recorded TopSpin processing explicitly with
  ``Experiment.process(replay="topspin")``: DQD 1D EFP and qualified 2D XFB
  for QF, States-TPPI and echo/anti-echo. XFB supports exponential and sine
  windows, forward F1 linear prediction, baseline and Gaussian solvent
  correction, manual phase, and integer or fractional F2 digital delay.

* Apply fractional PKNL correction on the final FFT grid of raw Bruker
  QSIM 1D acquisitions with ``Experiment.process(digital_filter="pknl")``.

* Read and process qualified Bruker States SER acquisitions through
  ``read_topspin()`` and interop without TPPI alternation.

* Process explicitly confirmed NMRPipe States 2D acquisitions with
  ``Experiment.process()``, without applying TPPI alternation.
* Select Agilent 2D States or States-TPPI quadrature manually or from a
  verified pulse-program source with a compatible nmrglue-ng provider.

* Read qualified NMRPipe, nmrML and NMR JCAMP-DX profiles via
  ``scp.nmr.read(path, protocol="interop")``.

* Prepare normalized complex 1D FIDs explicitly with
  ``Experiment.prepare_fid()`` before FFT, using provider-declared corrections.

Fixed
~~~~~

* Report conflicting installations of ``nmrglue`` and ``nmrglue-ng`` when
  accessing the NMR plugin API, with a link to the installation guide.

* Resolve TopSpin experiment folders to their binary data instead of
  scanning auxiliary files.
* Report canonical encoding for normalized 1D reads and preserve the
  precision of the legacy 1D FFT display grid.

Changed
~~~~~~~

* Remove the bundled SIMPSON decoder. Delegate compatibility decoding to
  nmrglue-ng and retain the historical ordering of indexed XYREIM data.

* Read qualified standalone SIMPSON FIDs and spectra through interop with
  calibrated axes. Keep compatibility handling for simulation input metadata
  and legacy data layouts.

* Remove the Tecmag TNT reader. Previously saved Tecmag datasets remain
  interpretable.

* Delegate JEOL JDF compatibility decoding to nmrglue-ng and remove
  the bundled decoder.

* Read qualified listed JEOL 2D FIDs through interop. Keep the public
  interleaved complex matrix and attach the actual F1 time to each pair
  of traces.

* Use the normalized interop dataset for qualified regular JEOL 2D FID
  matrices. Correct the previously swapped F1 and F2 time calibrations
  and use the physical F2 sweep for the direct FFT frequency axis.

* Use the normalized interop dataset for qualified JEOL 1D complex FIDs
  when nmrglue-ng provides the historical presentation contract.

* Require nmrglue-ng 1.2.3 and delegate Agilent compatibility decoding to
  its Varian reader. Remove the bundled Varian decoder.

* Use the normalized interop dataset for qualified flat Agilent FID series,
  preserving public display axes, scaling and FFT conventions.

* Use the normalized interop dataset for qualified Agilent TPPI 2D acquisitions.
  Preserve the public display axes, amplitude scaling and direct FFT.

* Use the normalized interop dataset for qualified Agilent States 2D
  acquisitions when the provider supports States storage normalization.
  Preserve the public axes, scaling and FFT guard.

* Use the normalized interop dataset for qualified single-trace Agilent 1D
  FIDs when the provider supports the public presentation contract.

* Require nmrglue-ng 1.2.2 and use its decoder for all TopSpin reads.
  Remove the bundled Bruker decoder.

* Use the nmrglue-ng raw decoder for TopSpin fallbacks when it can preserve
  declared-shape recovery and defer NUS schedule handling.

* Decode TopSpin processed-data fallbacks with nmrglue-ng while preserving
  the public reader's processed spectrum conventions.

* Return the normalized interop dataset for qualified Bruker 2D pdata,
  preserving both complex channels, receiver gain and both axis options.

* Use the normalized interop dataset for qualified Bruker echo/anti-echo SER
  data while preserving the public two-stage FFT convention.

* Use the normalized interop dataset for qualified Bruker States-TPPI SER
  data with calibrated public FFT presentation.


* Use the normalized interop dataset for complete Bruker QF SER data when
  the provider supplies the public FFT presentation contract. Preserve the
  existing two-stage FFT display and correction options.


* Return the normalized Bruker 1D FID dataset from ``read_topspin()`` when
  the provider supports the FID contract. Use canonical complex samples and
  preserve the default public FFT presentation. Keep the previous reader
  path for older providers and unsupported acquisitions.

* Preserve the normalized dataset in the public Bruker 1D pdata reader
  when the provider supplies the requested axis and receiver-gain correction.
  Distinguish the processing reference from the acquisition frequency.

* Delegate compatible Bruker 2D SER decoding to nmrglue-ng and preserve
  the TopSpin reader's recovery path for incomplete acquisitions.

* Delegate Bruker 1D FID decoding to nmrglue-ng. The public TopSpin reader
  keeps its digital-filter and DC-offset options, gain normalization and axes.

* Delegate qualified Bruker 1D ``pdata`` to nmrglue-ng while preserving
  TopSpin reader data, gain normalization, metadata, and axis options.

* Depend on nmrglue-ng and delegate qualified Bruker 2D ``pdata`` decoding
  to it while preserving the public TopSpin reader's channels and axes.

* Offer phase- and time-domain Bruker F2 group-delay corrections for imported
  2D echo/anti-echo FIDs. Resolve the delay from acquisition metadata when
  available and qualify both methods on the official HSQC.

* Process imported 2D echo/anti-echo FIDs with explicit Bruker Rance–Kay
  reconstruction in ``Experiment.process()``. Qualify the reconstruction
  and both FFTs against NMRPipe on the official HSQC.

* Import normalized raw 2D echo/anti-echo acquisitions through
  ``from_interop()``, preserving both complex branches and time axes.

* Process imported States-TPPI acquisitions with ``Experiment.process()``.
  Qualify both FFTs and the cross-pairs against NMRPipe and return four
  labelled real spectral planes with centred Hz axes.

* Import explicitly declared States-TPPI acquisitions as two labelled
  complex channels, preserving the acquired alternation and time axes.

* Process explicitly normalized raw 2D QF acquisitions with
  ``Experiment.process()``. Qualify the complex F2 and F1 FFTs against
  NMRPipe and return carrier-relative Hz axes.

* Import explicitly normalized raw 2D QF NMRPipe acquisitions through
  ``from_interop()``, preserving both time axes and the complex F2 samples.

* Qualify complete Bruker processed 2D spectra through ``from_interop()``.
  Preserve the four original plane names, calibrated axes and selected
  storage scale.

* Import fully processed four-component 2D spectra through ``from_interop()``
  as labelled real planes, preserving the input dtype at import. Branch order
  and axis calibration survive SCP persistence without requiring Hypercomplex.

* Import fully processed 2D spectra with one complex axis through
  ``from_interop()``. Preserve the real and imaginary values, physical axis
  order and complex-axis identity, including on SCP round trips.

* Accept normalized real 2D frequency spectra through ``from_interop()``.
  Preserve physical axis order, sample dtype and calibration. Qualify the
  conversion and SCP persistence with a real NMRPipe COSY spectrum.

* Qualify explicit nmrML 1D raw/processed interop through the generic Experiment
  consumer, including dtype/count/sign/axis conventions and SCP persistence.
  Add no runtime provider dependency or automatic reader dispatch. (#34)

* Qualify explicit optional NMRPipe processed 1D interop with Experiment on real
  Agilent/Bruker reference inputs transformed by NMRPipe; preserve real/complex
  samples, last-point references and SCP persistence. Document unsupported cases.
  (#33)

* Accept normalized real or complex processed 1D spectra, preserving their
  supplied frequency axes and processing references without another FFT or
  implicit recalibration. Reject phase requests when imaginary data are absent.
  Qualify complete Bruker pdata spectra on two real acquisitions.


* Align commit-message and pull-request title prefixes with the SpectroChemPy
  convention and add CI validation for pull-request titles.

* Qualify Bruker QSIM/DQD 1D via the same normalized Experiment workflow as
  Agilent, with explicit filter/canonical-conjugation provenance, source
  independence and SCP persistence. Keep vendor interpretation in nmrglue-ng;
  add no vendor-specific processing branch to the plugin.

* Integrate normalized complex 1D acquisitions with Experiment, independent of
  origin, profile labels and raw vendor metadata. Keep default FFT axes in Hz
  and select ppm referencing explicitly from the producer's numeric descriptor.
  Validate the processing chain and persistence on both real Agilent acquisitions.
  The experimental ``reference_agilent_1d`` helper now delegates to the generic
  ``reference_interop_1d`` helper and requires the normalized frequency descriptor.

* Reject unsupported channel FFT/IFFT requests before any in-place preparation,
  preserving samples, axes, coordinates, masks and metadata on refusal. Native
  channels and guarded indirect profiles require a core exposing
  ``FFT_PREVALIDATION_API >= 1``; older cores retain the ordinary 1D workflow.

* Remove quaternion storage, the Hypercomplex extra and the quaternion phasing
  handler. Experimental 2D branches now use ordinary complex datasets with a
  labelled component axis. Bruker pdata preserves all four components.
* Consolidate the experimental NOESY channel function into
  ``process_agilent_noesy_states_tppi``; remove its legacy quaternion and
  inplace variants and the redundant ``_channels`` entry point.
* Keep Agilent and JEOL storage decoding distinct from quadrature normalization;
  reject unvalidated indirect transforms instead of guessing their interpretation.
* Require F2 before F1 for Bruker paired acquisitions and reject Fourier
  transforms of the component axis. Inverse channel reconstruction is unsupported.
* Preserve real QF FID transforms and reject partially transformed input to
  the experimental NOESY adapter. Resolve its physical axes by name and verify
  the branch coordinate order before decoding native channels.

Added
~~~~~

* Experimental explicit Agilent 1D frequency referencing after interop FFT,
  with a required choice of reference model, preserved disagreement evidence,
  calibrated Hz/ppm coordinates and SCP persistence. Qualify the two real
  acquisitions against an optional external NMRPipe oracle, keeping samples
  unchanged and chemical-reference ambiguity explicit.

* Real-provider Agilent 1D qualification with pinned nmrglue-ng, checksummed
  external acquisitions, independent binary sample checks and wheel-based CI.
  The pinned provider includes the observed-nucleus correction from
  nmrglue-ng PR #153, covered by a passing regression for acquisition metadata
  and axis labels. Public reader dispatch remains unchanged.
* Qualify sourced Agilent scan counts from nmrglue-ng PR #154 through the
  experimental facade, independent-acquisition stacking and SCP persistence.
  Counts of 160 and 512 remain metadata; samples are not scan-normalized.

* Declarative TopSpin 1D processing plans with explicit validation and
  unsupported-parameter diagnostics. These plans do not execute vendor recipes.
* Experimental conversion of descriptive Bruker processed 1D results, and a
  separate converter for normalized complex 1D acquisitions, to ``NDDataset``.
* Experimental Agilent 1D interop reading with optional stacking of compatible
  independent acquisitions and preservation of their individual provenance.
* Experimental 2D States-TPPI processing using two ordinary complex channels
  and core FFTs, with an explicitly scoped Agilent NOESY adapter. Physical
  quadrature validation and calibrated 2D axes remain separate requirements.
* Standalone Sphinx documentation and Read the Docs build configuration.

Fixed
~~~~~

* Keep Agilent interop time/frequency metadata coherent through FFT and restore
  the time coordinate after inverse FFT of an explicitly referenced spectrum.

* Preserve accessible normalized 1D time coordinates instead of collapsing small
  dwell intervals through default coordinate rounding.

* Reject incompatible Agilent interop references across all acquisitions when
  stacking, even when the first acquisition has unknown reference metadata.
* Reject masked interop samples and invalid time coordinates instead of losing
  masks or accepting inconsistent axes. Copy array-valued metadata so edits to
  converted datasets cannot modify the normalized source.
* Pair Agilent 2D States phase branches along successive indirect traces,
  preserving the full direct complex axis.

Development
~~~~~~~~~~~

* Validate installed plugin wheels on released cores 1.1.0 and 1.1.3 without
  Hypercomplex, numpy-quaternion or nmrglue-ng, including numerical reference,
  component extraction, persistence and normalized interop tests.
* Add standalone pre-commit hygiene, spelling, Ruff lint and formatting hooks
  without version, changelog or release-generation scripts.

0.2.0 — 2026-10-26
------------------

* First release from the standalone plugin repository after publication cutover.
* Preserve the existing core compatibility bounds (``>=1.1.0,<2``).
* Conda and Zenodo publication are not included in this release.

See the `0.2.0 release
<https://github.com/spectrochempy/spectrochempy_nmr/releases/tag/spectrochempy-nmr-v0.2.0>`_
and `changes since 0.2.0
<https://github.com/spectrochempy/spectrochempy_nmr/compare/spectrochempy-nmr-v0.2.0...master>`_.

Release-note ownership
----------------------

Update Unreleased for user-visible plugin changes. At release time, assign those
entries to the plugin version being published. The core changelog should record
its own integration or compatibility changes and link to the relevant plugin
release rather than duplicate this changelog.

Future automatic aggregation into core release notes should consume an explicit
published plugin tag or version and preserve its source link. It must not copy
the mutable Unreleased section or imply that a plugin change ships in the core.
No cross-repository aggregation or release automation is enabled here.
