# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [raw] raw_mimetype="text/restructuredtext"
# Cross-polarization buildup: check processing before fitting
# ===========================================================
#
# A CP contact-time series measures transferred signal, not populations
# directly. Read the contact times, retain the complex spectra and check
# phase and background before integrating. Then compare explicit kinetic
# equations on the same measured areas. A smaller residual alone does not
# identify a physical mechanism.
#
# This guide uses the fifteen CC BY 4.0 LCS carbon-13 acquisitions in
# ``nmrdata/bruker/tests/nmr/CP``. The fitting cells require Core 1.5.0rc1
# or later; see :doc:`/getting_started/installation`. The
# :doc:`short gallery recipe </examples/gallery/analysis/plot_processing_cp_nmr>`
# shows one empirical fit. No general CP model is imposed by the plugin.
#
# Keep the acquired times and a common processing recipe
# ------------------------------------------------------
#
# Read P15 in milliseconds and sort each FID with its contact time.
# The time coordinate is a series axis, not an indirect Fourier dimension.
# The reader already accounts for receiver gain and number of scans: do not
# divide a second time. Check acquisition comparability before using another
# series, including recycle delay, MAS rate, RF settings and Hartmann–Hahn match.
# The supplied metadata do not establish all RF/MAS conditions required for
# a mechanistic interpretation of this series.

# %%
import math

import spectrochempy as scp

root = scp.preferences.datadir / "nmrdata/bruker/tests/nmr/CP"
fids = [scp.nmr.read(root / str(n) / "fid") for n in range(80, 95)]
fids.sort(key=lambda fid: fid.meta.p[0][15].to("ms").magnitude)
contact_time = scp.Coord(
    [fid.meta.p[0][15].to("ms").magnitude for fid in fids],
    units="ms",
    title="CP contact time",
)
phased = [
    scp.nmr.Experiment(fid).process(
        apodization="em",
        lb=50.0,
        size=8192,
        digital_filter="pknl",
        phase="manual",
        phc0=37.365900,
        phc1=-205.449468,
    )
    for fid in fids
]
spectra = scp.NDDataset(
    phased,
    coordset=[contact_time, phased[0].x],
    units=phased[0].units,
    title="CP signal",
)

# %% [raw] raw_mimetype="text/restructuredtext"
# The phase values are the documented TopSpin settings for experiment 86
# (1.4 ms), applied on the full FFT grid, in degrees at the first bin.
# The 50 Hz window and zero filling to 8192 points are common to every row.
# ``pknl`` applies the digital-filter correction; the read above does not
# remove the group delay separately. Do not normalize individual rows or
# rephase weak rows independently to make their areas positive.
#
# Inspect phase and fit background only outside the bands
# -------------------------------------------------------
#
# The three integration windows and candidate background supports below are
# specific to this acquisition. Fit an affine background to the same support
# intervals in every row, separately for real and imaginary channels.
# ``include_limits=False`` prevents extra endpoint samples from being added.
# Keep the original complex spectra and estimated background for comparison.
# No kinetic fit is used to choose these support intervals.

# %%
windows = [(165.0, 183.0), (91.0, 107.0), (62.0, 79.0)]
background_ranges = [
    [(155.0, 162.0), (188.0, 195.0)],
    [(84.0, 88.0), (112.0, 120.0)],
    [(54.0, 59.0), (82.0, 87.0)],
]
locals_before = []
backgrounds = []
corrected = []
for ranges in background_ranges:
    local = spectra[:, ranges[0][0] : ranges[1][1]]
    real_fit = scp.Baseline(
        model="polynomial", order=1, ranges=ranges, include_limits=False
    ).fit(local.real)
    imag_fit = scp.Baseline(
        model="polynomial", order=1, ranges=ranges, include_limits=False
    ).fit(local.imag)
    locals_before.append(local)
    backgrounds.append(real_fit.baseline + 1j * imag_fit.baseline)
    corrected.append(real_fit.transform() + 1j * imag_fit.transform())

# %%
axes = scp.multiplot(
    [local[6].real.squeeze() for local in locals_before],
    nrow=3,
    ncol=1,
    labels=[f"{low:g}–{high:g} ppm, 1.4 ms" for low, high in windows],
    method="pen",
    figsize=(8, 9),
    ylabel="Intensity / count",
    label="Original real",
    show=False,
)
for ax, background, after in zip(axes, backgrounds, corrected, strict=True):
    _ = (
        background[6]
        .real.squeeze()
        .plot(ax=ax, clear=False, label="Affine background", ls="--", show=False)
    )
    _ = (
        after[6]
        .real.squeeze()
        .plot(ax=ax, clear=False, label="Corrected real", show=False)
    )
    _ = (
        after[6]
        .imag.squeeze()
        .plot(ax=ax, clear=False, label="Corrected imaginary", alpha=0.6, show=False)
    )
    _ = ax.legend(loc="upper right")

# %% [raw] raw_mimetype="text/restructuredtext"
# Inspect early, strong and late acquisitions, not only row 6 shown here.
# Absorptive real peaks with dispersive imaginary partners are expected;
# nonzero imaginary signal alone does not prove a phase error. Broad or
# overlapping lines and their tails can also contaminate background supports.
#
# The following estimates are diagnostics only. DISPA assumes an isolated,
# near-Lorentzian positive line in the selected window; that approximation
# is imperfect for these broad bands. ACME optimizes a different score.
# No estimated correction is applied.

# %%
for after, limits in zip(corrected[:2], [(170.0, 178.0), (96.0, 105.0)], strict=True):
    peak = after[6].squeeze()[limits[0] : limits[1]]
    dispa = scp.nmr.apk(
        peak, method="dispa", order=0, references=[(0, peak.size, 1)], apply=False
    )
    acme = scp.nmr.apk(peak, method="acme", order=0, apply=False)
    print(limits, "DISPA:", dispa.estimate)
    print(limits, "ACME:", acme.estimate)

# %% [raw] raw_mimetype="text/restructuredtext"
# On the strong row, local DISPA diagnostics of the two narrower bands suggest
# about +12° additional zero-order phase, whereas ACME gives about 0 to −5°.
# These methods have different assumptions; success does not resolve that
# disagreement. This example retains the documented phase as a reference.
# It does not certify the phase or the physical background uniquely.
# A useful sensitivity check applies a common ±15° rotation to the retained
# full-grid complex spectra, then repeats the background fit and integration.
# Do not choose a phase by the kinetic model's residual alone.
# For a +15° sensitivity run, set ``phc0=52.365900`` in the processing cell
# and restart from the FIDs. Keep that common setting for all fifteen rows.
#
# Measure areas before and after the background correction
# ---------------------------------------------------------

# %%
original_curves = [
    local.real[:, low:high].simpson(dim="x")
    for local, (low, high) in zip(locals_before, windows, strict=True)
]
curves = [
    after.real[:, low:high].simpson(dim="x")
    for after, (low, high) in zip(corrected, windows, strict=True)
]
axes = scp.multiplot(
    original_curves,
    nrow=3,
    ncol=1,
    labels=[f"{low:g}–{high:g} ppm" for low, high in windows],
    method="pen",
    marker="o",
    label="Original areas",
    figsize=(8, 8),
    ylabel="Area / count ppm",
    show=False,
)
for ax, curve in zip(axes, curves, strict=True):
    _ = curve.plot(
        ax=ax, clear=False, marker="s", label="Background removed", show=False
    )
    _ = ax.legend(loc="upper right")

# %% [raw] raw_mimetype="text/restructuredtext"
# The 165–183 ppm areas become positive without changing phase. For example,
# the 0.1 ms area changes from about −2.45 to +1.39 count·ppm.
# That removes an obstacle to comparing positive kinetic laws; it does not
# prove that the removed signal was purely instrumental background.
#
# Moving the two background intervals by ±1 ppm changes the area curves by
# roughly 1–2%, 5–8% and 3–4% in relative L2 norm for the three bands,
# respectively. A constant-background alternative also changes the middle
# band appreciably. Repeat the comparison under plausible processing choices.
# Keep all fifteen time points, including weak and nonmonotonic ones.
#
# Compare explicit equations with the Python fitting API
# ------------------------------------------------------
#
# Start with the strongest band, 62–79 ppm. The empirical product is
# ``A * (1 - exp(-t/buildup)) * exp(-t/decay)``. Its two positive times are
# apparent constants; ``A`` is a scale, not a population or curve maximum.
# The next two equations are the nonoscillating models 1 and 2 discussed by
# `Jacob et al. (2026) <https://doi.org/10.1002/mrc.70090>`_. They are competing
# descriptions, not evidence that the measured band contains distinct pools.


# %%
def empirical(t, amplitude, buildup, decay):
    return amplitude * (1 - scp.exp(-t / buildup)) * scp.exp(-t / decay)


def jacob1(t, amplitude, t1rho, thh, tch, fraction):
    return (
        amplitude
        * scp.exp(-t / t1rho)
        * (
            fraction * (1 - scp.exp(-t / thh))
            + (1 - fraction) * (1 - scp.exp(-1.5 * t / thh - 0.5 * (t / tch) ** 2))
        )
    )


def jacob2(t, amplitude, t1rho, thha, thhb, tch, fraction):
    return (
        amplitude
        * scp.exp(-t / t1rho)
        * (
            fraction * (1 - scp.exp(-t / thha))
            + (1 - fraction) * (1 - scp.exp(-t / thhb - 0.5 * (t / tch) ** 2))
        )
    )


signal = curves[-1]
models = {
    "Empirical": (empirical, {"buildup": 0.2, "decay": 8.0}),
    "Jacob 1": (jacob1, {"t1rho": 7.0, "thh": 1.5, "tch": 0.06, "fraction": 0.6}),
    "Jacob 2": (
        jacob2,
        {"t1rho": 7.0, "thha": 1.5, "thhb": 1.0, "tch": 0.06, "fraction": 0.6},
    ),
}

# %% [raw] raw_mimetype="text/restructuredtext"
# Every function declares a complete unit contract: time in ms, amplitude
# in count·ppm, fraction dimensionless. The numerical function receives
# magnitudes in those units. Positive parameters use explicit logarithmic
# coordinates and references; the fraction remains linear in [0,1].
# The wide upper time bound is exploratory, not a measured relaxation time.
# Starting amplitudes and their reference scale below are chosen for this
# band. Adapt them for another signal.
#
# Try several starts and retain the converged fit with the smallest RSS.
# This short bank is a practical check, not a proof of a global optimum.
# No time point is removed and no free kinetic offset is added.

# %%
fits = {}
for label, (function, initial) in models.items():
    units = {
        "t": "ms",
        "amplitude": "count*ppm",
        **{name: "dimensionless" if name == "fraction" else "ms" for name in initial},
    }
    model = scp.Model(function, input_units=units, output_unit="count*ppm")
    attempts = []
    for time_factor in (0.3, 1.0, 3.0):
        values = {"amplitude": 100.0, **initial}
        declarations = {}
        for name, value in values.items():
            unit = units[name]
            if name == "fraction":
                parameter = scp.Parameter(
                    value,
                    min=0,
                    max=1,
                    unit=unit,
                    backend_unit=unit,
                    diagnostic_reference=1 * scp.ur(unit),
                )
            else:
                reference = (100 if name == "amplitude" else 1) * scp.ur(unit)
                parameter = scp.Parameter(
                    value if name == "amplitude" else value * time_factor,
                    min=1e-6 if name == "amplitude" else 1e-4,
                    max=1e6 if name == "amplitude" else 10001,
                    unit=unit,
                    backend_unit=unit,
                    diagnostic_reference=reference,
                    scale="log",
                    log_reference=reference,
                )
            declarations[name] = parameter
        params = model.make_params(**declarations)
        fitted = scp.Optimize(
            model=model,
            params=params,
            bounds_mode="native",
            method="least_squares",
            max_iter=600,
        ).fit(signal)
        if fitted.result.diagnostics["success"]:
            attempts.append(fitted)
    if not attempts:
        raise RuntimeError(f"No converged start for {label}")
    fits[label] = min(attempts, key=lambda fit: fit.result.diagnostics["rss"])

fits["Jacob 1"].result

# %%
fits["Jacob 2"].result

# %% [raw] raw_mimetype="text/restructuredtext"
# The rich result shows declared units, diagnostics and local uncertainty
# availability. A small standard error is conditional on the fitted equation
# and its error assumptions; it does not include uncertainty in phase,
# background, model choice or the physical interpretation of a pool.
# Initial declarations stay separate from the fitted ``result.params``.
# In Jacob 2 here, TCH reaches the upper search bound. Solver success is
# reported separately from physical stationarity, which can be unavailable;
# covariance is unavailable with active bounds. Do not read the bound as a
# measured time or replace unavailable uncertainty by zero.
#
# Compare residuals and penalize extra parameters
# -----------------------------------------------
#
# The scores below assume independent Gaussian area errors with unknown
# variance. ``K=p+1`` includes that variance. Scores are comparable only on
# the same band, time points, processing and weighting. With fifteen points,
# AICc penalizes the six-parameter model appreciably. Neither score proves
# a mechanism, especially near bounds or nonidentifiable limits.
# The fit and residual curves below connect predictions at the acquired times;
# they do not add measurements between them.

# %%
n = signal.size
print("Model          RSS       AICc       BIC")
for label, fitted in fits.items():
    result = fitted.result
    rss = result.diagnostics["rss"]
    k = len(result.params) + 1
    aicc = n * math.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    bic = n * math.log(rss / n) + k * math.log(n)
    print(f"{label:12s} {rss:8.3f} {aicc:10.3f} {bic:10.3f}")

# %%
axes = scp.multiplot(
    [signal, fits["Jacob 1"].result.residuals.squeeze()],
    nrow=2,
    ncol=1,
    sharex=True,
    height_ratios=[3, 1],
    labels=["Same measured areas, three equations", "Measured minus fitted"],
    method="pen",
    marker="o",
    figsize=(8, 6),
    panel_kwargs=[
        {"ylabel": "Area / count ppm", "label": "Measured"},
        {"ylabel": "Residual / count ppm", "label": "Jacob 1", "color": "C2"},
    ],
    show=False,
)
colors = {"Empirical": "C1", "Jacob 1": "C2", "Jacob 2": "C3"}
for label, fitted in fits.items():
    _ = fitted.result.fitted.squeeze().plot(
        ax=axes[0],
        clear=False,
        label=label,
        color=colors[label],
        ylabel="Area / count ppm",
        show=False,
    )
    if label != "Jacob 1":
        _ = fitted.result.residuals.squeeze().plot(
            ax=axes[1],
            clear=False,
            marker="o",
            label=label,
            color=colors[label],
            ylabel="Residual / count ppm",
            show=False,
        )
axes[0].tick_params(axis="x", labelbottom=False)
_ = axes[0].legend(loc="upper right")
_ = axes[1].legend(loc="upper right")

# %% [raw] raw_mimetype="text/restructuredtext"
# Repeat the fit for the other bands and for alternative background supports.
# A rank change or a large parameter change is a processing sensitivity to
# report, not a reason to silently discard a treatment or acquisition.
# For the reference processing above, a larger multistart comparison gives
# the following conditional results. All rows use fifteen points and the
# same unweighted objective within each band. RSS units are (count·ppm)².
#
# .. list-table:: Reference processing: model comparison
#    :header-rows: 1
#
#    * - Band / ppm
#      - Empirical RSS
#      - Jacob 1 RSS
#      - Jacob 2 RSS
#      - AICc preference
#      - BIC preference
#    * - 165–183
#      - 3.978
#      - 3.546
#      - 3.189
#      - Empirical
#      - Empirical
#    * - 91–107
#      - 29.517
#      - 3.497
#      - 2.315
#      - Jacob 1
#      - Jacob 2
#    * - 62–79
#      - 411.362
#      - 10.491
#      - 7.468
#      - Jacob 1
#      - Jacob 2
#
# At 91–107 ppm, the AICc difference between Jacob 1 and 2 is only about
# 1.32 and can change sign under a common phase perturbation. There is no
# decisive selection of one family there. At 62–79 ppm, Jacob 1 is a useful
# parsimonious working description, while Jacob 2 lowers RSS with a poorly
# identified long TCH. At 165–183 ppm, the simpler empirical law is preferred
# in this comparison; the extra fast terms have rank-deficient diagnostics.
# These outcomes are conditional on the phase/background choices, not a
# general ranking of CP models or a physical assignment of reservoirs.
#
# A second exponential difference can be just a reparameterization of the
# empirical product; it is not automatically an independent candidate.
#
# In model 2, inspect bounds and multiple solutions before naming separate
# pool times. When TCH is very large, exchanging THHa/THHb and replacing the
# fraction by its complement can preserve the curve. A finite search bound
# does not establish a finite physical time. The oscillating model 3 is not
# ranked against full-curve fits here: it has a different short-time domain,
# and the 0.1 ms acquisition grid admits indistinguishable periods. Changing
# the baseline cannot remove that sampling ambiguity.
#
# Keep the measured areas, complex spectra, support ranges, phase settings,
# initial parameters and results together. More early times off the 0.1 ms
# grid and independently documented RF/MAS conditions would be needed for
# stronger mechanistic conclusions. See :doc:`relaxation_t1` for the distinct
# saturation-recovery experiment.
