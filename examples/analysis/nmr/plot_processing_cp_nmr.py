"""
Fit a CP curve after checking phase and background
==================================================

Read the contact-time series, keep one common phase, subtract a local affine
background from explicit support intervals, and fit an empirical buildup law
with the Core 1.5 Python API. Requires Core 1.5.0rc1 or later; see
:doc:`/getting_started/installation`. The :doc:`CP guide </userguide/cp_buildup>`
examines phase/background sensitivity and compares the empirical law with
Jacob models 1 and 2. This example does not identify a physical CP mechanism.
"""

import spectrochempy as scp

root = scp.preferences.datadir / "nmrdata/bruker/tests/nmr/CP"
fids = [scp.nmr.read(root / str(n) / "fid") for n in range(80, 95)]
fids.sort(key=lambda fid: fid.meta.p[0][15].to("ms").magnitude)
times = scp.Coord(
    [fid.meta.p[0][15].to("ms").magnitude for fid in fids],
    units="ms",
    title="CP contact time",
)
processed = [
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
    [row.real for row in processed],
    coordset=[times, processed[0].x],
    units=processed[0].units,
)

# %%
# Inspect complex spectra before choosing phase and signal-free supports.
# Retain the same phase for all rows, with no row-by-row normalization.
# These background intervals are specific to the 62--79 ppm band in this series.
# A broad resonance or dispersive tail in a support interval would bias the area.
local = spectra[:, 54.0:87.0]
background = scp.Baseline(
    model="polynomial",
    order=1,
    ranges=[(54.0, 59.0), (82.0, 87.0)],
    include_limits=False,
).fit(local)
corrected = background.transform()
signal = corrected[:, 62.0:79.0].simpson(dim="x")
_ = scp.plot_multiple(
    [local[6].squeeze(), background.baseline[6].squeeze(), corrected[6].squeeze()],
    labels=["Original real", "Affine background", "Corrected real"],
    legend="upper right",
    title="Background check at 1.4 ms",
    ylabel="Intensity / count",
)

# %%
# Declare the equation and its complete unit contract. Amplitude is a scale,
# not a population or the maximum area. Buildup and decay are apparent times.


def empirical(t, amplitude, buildup, decay):
    return amplitude * (1 - scp.exp(-t / buildup)) * scp.exp(-t / decay)


model = scp.Model(
    empirical,
    input_units={"t": "ms", "amplitude": "count*ppm", "buildup": "ms", "decay": "ms"},
    output_unit="count*ppm",
)
params = model.make_params(
    amplitude=scp.Parameter(
        100,
        min=1e-6,
        max=1e6,
        unit="count*ppm",
        backend_unit="count*ppm",
        diagnostic_reference=100 * scp.ur("count*ppm"),
    ),
    buildup=scp.Parameter(
        0.2,
        min=1e-4,
        max=10001,
        unit="ms",
        backend_unit="ms",
        diagnostic_reference=1 * scp.ur.ms,
        scale="log",
        log_reference=1 * scp.ur.ms,
    ),
    decay=scp.Parameter(
        8,
        min=1e-4,
        max=10001,
        unit="ms",
        backend_unit="ms",
        diagnostic_reference=1 * scp.ur.ms,
        scale="log",
        log_reference=1 * scp.ur.ms,
    ),
)
fit = scp.Optimize(
    model=model,
    params=params,
    bounds_mode="native",
    method="least_squares",
).fit(signal)
result = fit.result
result

# %%
# Use one readable figure with the residuals below the measured areas and fit.
# Predictions retain the actual nonuniform contact times. Check other starts
# and processing choices before interpreting the times or their local errors.
axes = scp.multiplot(
    [signal, result.residuals.squeeze()],
    nrow=2,
    ncol=1,
    sharex=True,
    height_ratios=[3, 1],
    labels=["Empirical CP buildup fit", "Measured minus fitted"],
    method="pen",
    marker="o",
    figsize=(8, 6),
    panel_kwargs=[
        {"ylabel": "Area / count ppm", "label": "Measured"},
        {"ylabel": "Residual / count ppm"},
    ],
    show=False,
)
_ = result.fitted.squeeze().plot(
    ax=axes[0],
    clear=False,
    label="Empirical fit",
    ylabel="Area / count ppm",
    show=False,
)
axes[0].tick_params(axis="x", labelbottom=False)
_ = axes[0].legend(loc="upper right")

# %%
# A converged empirical fit can leave structured residuals. The guide compares
# three explicit equations on exactly the same corrected areas; a better fit
# does not by itself validate a mechanism, population or intrinsic time.

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
